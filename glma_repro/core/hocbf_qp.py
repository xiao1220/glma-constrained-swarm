"""Joint motor-level second-order HO-CBF QP and guarded semantic updates.
The comparison theorem is continuous-time and conditional on feasibility.
A sampled rollout is a finite verification test, not a global safety certificate.
"""
from dataclasses import dataclass
from time import perf_counter
import numpy as np
import scipy.sparse as sp
import osqp


@dataclass
class SphereObstacle:
    center: np.ndarray
    radius: float=0.
    def __post_init__(self):
        self.center=np.asarray(self.center,float).reshape(3)
        if not np.isfinite(self.center).all() or not np.isfinite(self.radius) or self.radius<0:
            raise ValueError('Finite center and nonnegative obstacle radius required')


@dataclass
class BarrierBatch:
    h: np.ndarray
    psi1: np.ndarray
    A: np.ndarray
    rhs: np.ndarray
    kinds: tuple
    labels: tuple


@dataclass
class QPResult:
    u: np.ndarray
    barriers: BarrierBatch
    min_residual: float
    total_ms: float
    status: str


class QPInfeasible(RuntimeError):pass


def jump_bound(epsilon,base_radius,delta_max,L_delta,L_F):
    """Theorem 2; feature norm bound is not inferred from an AWGN SNR."""
    values=np.array([epsilon,base_radius,delta_max,L_delta,L_F],float)
    if not np.isfinite(values).all() or np.any(values<0) or not L_F<1:raise ValueError('Invalid jump-bound constants')
    a=L_delta*L_F*epsilon
    return float(2*(base_radius+delta_max)*a+a*a)


def barrier_constraints(plants,states,obstacles,base_radius,delta,k1,k2):
    """A u >= rhs for alpha1(h)=k1*h, alpha2(psi1)=k2*psi1.
    Static obstacle extent is added to the supplied vehicle base clearance.
    Both agents' accelerations occur in every joint swarm constraint.
    """
    n=len(states)
    if len(plants)!=n or n==0 or base_radius<=0 or delta<0 or min(k1,k2)<=0:raise ValueError('Invalid barrier configuration')
    # Vectorized algebra; row order remains agent-major obstacles, then i<j.
    affine=[plant.acceleration_affine(state) for plant,state in zip(plants,states)]
    pos=np.stack([s.p for s in states]);vel=np.stack([s.v for s in states])
    drift=np.stack([a[0] for a in affine]);B=np.stack([a[1] for a in affine])
    nu=B.shape[-1]
    m=len(obstacles);pairs=np.triu_indices(n,1);pair_count=len(pairs[0])
    count=n*m+pair_count;A=np.zeros((count,nu*n));hs=np.empty(count);hd=np.empty(count);constant=np.empty(count)
    labels=[];kinds=[]
    if m:
        centers=np.stack([o.center for o in obstacles]);radii=np.array([o.radius for o in obstacles])
        q=pos[:,None,:]-centers[None,:,:]
        h=np.einsum('nmi,nmi->nm',q,q)-(base_radius+delta+radii)**2
        hdot=2*np.einsum('nmi,ni->nm',q,vel)
        hs[:n*m]=h.ravel();hd[:n*m]=hdot.ravel()
        constant[:n*m]=(2*np.sum(vel*vel,axis=1)[:,None]+2*np.einsum('nmi,ni->nm',q,drift)).ravel()
        coefficients=2*np.einsum('nmi,nij->nmj',q,B)
        for i in range(n):A[i*m:(i+1)*m,nu*i:nu*i+nu]=coefficients[i]
        kinds.extend(['obstacle']*(n*m));labels.extend((i,j) for i in range(n) for j in range(m))
    if pair_count:
        i,j=pairs;q=pos[i]-pos[j];v=vel[i]-vel[j]
        hs[n*m:]=np.einsum('ni,ni->n',q,q)-(2*base_radius)**2
        hd[n*m:]=2*np.einsum('ni,ni->n',q,v)
        constant[n*m:]=2*np.einsum('ni,ni->n',v,v)+2*np.einsum('ni,ni->n',q,drift[i]-drift[j])
        left=2*np.einsum('ni,nij->nj',q,B[i]);right=-2*np.einsum('ni,nij->nj',q,B[j])
        for k,(a,b) in enumerate(zip(i,j)):
            A[n*m+k,nu*a:nu*a+nu]=left[k];A[n*m+k,nu*b:nu*b+nu]=right[k]
        kinds.extend(['swarm']*pair_count);labels.extend(zip(i.tolist(),j.tolist()))
    rhs=-(constant+(k1+k2)*hd+k1*k2*hs)
    return BarrierBatch(hs,hd+k1*hs,A,rhs,tuple(kinds),tuple(labels))


def reciprocal_swarm_rows(batch,split=.5):
    """Conservative reciprocal allocations whose sum recovers each joint row.
    Every agent receives only its own input block; no agent is credited with
    controlling the entire relative acceleration. Joint QP is the default.
    """
    if not 0<=split<=1:raise ValueError('Invalid reciprocal allocation')
    rows=[];rhs=[]
    for index,kind in enumerate(batch.kinds):
        if kind!='swarm':continue
        i,j=batch.labels[index];left=np.zeros(batch.A.shape[1]);right=left.copy()
        left[4*i:4*i+4]=batch.A[index,4*i:4*i+4]
        right[4*j:4*j+4]=batch.A[index,4*j:4*j+4]
        rows.extend([left,right]);rhs.extend([split*batch.rhs[index],(1-split)*batch.rhs[index]])
    return np.asarray(rows).reshape(-1,batch.A.shape[1]),np.asarray(rhs)


class HOCBFQP:
    def __init__(self,plants,base_radius,k1,k2,eps_abs=1e-9,eps_rel=1e-9,reuse=True,workspace_bounds=None):
        self.input_dim=4
        self.workspace_bounds=None if workspace_bounds is None else np.asarray(workspace_bounds,float).reshape(3,2)
        self.reuse=bool(reuse);self._prob=None;self._pattern=None;self.setup_count=0;self.update_count=0;self.refinement_count=0
        self.plants=list(plants);self.base_radius=float(base_radius);self.k1=float(k1);self.k2=float(k2)
        self.eps_abs=eps_abs;self.eps_rel=eps_rel

    def barriers(self,states,obstacles,delta):
        batch=barrier_constraints(self.plants,states,obstacles,self.base_radius,delta,self.k1,self.k2)
        if self.workspace_bounds is None:return batch
        hs=[];ps=[];rows=[];rhs=[];labels=[]
        for i,(plant,state) in enumerate(zip(self.plants,states)):
            drift,B=plant.acceleration_affine(state)
            for axis in range(3):
                for side,sign in ((0,1.),(1,-1.)):
                    h=sign*(state.p[axis]-self.workspace_bounds[axis,side]);hd=sign*state.v[axis]
                    row=np.zeros(self.input_dim*len(states));row[self.input_dim*i:self.input_dim*i+self.input_dim]=sign*B[axis]
                    hs.append(h);ps.append(hd+self.k1*h);rows.append(row)
                    rhs.append(-(sign*drift[axis]+(self.k1+self.k2)*hd+self.k1*self.k2*h));labels.append((i,axis,side))
        return BarrierBatch(np.r_[batch.h,hs],np.r_[batch.psi1,ps],np.vstack([batch.A,rows]),np.r_[batch.rhs,rhs],
                            batch.kinds+('workspace',)*len(hs),batch.labels+tuple(labels))

    def solve(self,states,obstacles,delta,u_ref):
        start=perf_counter();n=len(states);nu=self.input_dim;u_ref=np.asarray(u_ref,float).reshape(nu*n)
        if not np.isfinite(u_ref).all():raise ValueError('Finite reference required')
        batch=self.barriers(states,obstacles,delta)
        tol=max(1e-8,10*self.eps_abs)
        if np.any(batch.h < -tol) or np.any(batch.psi1 < -tol):raise QPInfeasible('State outside C_star: h or psi1 is negative')
        # Numerical interior buffer is part of the solver protocol, not a paper hyperparameter.
        buffer=100*self.eps_abs
        low=np.repeat([p.params.u_min+buffer for p in self.plants],nu)
        high=np.repeat([p.params.u_max-buffer for p in self.plants],nu)
        w=float(getattr(self,'w_slew',0.));linear=u_ref+w*getattr(self,'previous_a',np.zeros_like(u_ref)).ravel()
        lower=np.r_[low,batch.rhs];upper=np.r_[high,np.full(len(batch.h),np.inf)]
        pattern=(n,batch.kinds,batch.labels)
        if self._prob is None or pattern!=self._pattern or not self.reuse:
            # Explicit structural zero entries preserve motor blocks when attitude
            # changes a coefficient from zero to nonzero. Do not drop those zeros.
            rr=list(range(nu*n));cc=list(range(nu*n))
            for row,(kind,label) in enumerate(zip(batch.kinds,batch.labels)):
                agents=(label[0],) if kind in ('obstacle','workspace') else label
                for agent in agents:
                    rr.extend([nu*n+row]*nu);cc.extend(range(nu*agent,nu*agent+nu))
            A=sp.csc_matrix((np.ones(len(rr)),(rr,cc)),shape=(nu*n+len(batch.h),nu*n))
            self._rows=A.indices.copy();self._cols=np.repeat(np.arange(nu*n),np.diff(A.indptr))
            self._identity=self._rows<nu*n
            data=np.ones(len(self._rows));mask=~self._identity
            data[mask]=batch.A[self._rows[mask]-nu*n,self._cols[mask]];A.data[:]=data
            self._prob=osqp.OSQP()
            self._prob.setup(P=(1+w)*sp.eye(nu*n,format='csc'),q=-linear,A=A,l=lower,u=upper,
                        verbose=False,polishing=False,warm_starting=self.reuse,
                        eps_abs=self.eps_abs,eps_rel=self.eps_rel,max_iter=10000)
            self._pattern=pattern;self.setup_count+=1
        else:
            data=np.ones(len(self._rows));mask=~self._identity
            data[mask]=batch.A[self._rows[mask]-nu*n,self._cols[mask]]
            self._prob.update(q=-linear,Ax=data,l=lower,u=upper);self.update_count+=1
        answer=self._prob.solve(raise_error=False)
        if answer.info.status_val!=1 or answer.x is None:raise QPInfeasible(answer.info.status)
        u=answer.x
        residual=float(np.min(batch.A@u-batch.rhs)) if len(batch.h) else float('inf')
        actual_low=np.repeat([p.params.u_min for p in self.plants],nu)
        actual_high=np.repeat([p.params.u_max for p in self.plants],nu)
        if not np.isfinite(u).all() or np.any(u<actual_low) or np.any(u>actual_high) or residual < -tol:
            # Same QP and same acceptance tolerance. Relative OSQP stopping error
            # can exceed the absolute residual check when obstacle RHS is large.
            # Refine numerically, never relax acceptance or clip the answer.
            self._prob.update_settings(eps_abs=min(self.eps_abs,1e-11),eps_rel=min(self.eps_rel,1e-11))
            self.refinement_count+=1;answer=self._prob.solve(raise_error=False)
            if answer.info.status_val!=1 or answer.x is None:raise QPInfeasible('Refinement failed: '+answer.info.status)
            u=answer.x;residual=float(np.min(batch.A@u-batch.rhs)) if len(batch.h) else float('inf')
            if not np.isfinite(u).all() or np.any(u<actual_low) or np.any(u>actual_high) or residual < -tol:
                raise QPInfeasible('Post-refinement envelope/constraint validation failed; no clipping fallback')
        return QPResult(u.reshape(n,nu),batch,residual,(perf_counter()-start)*1000,answer.info.status)


@dataclass
class GuardDecision:
    accepted: bool
    reason: str
    delta: float
    bound: float
    qp: object=None


def guarded_update(solver,states,obstacles,old_delta,new_delta,epsilon,L_F,L_delta,delta_max,u_ref,continuation_check=None):
    """Theorem 3's sufficient guard. Current feasibility alone is insufficient.
    continuation_check is an explicit caller-supplied certificate/assumption for
    the continuing controller. None means reject, rather than invent a certificate.
    """
    effective_base=solver.base_radius+max((obs.radius for obs in obstacles),default=0.)
    bound=jump_bound(epsilon,effective_base,delta_max,L_delta,L_F)
    reject=lambda why:GuardDecision(False,why,old_delta,bound)
    if not 0<=old_delta<=delta_max or not 0<=new_delta<=delta_max:return reject('Margin outside bounded domain')
    if abs(new_delta-old_delta)>L_delta*L_F*epsilon+1e-12:return reject('Claimed feature/margin Lipschitz bound is inconsistent')
    old=solver.barriers(states,obstacles,old_delta)
    slack=np.array([bound if k=='obstacle' else 0. for k in old.kinds])
    if np.any(old.h<slack):return reject('Theorem 2 pre-update clearance slack failed')
    post=solver.barriers(states,obstacles,new_delta)
    if np.any(post.psi1<0):return reject('Post-update psi1 is negative')
    try:solution=solver.solve(states,obstacles,new_delta,u_ref)
    except QPInfeasible as exc:return reject('New QP infeasible: '+str(exc))
    if continuation_check is None:return reject('Continuing feasibility certificate is required')
    if not continuation_check(states,obstacles,new_delta,solution):return reject('Continuing feasibility certificate failed')
    return GuardDecision(True,'Full sufficient guard accepted',new_delta,bound,solution)


def stationary_hover_certificate(plants,states,obstacles,delta,solution):
    """Analytical restricted continuation: static scene + constant hover reference.
    This certificate is valid only when the continuing nominal controller holds
    these hover commands. It is not a general predictive-feasibility oracle.
    """
    for i,(plant,state) in enumerate(zip(plants,states)):
        hover=plant.params.hover_command()
        if not np.allclose(state.v,0,atol=1e-12) or not np.allclose(state.omega,0,atol=1e-12):return False
        if not np.allclose(state.R,np.eye(3),atol=1e-12):return False
        if np.any(hover<plant.params.u_min) or np.any(hover>plant.params.u_max):return False
        if not np.allclose(solution.u[i],hover,atol=1e-7,rtol=0):return False
    return bool(np.all(solution.barriers.h>=0) and np.all(solution.barriers.psi1>=0))


class SemanticZOH:
    """Frozen-inference feature -> latent -> margin coupling at control boundaries.
    Parameter mutation during a hold invalidates the same-map perturbation bound
    and is rejected. Adapter/encoder training belongs outside this controller.
    """
    def __init__(self,adapter,margin,features,control_tick=0):
        import torch
        self.adapter=adapter;self.margin=margin
        self._features=features.detach().clone();self.tick=int(control_tick)
        self._parameters=tuple(adapter.parameters())+tuple(margin.parameters())
        self._versions=tuple(p._version for p in self._parameters)
        adapter.certificate()
        with torch.no_grad():
            self._code=adapter(self._features).detach().clone()
            self._delta=float(margin(self._code).item())

    @property
    def code(self):return self._code.detach().clone()

    @property
    def delta(self):return self._delta

    def propose(self,features,control_tick,solver,states,obstacles,u_ref,continuation_check=None):
        import torch
        if tuple(p._version for p in self._parameters)!=self._versions:
            raise RuntimeError('Adapter/margin parameters changed during frozen inference')
        if int(control_tick)<=self.tick:raise ValueError('Update must occur at a later control boundary')
        with torch.no_grad():
            candidate=self.adapter(features)
            new_delta=float(self.margin(candidate).item())
            epsilon=float(torch.linalg.vector_norm(features-self._features).item())
        decision=guarded_update(solver,states,obstacles,self._delta,new_delta,epsilon,
                                self.adapter.L_F,self.margin.L_delta,self.margin.delta_max,
                                u_ref,continuation_check)
        if decision.accepted:
            self._features=features.detach().clone();self._code=candidate.detach().clone();self._delta=new_delta
        self.tick=int(control_tick)
        return decision


class AccelerationHOCBFQP(HOCBFQP):
    """Relative-degree-two virtual plant p_ddot=a, followed by real SE(3)/RK4.
    Safety is conditional on the declared bound ||a_actual-a_safe||<=margin.
    A finite measured maximum is NOT a certified tracking-error bound.
    """
    def __init__(self,plants,base_radius,k1,k2,a_min=-1.2,a_max=1.2,a_track_margin=0.,a_slew_max=.8,control_dt=.02,w_slew=2.,**kwargs):
        from types import SimpleNamespace
        if a_min>=a_max or a_track_margin<0:raise ValueError('Invalid virtual envelope')
        self.w_slew=float(w_slew);self.previous_reference=np.zeros((len(plants),3))
        self.previous_a=np.zeros((len(plants),3));self.a_slew_max=float(a_slew_max);self.control_dt=float(control_dt)
        if self.a_slew_max<=0 or self.control_dt<=0:raise ValueError('Positive slew/time required')
        self.physical_plants=list(plants);self.a_track_margin=float(a_track_margin)
        class VirtualPlant:
            def __init__(self):self.params=SimpleNamespace(u_min=a_min,u_max=a_max)
            def acceleration_affine(self,state):return np.zeros(3),np.eye(3)
        super().__init__([VirtualPlant() for p in plants],base_radius,k1,k2,**kwargs);self.input_dim=3
    def barriers(self,states,obstacles,delta):
        batch=super().barriers(states,obstacles,delta)
        if self.a_track_margin:
            sensitivity=[]
            for kind,label in zip(batch.kinds,batch.labels):
                if kind=='obstacle':q=states[label[0]].p-obstacles[label[1]].center;sensitivity.append(2*np.linalg.norm(q))
                elif kind=='swarm':q=states[label[0]].p-states[label[1]].p;sensitivity.append(4*np.linalg.norm(q))
                else:sensitivity.append(1.)
            batch.rhs=batch.rhs+self.a_track_margin*np.asarray(sensitivity)
        return batch

    def slew_bounds(self,low,high):
        radius=self.a_slew_max*self.control_dt
        return np.maximum(low,self.previous_a.ravel()-radius),np.minimum(high,self.previous_a.ravel()+radius)
    def solve(self,states,obstacles,delta,u_ref):
        reference=self.nominal_rate_limit(u_ref)
        answer=super().solve(states,obstacles,delta,reference)
        self.previous_a=answer.u.copy();return answer
    def nominal_rate_limit(self,reference):
        """Exact projection onto actuator box/slew limits, WITHOUT safety rows.
        This is nominal command shaping for shield-off, not an HO-CBF claim.
        """
        low=np.repeat([p.params.u_min for p in self.plants],3);high=np.repeat([p.params.u_max for p in self.plants],3)
        radius=self.a_slew_max*self.control_dt
        low=np.maximum(low,self.previous_reference.ravel()-radius);high=np.minimum(high,self.previous_reference.ravel()+radius)
        out=np.maximum(low,np.minimum(high,np.asarray(reference).ravel())).reshape(-1,3)
        self.previous_reference=out.copy();return out
