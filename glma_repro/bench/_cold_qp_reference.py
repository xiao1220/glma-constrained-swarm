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
    affine=[p.acceleration_affine(s) for p,s in zip(plants,states)]
    hs=[];psis=[];rows=[];rhs=[];kinds=[];labels=[]
    def append(q,v,drift,B,h,kind,label):
        hd=2*float(q@v)
        constant=2*float(v@v)+2*float(q@drift)+(k1+k2)*hd+k1*k2*h
        hs.append(h);psis.append(hd+k1*h);rows.append(B);rhs.append(-constant)
        kinds.append(kind);labels.append(label)
    for i,s in enumerate(states):
        a0,B=affine[i]
        for j,obs in enumerate(obstacles):
            q=s.p-obs.center;h=float(q@q-(base_radius+obs.radius+delta)**2)
            row=np.zeros(4*n);row[4*i:4*i+4]=2*q@B
            append(q,s.v,a0,row,h,'obstacle',(i,j))
    for i in range(n):
        for j in range(i+1,n):
            q=states[i].p-states[j].p;v=states[i].v-states[j].v
            h=float(q@q-(2*base_radius)**2)
            row=np.zeros(4*n);row[4*i:4*i+4]=2*q@affine[i][1];row[4*j:4*j+4]=-2*q@affine[j][1]
            append(q,v,affine[i][0]-affine[j][0],row,h,'swarm',(i,j))
    return BarrierBatch(np.asarray(hs),np.asarray(psis),np.asarray(rows).reshape(-1,4*n),np.asarray(rhs),tuple(kinds),tuple(labels))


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
    def __init__(self,plants,base_radius,k1,k2,eps_abs=1e-9,eps_rel=1e-9):
        self.plants=list(plants);self.base_radius=float(base_radius);self.k1=float(k1);self.k2=float(k2)
        self.eps_abs=eps_abs;self.eps_rel=eps_rel

    def barriers(self,states,obstacles,delta):
        return barrier_constraints(self.plants,states,obstacles,self.base_radius,delta,self.k1,self.k2)

    def solve(self,states,obstacles,delta,u_ref):
        start=perf_counter();n=len(states);u_ref=np.asarray(u_ref,float).reshape(4*n)
        if not np.isfinite(u_ref).all():raise ValueError('Finite reference required')
        batch=self.barriers(states,obstacles,delta)
        tol=max(1e-8,10*self.eps_abs)
        if np.any(batch.h < -tol) or np.any(batch.psi1 < -tol):raise QPInfeasible('State outside C_star: h or psi1 is negative')
        # Numerical interior buffer is part of the solver protocol, not a paper hyperparameter.
        buffer=100*self.eps_abs
        low=np.repeat([p.params.u_min+buffer for p in self.plants],4)
        high=np.repeat([p.params.u_max-buffer for p in self.plants],4)
        A=sp.vstack([sp.eye(4*n,format='csc'),sp.csc_matrix(batch.A)],format='csc')
        lower=np.r_[low,batch.rhs];upper=np.r_[high,np.full(len(batch.h),np.inf)]
        solver=osqp.OSQP()
        solver.setup(P=sp.eye(4*n,format='csc'),q=-u_ref,A=A,l=lower,u=upper,
                     verbose=False,polishing=False,warm_starting=False,
                     eps_abs=self.eps_abs,eps_rel=self.eps_rel,max_iter=10000)
        answer=solver.solve(raise_error=False)
        if answer.info.status_val!=1 or answer.x is None:raise QPInfeasible(answer.info.status)
        u=answer.x
        residual=float(np.min(batch.A@u-batch.rhs)) if len(batch.h) else float('inf')
        actual_low=np.repeat([p.params.u_min for p in self.plants],4)
        actual_high=np.repeat([p.params.u_max for p in self.plants],4)
        if not np.isfinite(u).all() or np.any(u<actual_low) or np.any(u>actual_high) or residual < -tol:
            raise QPInfeasible('Post-solve envelope/constraint validation failed; no clipping fallback')
        return QPResult(u.reshape(n,4),batch,residual,(perf_counter()-start)*1000,answer.info.status)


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
