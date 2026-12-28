"""SFM, APF and a 3D reciprocal velocity-obstacle halfspace implementation.
ORCA velocities are selected by constrained convex projection; SE(3) tracking
is dynamically limited, so ideal holonomic ORCA guarantees are not claimed.
"""
import numpy as np
from scipy.optimize import minimize

def normalized(x):return x/np.maximum(np.linalg.norm(x,axis=-1,keepdims=True),1e-12)

def acceleration_action(env,acceleration):
    """Invert the SAME residual-reference interface; only nominal shaping clips."""
    base=env.base_reference()
    return np.arctanh(np.clip((np.asarray(acceleration)-base)/(env.action_gain*env.speed_multiplier),-1+1e-6,1-1e-6))

class Reactive:
    def __init__(self,method):
        if method not in ('SFM','APF','ORCA'):raise ValueError(method)
        self.method=method;self.failed_projections=0
    def act(self,observation,env):
        p=np.asarray(observation['proprio'][:,:3],float);v=np.asarray(observation['proprio'][:,3:6],float);goals=p+observation['proprio'][:,18:21];direction=normalized(goals-p)
        pref=direction*np.minimum(np.linalg.norm(goals-p,axis=1,keepdims=True)*.7,.7)
        if self.method=='ORCA':
            commanded=np.stack([self.orca_velocity(i,p,v,pref[i],env,observation) for i in range(5)])
            return acceleration_action(env,1.5*(commanded-v))
        ranges=np.maximum(observation['rays'][...,3]*10,.05);dirs=observation['rays'][...,:3]
        if self.method=='SFM':magnitude=2.*np.exp((.9-ranges)/.4)
        else:magnitude=1.2*np.maximum(1/ranges-1/2.,0)/ranges**2
        order=np.argsort(ranges,axis=1)[:,:8]
        selected=np.take_along_axis(magnitude[...,None]*dirs,order[...,None],axis=1)
        force=-selected.mean(1)
        q=p[:,None]-p[None,:];dist=np.linalg.norm(q,axis=-1);np.fill_diagonal(dist,np.inf)
        rep=2*np.exp((.3-dist)/.15) if self.method=='SFM' else np.maximum(1/np.maximum(dist,.05)-1/1.5,0)/np.maximum(dist,.05)**2
        force+=(rep[...,None]*normalized(q)).sum(1)
        return acceleration_action(env,1.5*(pref-v)+force)

    @staticmethod
    def plane(position,relative_velocity,velocity,radius,responsibility,tau=2.,dt=.02):
        dist2=float(position@position);r2=radius*radius
        inv=1/tau if dist2>r2 else 1/dt
        w=relative_velocity-inv*position;w2=float(w@w);dot=float(w@position)
        if dist2<=r2 or (dot<0 and dot*dot>r2*w2):
            length=np.sqrt(w2);normal=w/max(length,1e-12)
            if length<1e-12:normal=-normalized(position)
            correction=(radius*inv-length)*normal
        else:
            # Projection onto the 3D velocity-obstacle cone (RVO3D construction).
            b=float(position@relative_velocity)
            c=float(relative_velocity@relative_velocity)-float(np.cross(position,relative_velocity)@np.cross(position,relative_velocity))/(dist2-r2)
            t=(b+np.sqrt(max(b*b-dist2*c,0)))/dist2
            w=relative_velocity-t*position;length=np.linalg.norm(w);normal=w/max(length,1e-12)
            if length<1e-12:normal=-normalized(position)
            correction=(radius*t-length)*normal
        return normal,velocity+responsibility*correction

    def orca_velocity(self,i,p,v,pref,env,observation):
        planes=[]
        for j in range(5):
            if i!=j:planes.append(self.plane(p[j]-p[i],v[i]-v[j],v[i],2*env.body_radius,.5,dt=env.dt))
        # Sensor-only static surface samples, same ray tokens seen by all actors.
        rays=observation['rays'][i];ranges=rays[:,3]*10
        for k in np.argsort(ranges)[:12]:
            if ranges[k]<4:
                q=rays[k,:3]*ranges[k]
                planes.append(self.plane(q,v[i],v[i],env.body_radius+env.semantic.delta,1.,dt=env.dt))
        A=np.asarray([x[0] for x in planes],dtype=float);b=np.array([n@point for n,point in planes],dtype=float)
        constraints=[{'type':'ineq','fun':lambda x:A@x-b,'jac':lambda x:A},
                     {'type':'ineq','fun':lambda x:.7**2-x@x,'jac':lambda x:-2*x}]
        answer=minimize(lambda x:.5*np.sum((x-pref)**2),v[i],jac=lambda x:x-pref,constraints=constraints,method='SLSQP',options={'maxiter':60,'ftol':1e-9})
        if answer.success and np.min(A@answer.x-b)>=-1e-6 and np.linalg.norm(answer.x)<=.7+1e-6:return answer.x
        # Explicit infeasible nominal projection: braking, NOT claimed as safe.
        self.failed_projections+=1;return np.zeros(3)
