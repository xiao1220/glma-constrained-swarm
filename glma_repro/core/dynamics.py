"""Eq. 3: NED-world 6-DOF rigid body, four motors, RK4 and SO(3) projection.
Physical parameters must be supplied. Test-fixture parameters are not paper metadata.
"""
from dataclasses import dataclass, replace
import numpy as np


def skew(w):
    x,y,z=np.asarray(w,dtype=float)
    return np.array([[0.,-z,y],[z,0.,-x],[-y,x,0.]])


def vee(a):
    return np.array([a[2,1],a[0,2],a[1,0]])


def project_so3(r):
    u,_,vt=np.linalg.svd(np.asarray(r,dtype=float))
    d=np.eye(3);d[-1,-1]=1. if np.linalg.det(u@vt)>=0 else -1.
    return u@d@vt


@dataclass
class RigidState:
    p: np.ndarray
    v: np.ndarray
    R: np.ndarray
    omega: np.ndarray

    def __post_init__(self):
        self.p=np.asarray(self.p,dtype=float).reshape(3).copy()
        self.v=np.asarray(self.v,dtype=float).reshape(3).copy()
        self.R=np.asarray(self.R,dtype=float).reshape(3,3).copy()
        self.omega=np.asarray(self.omega,dtype=float).reshape(3).copy()
        if not np.isfinite(self.pack()).all():raise ValueError('Nonfinite rigid-body state')

    def pack(self):return np.r_[self.p,self.v,self.R.ravel(),self.omega]

    @classmethod
    def unpack(cls,x):return cls(x[:3],x[3:6],x[6:15].reshape(3,3),x[15:18])


@dataclass
class QuadrotorParams:
    mass: float
    inertia: np.ndarray
    arm: float
    thrust_per_command: float
    yaw_moment_ratio: float
    drag: float=0.
    gravity: float=9.81
    u_min: float=0.
    u_max: float=1.

    def __post_init__(self):
        self.inertia=np.asarray(self.inertia,dtype=float)
        if self.inertia.shape==(3,):self.inertia=np.diag(self.inertia)
        if self.inertia.shape!=(3,3) or not np.allclose(self.inertia,self.inertia.T):raise ValueError('Inertia must be symmetric 3x3')
        if np.linalg.eigvalsh(self.inertia).min()<=0:raise ValueError('Inertia must be positive definite')
        if min(self.mass,self.arm,self.thrust_per_command,self.yaw_moment_ratio)<=0 or self.drag<0:raise ValueError('Invalid physical parameters')
        if not self.u_min<self.u_max:raise ValueError('Invalid motor envelope')

    def randomized(self,rng,fraction=0.10):
        """Explicit, seeded mass/inertia/drag randomization hook (paper: +/-10%)."""
        if not 0<=fraction<1:raise ValueError('Invalid randomization fraction')
        lo,hi=1-fraction,1+fraction
        d=np.diag(np.sqrt(rng.uniform(lo,hi,3)))
        return replace(self,mass=self.mass*rng.uniform(lo,hi),inertia=d@self.inertia@d,
                       drag=self.drag*rng.uniform(lo,hi))

    def mixer(self):
        """Plus-layout rotor mixing: [collective thrust, body torques] = M u."""
        k,l,c=self.thrust_per_command,self.arm,self.yaw_moment_ratio
        return k*np.array([[1,1,1,1],[0,l,0,-l],[-l,0,l,0],[c,-c,c,-c]],float)

    def hover_command(self):
        return np.linalg.solve(self.mixer(),[self.mass*self.gravity,0.,0.,0.])


def actuator_map(raw,omega,u_min=0.,u_max=1.):
    """Proposition 1: midpoint + half-width * omega(z) * tanh(raw/half-width)."""
    raw=np.asarray(raw,dtype=float);omega=np.asarray(omega,dtype=float)
    if not np.isfinite(raw).all() or not np.isfinite(omega).all():raise ValueError('Finite inputs required')
    if np.any((omega<0)|(omega>1)):raise ValueError('Actuation weights must be in [0,1]')
    a=(np.asarray(u_max)-np.asarray(u_min))/2
    if np.any(a<=0):raise ValueError('Invalid envelope')
    return (np.asarray(u_min)+np.asarray(u_max))/2+a*omega*np.tanh(raw/a)


class Quadrotor:
    def __init__(self,params):self.params=params

    def acceleration_affine(self,state,external_force=None):
        """p_ddot = drift + B u. Instantaneous torque-to-position authority is zero."""
        p=self.params
        force=np.zeros(3) if external_force is None else np.asarray(external_force,float)
        drift=np.array([0.,0.,p.gravity])+(force-p.drag*state.v)/p.mass
        B=np.repeat((-p.thrust_per_command/p.mass*state.R[:,2])[:,None],4,axis=1)
        return drift,B

    def derivative(self,x,u,external_force=None):
        s=RigidState.unpack(x);p=self.params
        thrust,t0,t1,t2=p.mixer()@u;torque=np.array([t0,t1,t2])
        force=np.zeros(3) if external_force is None else np.asarray(external_force,float)
        acc=np.array([0.,0.,p.gravity])-thrust/p.mass*s.R[:,2]+(force-p.drag*s.v)/p.mass
        rdot=s.R@skew(s.omega)
        wdot=np.linalg.solve(p.inertia,torque-np.cross(s.omega,p.inertia@s.omega))
        return np.r_[s.v,acc,rdot.ravel(),wdot]

    def step(self,state,u,dt,external_force=None):
        u=np.asarray(u,float).reshape(4);p=self.params
        if dt<=0 or not np.isfinite(u).all():raise ValueError('Invalid RK4 step')
        if np.any(u<p.u_min) or np.any(u>p.u_max):raise ValueError('Motor outside envelope; never clip after QP')
        x=state.pack();f=lambda xx:self.derivative(xx,u,external_force)
        k1=f(x);k2=f(x+dt*k1/2);k3=f(x+dt*k2/2);k4=f(x+dt*k3)
        answer=RigidState.unpack(x+dt/6*(k1+2*k2+2*k3+k4))
        answer.R=project_so3(answer.R)
        return answer


def tracking_reference(plant,state,target,kp=1.2,kd=1.8,kR=0.30,kw=0.12):
    """Illustrative geometric nominal controller, not a trained PPO policy."""
    p=plant.params
    desired_acc=kp*(np.asarray(target)-state.p)-kd*state.v
    force=p.mass*(np.array([0.,0.,p.gravity])-desired_acc)
    b3=force/np.linalg.norm(force);b2=np.cross(b3,[1.,0.,0.]);b2/=np.linalg.norm(b2)
    desired_R=np.column_stack([np.cross(b2,b3),b2,b3])
    er=.5*vee(desired_R.T@state.R-state.R.T@desired_R)
    torque=-kR*er-kw*state.omega+np.cross(state.omega,p.inertia@state.omega)
    thrust=float(force@state.R[:,2])
    desired=np.linalg.solve(p.mixer(),np.r_[thrust,torque])
    # Only nominal reference shaping is saturated. The final QP action is untouched.
    midpoint=(p.u_min+p.u_max)/2;half=(p.u_max-p.u_min)/2
    scaled=np.clip((desired-midpoint)/half,-1+1e-10,1-1e-10)
    return actuator_map(half*np.arctanh(scaled),np.ones(4),p.u_min,p.u_max)
