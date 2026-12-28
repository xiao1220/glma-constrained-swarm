"""Deterministic 3D scenes, exact ray intersections and conservative static covers.
All dimensions are NEW reproduction settings, not recovered manuscript metadata.
NED coordinates: z<0 is above the ground. No physics-engine equivalence claimed.
"""
from dataclasses import dataclass
import numpy as np
from core.hocbf_qp import SphereObstacle

DOMAINS=('hospital_wards','factory_floors','urban_plazas')
SCENE_IDS=tuple(f'{d}_{i}' for d in DOMAINS for i in range(4))+('cluttered_lab','nonconvex_gantry')

@dataclass(frozen=True)
class Shape:
    kind: str
    center: tuple
    size: tuple # box half extents; cylinder (radius, half-height); sphere (radius,)
    human: bool=False


def scene_shapes(scene_id):
    if scene_id not in SCENE_IDS:raise ValueError(scene_id)
    variant=int(scene_id[-1]) if scene_id[-1].isdigit() else 0
    offset=(variant-1.5)*.18
    # Clear five-agent launch strip at y=-3.5; geometry genuinely occupies 3D.
    if scene_id.startswith('hospital'):
        s=[Shape('box',(-3.5,0,-1.5),(.15,4,1.5)),Shape('box',(3.5,0,-1.5),(.15,4,1.5)),
           Shape('box',(-2.5,1+offset,-.55),(.55,1,.45)),Shape('box',(2.5,2-offset,-.55),(.55,1,.45)),
           Shape('sphere',(-2.4,1+offset,-1.25),(.28,),True),Shape('box',(0,1.8,-3.2),(3.2,.12,.12))]
    elif scene_id.startswith('factory'):
        s=[Shape('cylinder',(-2.5,1+offset,-1.5),(.32,1.5)),Shape('cylinder',(2.5,.8-offset,-1.5),(.4,1.5)),
           Shape('box',(0,2.4,-2.8),(3,.15,.15)),Shape('box',(-2.8,3.2,-.5),(.5,.5,.5))]
    elif scene_id.startswith('urban'):
        s=[Shape('cylinder',(-2.7,.5+offset,-1.5),(.4,1.5)),Shape('cylinder',(2.7,2-offset,-1.5),(.3,1.5)),
           Shape('sphere',(-1.6,2+offset,-1.1),(.3,),True),Shape('sphere',(1.6,3-offset,-1.1),(.3,),True)]
    elif scene_id=='cluttered_lab':
        s=[Shape('box',(-2.3,.8,-1),(.4,.5,1)),Shape('sphere',(2.2,1.4,-1.6),(.5,)),
           Shape('box',(0,2.2,-2.7),(2.8,.18,.18)),Shape('cylinder',(-1.7,3,-1.4),(.25,1.4))]
    else:
        # U-shaped horizontal gantry: both pillars and overhead cross-member.
        s=[Shape('box',(-2.7,1.5,-1.5),(.2,.4,1.5)),Shape('box',(2.7,1.5,-1.5),(.2,.4,1.5)),
           Shape('box',(0,1.5,-2.9),(2.7,.4,.15)),Shape('box',(2.7,2.8,-2.9),(.2,1.3,.15))]
    return s


def sphere_cover(shapes,max_half=.45):
    """Fixed circumspheres of a spatial partition cover each entire primitive.
    Cylinders use their bounding box, conservatively. Centers do NOT move with
    the agent; therefore core HO-CBF derivatives remain valid.
    """
    result=[]
    for s in shapes:
        if s.kind=='sphere':result.append(SphereObstacle(s.center,s.size[0]));continue
        half=np.array(s.size if s.kind=='box' else [s.size[0],s.size[0],s.size[1]])
        n=np.maximum(1,np.ceil(half/max_half).astype(int));part=half/n
        coords=[np.linspace(-half[k]+part[k],half[k]-part[k],n[k]) for k in range(3)]
        for x in coords[0]:
            for y in coords[1]:
                for z in coords[2]:result.append(SphereObstacle(np.array(s.center)+[x,y,z],float(np.linalg.norm(part))))
    return result


def ray_directions(azimuths=12,elevations=4):
    az=np.linspace(-np.pi,np.pi,azimuths,endpoint=False)
    el=np.linspace(-np.pi/3,np.pi/3,elevations)
    a,e=np.meshgrid(az,el)
    return np.stack([np.cos(e)*np.cos(a),np.cos(e)*np.sin(a),np.sin(e)],-1).reshape(-1,3)


def raycast(origins,directions,shapes,dmax=10.):
    """Vectorized over agents and rays; exact boxes, finite cylinders and spheres."""
    o=np.asarray(origins,float)[:,None,:];d=np.asarray(directions,float)[None,:,:]
    distances=np.full((len(origins),len(directions)),float(dmax))
    for s in shapes:
        q=o-np.asarray(s.center);candidates=[]
        if s.kind=='box':
            half=np.asarray(s.size);parallel=np.abs(d)<1e-12
            safe=np.where(parallel,1.,d)
            t1=(-half-q)/safe;t2=(half-q)/safe
            near=np.where(parallel,-np.inf,np.minimum(t1,t2));far=np.where(parallel,np.inf,np.maximum(t1,t2))
            entry=near.max(-1);exit=far.min(-1)
            valid=(exit>=np.maximum(entry,0)) & (~np.any(parallel & (np.abs(q)>half),axis=-1))
            candidates.append(np.where(valid,np.maximum(entry,0),np.inf))
        elif s.kind=='sphere':
            b=np.sum(q*d,-1);c=np.sum(q*q,-1)-s.size[0]**2;disc=b*b-c
            t=-b-np.sqrt(np.maximum(disc,0));inside=c<=0
            candidates.append(np.where(inside,0,np.where((disc>=0)&(t>=0),t,np.inf)))
        else:
            r,h=s.size;a=np.sum(d[...,:2]**2,-1);b=np.sum(q[...,:2]*d[...,:2],-1);c=np.sum(q[...,:2]**2,-1)-r*r
            disc=b*b-a*c;den=np.where(a>1e-12,a,1.)
            for sign in (-1,1):
                t=(-b+sign*np.sqrt(np.maximum(disc,0)))/den
                z=q[...,2]+t*d[...,2]
                candidates.append(np.where((disc>=0)&(a>1e-12)&(t>=0)&(np.abs(z)<=h),t,np.inf))
            for zcap in (-h,h):
                t=(zcap-q[...,2])/np.where(np.abs(d[...,2])>1e-12,d[...,2],1.)
                xy=q[...,:2]+t[...,None]*d[...,:2]
                candidates.append(np.where((np.abs(d[...,2])>1e-12)&(t>=0)&(np.sum(xy*xy,-1)<=r*r),t,np.inf))
            inside=(np.sum(q[...,:2]**2,-1)<=r*r)&(np.abs(q[...,2])<=h)
            candidates.append(np.broadcast_to(np.where(inside,0.,np.inf),distances.shape))
        distances=np.minimum(distances,np.minimum.reduce(candidates))
    return distances


def clearance(points,shapes):
    p=np.asarray(points);answer=np.full(len(p),np.inf)
    for s in shapes:
        q=p-np.asarray(s.center)
        if s.kind=='sphere':sd=np.linalg.norm(q,axis=-1)-s.size[0]
        else:
            d=np.abs(q)-s.size if s.kind=='box' else np.column_stack([np.linalg.norm(q[:,:2],axis=-1)-s.size[0],np.abs(q[:,2])-s.size[1]])
            sd=np.linalg.norm(np.maximum(d,0),axis=-1)+np.minimum(np.max(d,axis=-1),0)
        answer=np.minimum(answer,sd)
    return answer


def render_scene(scene_id,path):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection
    fig=plt.figure(figsize=(5,4),dpi=100);ax=fig.add_subplot(111,projection='3d')
    for s in scene_shapes(scene_id):
        c=np.array(s.center);color='salmon' if s.human else 'steelblue'
        if s.kind=='box':
            a=np.asarray(s.size);v=np.array([[x,y,z] for x in [-1,1] for y in [-1,1] for z in [-1,1]])*a+c
            faces=[[v[j] for j in ids] for ids in ([0,1,3,2],[4,5,7,6],[0,1,5,4],[2,3,7,6],[0,2,6,4],[1,3,7,5])]
            ax.add_collection3d(Poly3DCollection(faces,facecolors=color,edgecolors='white',alpha=.7))
        else:
            t=np.linspace(0,2*np.pi,20)
            if s.kind=='cylinder':
                tt,zz=np.meshgrid(t,[-s.size[1],s.size[1]]);x=s.size[0]*np.cos(tt);y=s.size[0]*np.sin(tt);z=zz
            else:
                tt,ph=np.meshgrid(t,np.linspace(0,np.pi,12));r=s.size[0];x=r*np.cos(tt)*np.sin(ph);y=r*np.sin(tt)*np.sin(ph);z=r*np.cos(ph)
            ax.plot_surface(x+c[0],y+c[1],z+c[2],color=color,alpha=.8)
    ax.scatter(np.linspace(-2,2,5),[-3.5]*5,[-1.4]*5,c='darkgreen',marker='^')
    ax.set(xlim=(-4,4),ylim=(-4,5),zlim=(-3.5,0),xlabel='x (m)',ylabel='y (m)',zlabel='z NED (m)',title=scene_id)
    ax.view_init(28,-65);fig.tight_layout();fig.savefig(path);plt.close(fig)
