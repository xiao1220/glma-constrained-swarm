import math
from time import perf_counter
import numpy as np
import pytest
import torch
from core.dynamics import QuadrotorParams,Quadrotor,RigidState,actuator_map,skew,tracking_reference
from core.manifold import CertifiedAdapter,LipschitzMargin,LatentActuatorMap,paired_topology_loss,topology_loss
from core.hocbf_qp import (HOCBFQP,SphereObstacle,QPInfeasible,jump_bound,guarded_update,
                            stationary_hover_certificate,reciprocal_swarm_rows)
from core.metrics import success_rate,collision_rate,normalized_jerk,social_comfort_score,cosine_aas
from core.device import detect_device,sync


def fixture_plant(thrust=5.):
    # Explicit SI numerical fixtures only; not inferred paper parameters.
    return Quadrotor(QuadrotorParams(mass=1.,inertia=np.diag([.02,.02,.04]),arm=.20,
                                    thrust_per_command=thrust,yaw_moment_ratio=.04,drag=.02))


def stationary_states(n=5):
    return [RigidState([2*i,0.,-1.],np.zeros(3),np.eye(3),np.zeros(3)) for i in range(n)]


def test_eq3_rk4_rotor_mixer_and_so3(report):
    plant=fixture_plant();hover=plant.params.hover_command();state=stationary_states(1)[0]
    assert np.allclose(plant.params.mixer()@hover,[plant.params.mass*plant.params.gravity,0,0,0])
    assert np.linalg.norm(plant.derivative(state.pack(),hover))<1e-12
    state.omega=np.array([0.,0.,1.])
    for _ in range(100):state=plant.step(state,hover,.01)
    expected=np.array([[math.cos(1),-math.sin(1),0],[math.sin(1),math.cos(1),0],[0,0,1.]])
    error=np.linalg.norm(state.R-expected)
    assert error<1e-8 and np.linalg.norm(state.R.T@state.R-np.eye(3))<1e-12
    assert abs(np.linalg.det(state.R)-1)<1e-12
    randomized=plant.params.randomized(np.random.default_rng(17),.1)
    assert .9<=randomized.mass/plant.params.mass<=1.1
    assert .9<=randomized.drag/plant.params.drag<=1.1
    assert np.all(np.linalg.eigvalsh(randomized.inertia)>0)
    report['metrics']['rk4_rotation_error_frobenius']=error


def test_theorem1_1000_pairs_and_noncollapse(report):
    torch.manual_seed(41)
    model=CertifiedAdapter(64,32,(32,),caps=(.9,.9)).double()
    x=torch.randn(1000,64,dtype=torch.float64);y=torch.randn(1000,64,dtype=torch.float64)
    with torch.no_grad():z=model(x);zz=model(y)
    ratio=torch.linalg.vector_norm(z-zz,dim=1)/torch.linalg.vector_norm(x-y,dim=1)
    assert ratio.max()<=model.L_F and model.L_F<1
    certificate=model.certificate()
    e=torch.randn(1000,64,dtype=torch.float64);ee=torch.randn(1000,64,dtype=torch.float64)
    loss=paired_topology_loss(z,zz,e,ee,beta=1.)
    reference=1-torch.nn.functional.cosine_similarity(e,ee,dim=1)
    separation=torch.linalg.vector_norm(z-zz,dim=1).mean()
    lower=reference.mean()-torch.sqrt(loss)
    assert separation>=lower-1e-12 and lower>0
    collapsed=paired_topology_loss(torch.zeros_like(z),torch.zeros_like(z),e,ee,1.)
    assert torch.allclose(collapsed,(reference**2).mean()) and loss<collapsed
    for d in [8,16,32,64]:assert CertifiedAdapter(64,d)(x[:3].float()).shape==(3,d)
    # beta must scale distances in the residual, not multiply the whole loss.
    b=2.;expected=((torch.linalg.vector_norm(z-zz,dim=1)-b*reference)**2).mean()
    assert torch.allclose(paired_topology_loss(z,zz,e,ee,b),expected)
    assert topology_loss(z[:5],e[:5]).ndim==0
    report['metrics'].update({'L_F_certificate':model.L_F,'max_lipschitz_ratio_1000_pairs':ratio.max().item(),
                              'noncollapse_mean_separation':separation.item(),'noncollapse_lower_bound':lower.item(),
                              'topology_loss':loss.item(),'collapsed_loss':collapsed.item(), 'spectral_certificate':certificate})


def test_margin_and_theorem2_composition(report):
    torch.manual_seed(12)
    adapter=CertifiedAdapter(12,16,(24,),caps=(.9,.9)).double()
    margin=LipschitzMargin(16,.8,.5).double()
    x=torch.randn(1000,12,dtype=torch.float64)
    noise=torch.randn_like(x);noise=noise/torch.linalg.vector_norm(noise,dim=1,keepdim=True)*torch.linspace(.001,.3,1000,dtype=torch.float64)[:,None]
    y=x+noise
    with torch.no_grad():old=margin(adapter(x));new=margin(adapter(y))
    eps=torch.linalg.vector_norm(noise,dim=1).numpy()
    a=.5*adapter.L_F*eps
    assert np.all(np.abs((new-old).numpy())<=a+1e-12)
    assert old.min()>=0 and new.max()<=.8
    # Fixed physical position cancels in the barrier jump.
    r=.2;h_old=.5**2-(r+old.numpy())**2;h_new=.5**2-(r+new.numpy())**2
    bound=2*(r+.8)*a+a*a
    assert np.all(h_new>=h_old-bound-1e-12)
    report['metrics']['theorem2_min_jump_slack_1000_pairs']=float(np.min(h_new-h_old+bound))


def test_proposition1_extreme_actuation(report):
    rng=np.random.default_rng(8)
    from itertools import product
    raw=np.vstack([rng.uniform(-1e6,1e6,(1000,4)),np.array(list(product([-1e6,1e6],repeat=4)))])
    weights=rng.uniform(0,1,raw.shape)
    u=actuator_map(raw,weights,0.,1.)
    assert u.min()>=0 and u.max()<=1
    assert np.all(actuator_map(raw,np.zeros_like(raw))==.5)
    with pytest.raises(ValueError):actuator_map(raw,np.ones_like(raw)*1.01)
    full_map=LatentActuatorMap(32).double()
    z=torch.full((len(raw),32),1e6,dtype=torch.float64)
    linked=full_map(z,torch.as_tensor(raw,dtype=torch.float64))
    assert linked.min()>=0 and linked.max()<=1
    report['metrics']['extreme_motor_min']=float(u.min());report['metrics']['extreme_motor_max']=float(u.max())


def test_adversarial_update_and_full_guard(report):
    plant=fixture_plant();states=[RigidState([.5,0,0],np.zeros(3),np.eye(3),np.zeros(3))]
    solver=HOCBFQP([plant],base_radius=.2,k1=1.5,k2=2.)
    obstacles=[SphereObstacle([0,0,0])];ref=np.array([plant.params.hover_command()])
    old=solver.barriers(states,obstacles,.1).h[0];unguarded=solver.barriers(states,obstacles,.8).h[0]
    bound=jump_bound(.875,.2,.8,1.,.8)
    assert old>0 and unguarded<0 and unguarded>=old-bound
    decision=guarded_update(solver,states,obstacles,.1,.8,.875,.8,1.,.8,ref)
    assert not decision.accepted and decision.delta==.1
    # A safe stationary update still requires the independent continuation check.
    states=stationary_states(5);plants=[fixture_plant() for _ in states]
    solver=HOCBFQP(plants,.15,1.5,2.);obstacles=[SphereObstacle([20,20,20])]
    ref=np.array([p.params.hover_command() for p in plants])
    missing=guarded_update(solver,states,obstacles,.1,.12,.025,.8,1.,.8,ref)
    assert not missing.accepted and 'certificate' in missing.reason
    cert=lambda ss,oo,dd,solution:stationary_hover_certificate(plants,ss,oo,dd,solution)
    accepted=guarded_update(solver,states,obstacles,.1,.12,.025,.8,1.,.8,ref,cert)
    assert accepted.accepted and accepted.delta==.12
    # Clearance slack alone does not establish the post-update psi1 condition.
    closing=[RigidState([1.,0,0],[-10.,0,0],np.eye(3),np.zeros(3))]
    one=HOCBFQP([plant],.2,1.5,2.)
    badpsi=guarded_update(one,closing,[SphereObstacle([0,0,0])],.1,.105,.01,.8,1.,.8,np.array([plant.params.hover_command()]),cert)
    assert not badpsi.accepted and 'psi1' in badpsi.reason
    report['metrics'].update({'adversarial_old_h':float(old),'adversarial_unguarded_h':float(unguarded),
                              'adversarial_jump_bound':bound,'adversarial_guard_rejected':not decision.accepted,
                              'stationary_certified_update_accepted':accepted.accepted})


def test_qp_infeasibility_and_reciprocal_pair_accounting():
    weak=fixture_plant(thrust=.1);state=stationary_states(1)[0]
    solver=HOCBFQP([weak],.15,1.5,2.)
    with pytest.raises(QPInfeasible):solver.solve([state],[SphereObstacle([0,0,-.7])],.1,np.zeros((1,4)))
    plants=[fixture_plant(),fixture_plant()];states=stationary_states(2)
    states[1].p[2]=-.6  # Nonzero authority: verify both agents, not zero rows.
    solver=HOCBFQP(plants,.15,1.5,2.);batch=solver.barriers(states,[],.1)
    rows,rhs=reciprocal_swarm_rows(batch)
    assert np.allclose(rows.sum(axis=0),batch.A[0]) and np.isclose(rhs.sum(),batch.rhs[0])
    assert np.count_nonzero(rows[0,4:])==0 and np.count_nonzero(rows[1,:4])==0
    assert np.count_nonzero(rows[0,:4])==4 and np.count_nonzero(rows[1,4:])==4


def test_metrics_monotonicity():
    assert success_rate(np.array([True,False,True]))==2/3
    assert collision_rate(np.array([False,True,False]))==1/3
    sigma=np.diag([1.,1.,4.]);p=np.zeros((1,3));human=np.zeros(3)
    near=social_comfort_score(p,human,sigma,0.)
    far=social_comfort_score([[3,0,0]],human,sigma,0.)
    rough=social_comfort_score([[3,0,0]],human,sigma,.5)
    vertical=social_comfort_score([[0,0,3]],human,sigma,0.)
    assert near==.4 and far>near and rough<far and vertical<far
    t=np.arange(20)*.1;trajectory=np.column_stack([t**3,np.zeros_like(t),np.zeros_like(t)])
    assert abs(normalized_jerk(trajectory,.1,6.)-1)<1e-11
    W=np.zeros((768,4));W[:4,:]=np.eye(4);r=np.zeros(768);r[0]=1
    assert cosine_aas([[1,0,0,0]],W,r)==1
    assert cosine_aas([[-1,0,0,0]],W,r)==-1
    assert cosine_aas([[0,1,0,0]],W,r)==0
    with pytest.raises(ValueError):cosine_aas([[0,0,0,0]],W,r)


def test_500_step_five_agent_rigid_body_guarded_rollout(report):
    from scipy.linalg import expm
    plants=[fixture_plant() for _ in range(5)]
    states=[RigidState([(i-2)*1.,0.,-1.],np.zeros(3),expm(skew([.01*(i-2),-.01,0.])),np.zeros(3)) for i in range(5)]
    solver=HOCBFQP(plants,.15,1.5,2.)
    obstacles=[SphereObstacle([0,.7,-.85])];dt=.01;delta=.1
    min_h=float('inf');min_psi=float('inf');min_res=float('inf');path=np.zeros(5)
    qp_ms=[];forward_ms=[];combined_ms=[];interventions=0;guard_rejected=False;max_attitude=0.
    for step in range(500):
        t=step*dt
        targets=[[(i-2)+.05*math.sin(t+.2*i),.85*(1-math.exp(-t/2)),-1.-.03*math.sin(.5*t+i)] for i in range(5)]
        reference=np.array([tracking_reference(p,s,target) for p,s,target in zip(plants,states,targets)])
        if step==250:
            decision=guarded_update(solver,states,obstacles,delta,.8,.875,.8,1.,.8,reference)
            assert not decision.accepted;guard_rejected=True;delta=decision.delta
        start=perf_counter();answer=solver.solve(states,obstacles,delta,reference);mid=perf_counter()
        next_states=[p.step(s,u,dt) for p,s,u in zip(plants,states,answer.u)];end=perf_counter()
        path+=np.array([np.linalg.norm(n.p-s.p) for n,s in zip(next_states,states)])
        interventions+=int(np.linalg.norm(answer.u-reference)>1e-5)
        states=next_states;batch=solver.barriers(states,obstacles,delta)
        min_h=min(min_h,float(batch.h.min()));min_psi=min(min_psi,float(batch.psi1.min()));min_res=min(min_res,answer.min_residual)
        for s in states:
            max_attitude=max(max_attitude,math.acos(np.clip((np.trace(s.R)-1)/2,-1,1)))
            assert np.linalg.norm(s.R.T@s.R-np.eye(3))<1e-10
        assert min_h>=0
        qp_ms.append((mid-start)*1000);forward_ms.append((end-mid)*1000);combined_ms.append((end-start)*1000)
    assert path.min()>.1 and max_attitude>1e-3 and interventions>0 and guard_rejected
    report['metrics'].update({'rollout_steps':500,'rollout_agents':5,'rollout_min_h':min_h,'rollout_min_psi1':min_psi,
                              'rollout_min_qp_residual':min_res,'zero_collision_rollout':min_h>=0,'qp_intervention_steps':interventions,
                              'min_agent_path_length_m':float(path.min()),'max_attitude_excursion_rad':max_attitude,
                              'joint_qp_mean_ms':float(np.mean(qp_ms)),'five_agent_rk4_mean_ms':float(np.mean(forward_ms)),
                              'joint_qp_plus_rk4_mean_ms':float(np.mean(combined_ms)),
                              'joint_qp_plus_rk4_p95_ms':float(np.percentile(combined_ms,95))})


def test_device_and_adapter_forward_latency(report):
    selected,checks=detect_device();torch.manual_seed(4)
    model=CertifiedAdapter(64,32,(32,),caps=(.9,.9)).to(selected)
    x=torch.linspace(-1,1,5*64,dtype=torch.float32).reshape(5,64).to(selected)
    output=model(x);output.square().mean().backward();sync(selected)
    assert torch.isfinite(output).all() and torch.isfinite(model.layers[0].weight.grad).all()
    for _ in range(3):model(x);sync(selected)
    times=[]
    with torch.no_grad():
        for _ in range(30):
            sync(selected);start=perf_counter();model(x);sync(selected);times.append((perf_counter()-start)*1000)
    report['device']=selected;report['device_probe']=checks
    report['metrics']['five_context_adapter_forward_mean_ms']=float(np.mean(times))
    # Requested combined forward + QP timing; this is F/G, not a trained PPO actor.
    head=LatentActuatorMap(32).to(selected)
    raw=torch.full((5,4),-.02,dtype=torch.float32,device=selected)
    plants=[fixture_plant() for _ in range(5)];states=stationary_states(5)
    solver=HOCBFQP(plants,.15,1.5,2.);obstacles=[SphereObstacle([20,20,20])]
    combined=[]
    with torch.no_grad():
        for _ in range(30):
            sync(selected);start=perf_counter()
            reference=head(model(x),raw).cpu().numpy().astype(float)
            solver.solve(states,obstacles,.1,reference)
            sync(selected);combined.append((perf_counter()-start)*1000)
    report['metrics']['adapter_actuator_joint_qp_mean_ms']=float(np.mean(combined))
    report['metrics']['adapter_actuator_joint_qp_p95_ms']=float(np.percentile(combined,95))
    report['metrics']['certificates_and_qp_verification_device']='cpu/float64; selected-device adapter smoke uses float32'


def test_semantic_zoh_composes_certificates_without_parameter_drift():
    from core.hocbf_qp import SemanticZOH
    torch.manual_seed(7)
    adapter=CertifiedAdapter(8,16,(16,),caps=(.9,.9)).double()
    margin=LipschitzMargin(16,.8,.5).double()
    features=torch.zeros(8,dtype=torch.float64);held=SemanticZOH(adapter,margin,features)
    states=stationary_states(5);plants=[fixture_plant() for _ in states]
    solver=HOCBFQP(plants,.15,1.5,2.);obstacles=[SphereObstacle([20,20,20])]
    ref=np.array([p.params.hover_command() for p in plants])
    before=held.code;external=held.code;external.add_(10)
    assert torch.equal(before,held.code)
    with pytest.raises(ValueError):held.propose(features,0,solver,states,obstacles,ref)
    certificate=lambda ss,oo,dd,solution:stationary_hover_certificate(plants,ss,oo,dd,solution)
    decision=held.propose(features+.01,1,solver,states,obstacles,ref,certificate)
    assert decision.accepted and held.delta==decision.delta
    with torch.no_grad():adapter.layers[0].bias.add_(.01)
    with pytest.raises(RuntimeError,match='parameters changed'):
        held.propose(features,2,solver,states,obstacles,ref,certificate)


def test_virtual_acceleration_resolves_horizontal_zero_authority():
    from core.hocbf_qp import AccelerationHOCBFQP,HOCBFQP,QPInfeasible,SphereObstacle,guarded_update
    from core.dynamics import Quadrotor,QuadrotorParams,RigidState
    import numpy as np
    import pytest
    p=Quadrotor(QuadrotorParams(1.,np.diag([.02,.02,.035]),.2,5.,.02))
    states=[RigidState([0,0,-1.4],[.4,0,0],np.eye(3),np.zeros(3))];obstacles=[SphereObstacle([.7,0,-1.4])]
    motor=HOCBFQP([p],.2,2.,2.);virtual=AccelerationHOCBFQP([p],.2,2.,2.,a_slew_max=20.)
    old=motor.barriers(states,obstacles,.1);new=virtual.barriers(states,obstacles,.1)
    assert np.linalg.norm(old.A[0])==0 and old.rhs[0]>0
    assert np.linalg.norm(new.A[0])>0 and old.psi1[0]>=0
    with pytest.raises(QPInfeasible):motor.solve(states,obstacles,.1,p.params.hover_command()[None])
    result=virtual.solve(states,obstacles,.1,np.zeros((1,3)))
    assert result.u[0,0]<0 and result.min_residual>=-1e-8
    # Large semantic expansion remains unsafe; moving to virtual inputs does not
    # remove the perturbation slack, post-update psi1 or continuation requirements.
    decision=guarded_update(virtual,states,obstacles,.1,.8,1.,.81,1.,.8,np.zeros((1,3)))
    assert not decision.accepted


def test_tracking_robust_margin_tightens_real_barriers():
    from core.hocbf_qp import AccelerationHOCBFQP,SphereObstacle
    from core.dynamics import Quadrotor,QuadrotorParams,RigidState
    import numpy as np
    p=Quadrotor(QuadrotorParams(1.,np.diag([.02,.02,.035]),.2,5.,.02))
    states=[RigidState([0,0,-1.4],np.zeros(3),np.eye(3),np.zeros(3))];obstacles=[SphereObstacle([2,0,-1.4])]
    plain=AccelerationHOCBFQP([p],.2,2.,2.);robust=AccelerationHOCBFQP([p],.2,2.,2.,a_track_margin=.25)
    b=plain.barriers(states,obstacles,.1);r=robust.barriers(states,obstacles,.1)
    np.testing.assert_allclose(r.A,b.A);np.testing.assert_allclose(r.rhs-b.rhs,[1.])


def test_nominal_slew_and_quadratic_regularization():
    from core.hocbf_qp import AccelerationHOCBFQP
    from core.dynamics import Quadrotor,QuadrotorParams,RigidState
    import numpy as np
    p=Quadrotor(QuadrotorParams(1.,np.diag([.02,.02,.035]),.2,5.,.02))
    s=[RigidState([0,0,-1.4],np.zeros(3),np.eye(3),np.zeros(3))]
    q=AccelerationHOCBFQP([p],.12,2,2,a_slew_max=.8)
    previous=np.zeros((1,3))
    for i in range(25):
        reference=q.nominal_rate_limit(np.array([[1.,-1.,.5]]));u=reference
        assert np.max(np.abs(u-previous))<=.8*.02+1e-7
        previous=u.copy()


def test_barrier_can_override_nominal_slew_without_slack():
    from core.hocbf_qp import AccelerationHOCBFQP,SphereObstacle
    from core.dynamics import Quadrotor,QuadrotorParams,RigidState
    import numpy as np
    p=Quadrotor(QuadrotorParams(1.,np.diag([.02,.02,.035]),.2,5.,.02))
    q=AccelerationHOCBFQP([p],.2,2.,2.,a_slew_max=.8)
    state=[RigidState([0,0,-1.4],[.4,0,0],np.eye(3),np.zeros(3))]
    result=q.solve(state,[SphereObstacle([.7,0,-1.4])],.1,np.zeros((1,3)))
    assert result.u[0,0]<-.016 and result.min_residual>=-1e-8


def test_episode_calibration_roundtrip_aggregates_before_cosine():
    from core.metrics import AASCalibration,cosine_aas
    import numpy as np
    B=np.array([[.9,.45,.3,.06],[.6,.6,.32,.03],[.4,.47,.3,.01]])
    E=np.eye(3)-np.ones((3,3))/3;mu=B.mean(0);scale=np.maximum(B.std(0),1e-6)
    W=np.linalg.lstsq((B-mu)/scale,E,rcond=None)[0].T
    cal=AASCalibration(W,mu,scale,np.zeros(3))
    noise=np.array([.05,.01,.02,.005]);trajectory=np.stack([B[0]+noise,B[0]-noise])
    assert cosine_aas(trajectory,cal,E[0])>1-1e-10
    assert cosine_aas(trajectory,cal,E[1])<0


def test_episode_aas_realistic_transients_finite_and_scale_consistent():
    from core.metrics import AASCalibration,cosine_aas
    import numpy as np
    B=np.array([[.8,.48,.3,.06],[.55,.58,.31,.03],[.4,.47,.29,.01]])
    E=np.eye(3)-1/3;mu=B.mean(0);scale=np.maximum(B.std(0),1e-6)
    W=np.linalg.lstsq((B-mu)/scale,E,rcond=None)[0].T;cal=AASCalibration(W,mu,scale,np.zeros(3))
    t=np.linspace(0,1,100);trajectory=np.tile(B[2],(100,1));trajectory[:,0]*=1-np.exp(-t*15);trajectory[0,3]=1.
    score=cosine_aas(trajectory,cal,E[2]);assert np.isfinite(score) and -1.000001<=score<=1.000001
    np.testing.assert_allclose(score,cosine_aas(trajectory.mean(0,keepdims=True),cal,E[2]))
