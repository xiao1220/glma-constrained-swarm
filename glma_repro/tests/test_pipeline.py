"""Actual offline model-cache, 3D physics, safety and PPO integration checks."""
import hashlib,json,importlib.util
from pathlib import Path
import numpy as np
import pytest
import torch
from core.dynamics import Quadrotor,RigidState
from core.hocbf_qp import HOCBFQP,SphereObstacle,guarded_update
from core.manifold import topology_loss
from encoders.cache import FrozenCache,ROOT
from encoders.extract_features import MODEL_IDS,awgn
from env.geometry import SCENE_IDS,DOMAINS,Shape,raycast,clearance,sphere_cover
from env.swarm_env import SwarmEnv,write_eval_manifest
from models.glma_policy import GLMAPolicy
from train.train_ppo import parser,run,tensors,gae

@pytest.fixture(scope='module')
def cache():return FrozenCache()

@pytest.fixture(scope='module')
def policy(cache):
    torch.set_num_threads(1);torch.manual_seed(12)
    return GLMAPolicy(cache.input_dim)


def test_real_frozen_cache_provenance_and_cosines(cache,report):
    assert torch.__version__.split('+')[0]=='2.5.1'
    m=cache.manifest;assert m['status']=='ok' and m['offline']
    assert hashlib.sha256((cache.assets/'frozen_embeddings.npz').read_bytes()).hexdigest()==m['cache_sha256']
    for role,model_id in MODEL_IDS.items():
        row=m['models'][role];assert row['model_id']==model_id and row['executed'] and row['frozen'] and row['local_files_only']
        path=Path(row['local_path']);assert (path/'config.json').is_file()
        assert (path/'model.safetensors').is_file() or (path/'pytorch_model.bin').is_file()
        f=cache.data[role];assert f.ndim==2 and f.shape[1]==row['embedding_dim'] and np.isfinite(f).all()
        np.testing.assert_allclose(np.linalg.norm(f,axis=1),1,atol=1e-5)
        assert (1-f@f.T).max()>1e-5
    assert cache.manifest['models']['text']['model_id']!=cache.manifest['models']['eval_text']['model_id']
    assert len(cache.data['prompts'][cache.data['splits']=='intensity'])==50
    assert len(cache.eval_ids)>=3
    report['pipeline']={'cache_status':m['status'],'cache_sha256':m['cache_sha256'],'embedding_dims':{k:cache.data[k].shape[1] for k in MODEL_IDS}}


def test_awgn_actual_power_and_determinism():
    import wave
    with wave.open(str(ROOT/'assets'/'audio'/'anchor_0.wav')) as f:
        assert f.getframerate()==16000;x=np.frombuffer(f.readframes(f.getnframes()),dtype='<i2').astype(float)/32768
    y=awgn(x,-10,17);np.testing.assert_array_equal(y,awgn(x,-10,17))
    actual=10*np.log10(np.mean(x*x)/np.mean((y-x)**2));assert abs(actual+10)<1e-5


def test_exact_3d_ray_intersections_and_static_covers():
    origin=np.array([[0.,0.,0.]]);directions=np.eye(3)
    for shape,expected in ((Shape('sphere',(3,0,0),(1,)),2.),(Shape('box',(3,0,0),(.5,.5,.5)),2.5),
                           (Shape('cylinder',(3,0,0),(1.,1.)),2.)):
        distance=raycast(origin,directions,[shape]);assert distance[0,0]==pytest.approx(expected)
        assert distance[0,1]==10 and distance[0,2]==10
        assert clearance(np.array([shape.center]),[shape])[0]<0
    box=Shape('box',(1.,2.,-1.),(1.,.3,.5));covers=sphere_cover([box]);rng=np.random.default_rng(7)
    points=np.asarray(box.center)+rng.uniform(-1,1,(1000,3))*box.size
    assert all(any(np.linalg.norm(p-o.center)<=o.radius+1e-12 for o in covers) for p in points)
    cylinder=Shape('cylinder',(0,0,-2),(1.,.5))
    assert raycast(np.array([[0,0,0.]]),np.array([[0,0,-1.]]),[cylinder])[0,0]==pytest.approx(1.5)


@pytest.mark.parametrize('scene_id',SCENE_IDS)
def test_all_3d_layouts_actual_core_step(scene_id,cache,policy,monkeypatch):
    calls={'physics':0,'qp':0};old_step=Quadrotor.step;old_solve=HOCBFQP.solve
    def step(*a,**kw):calls['physics']+=1;return old_step(*a,**kw)
    def solve(*a,**kw):calls['qp']+=1;return old_solve(*a,**kw)
    monkeypatch.setattr(Quadrotor,'step',step);monkeypatch.setattr(HOCBFQP,'solve',solve)
    env=SwarmEnv(cache,policy.adapter,policy.margin,policy.actuator,scene_id,max_steps=8)
    obs,_=env.reset(seed=91)
    assert len(env.states)==5 and env.observation_space.contains(obs)
    for t in range(5):
        obs,_,term,trunc,info=env.step(np.zeros((5,3)))
        assert not term and not trunc and not info['collision'] and not info['shield_failure']
        assert all(np.isfinite(s.pack()).all() for s in env.states)
        for s in env.states:np.testing.assert_allclose(s.R.T@s.R,np.eye(3),atol=1e-10)
        assert info['h_min']>=0
    assert calls=={'physics':25,'qp':5}
    assert np.linalg.norm(np.array(env.positions[-1])-env.positions[0])>0


def test_semantic_hold_rejects_uncertified_continuation(cache,policy):
    env=SwarmEnv(cache,policy.adapter,policy.margin,policy.actuator,max_steps=8);env.reset(seed=8)
    old=env.semantic.delta;code=env.semantic.code.clone();context=env.context.clone()
    decision=env.propose_semantics(1)
    assert not decision.accepted and env.semantic.delta==old
    assert torch.equal(env.semantic.code,code) and torch.equal(env.context,context)
    assert decision.bound>0


@pytest.mark.parametrize('latent_dim',[8,16,32,64])
def test_modality_ablation_and_parameterized_architecture(cache,latent_dim):
    torch.manual_seed(23);p=GLMAPolicy(cache.input_dim,latent_dim,'mlp')
    env=SwarmEnv(cache,p.adapter,p.margin,p.actuator,modality='text_acoustic',no_llm=True,shield=False,max_steps=8)
    obs,_=env.reset(seed=11)
    assert np.all(obs['context'][:384]==0) and np.all(obs['context'][-512:]==0)
    assert np.linalg.norm(obs['context'][384:1152])>0
    with torch.no_grad():action,logp,value=p.act(tensors(obs))
    assert action.shape==(5,6) and torch.isfinite(logp) and torch.isfinite(value)
    for t in range(4):obs,_,term,_,_=env.step(action.numpy());assert not term
    assert not env.qp_times
    assert p.adapter.certificate()['L_F']<1
    ctx,ref=cache.topology_batch('hospital_wards_0',data_fraction=.05)
    assert ctx.shape[0]==3 and torch.isfinite(topology_loss(p.adapter(ctx),ref,.5))


def test_manifest_pairing_and_gae_timeout(tmp_path):
    m=write_eval_manifest(tmp_path/'eval.json');rows=m['episodes']
    assert len(rows)==50 and len({r['seed'] for r in rows})==50
    assert [sum(r['domain']==d for r in rows) for d in DOMAINS]==[17,17,16]
    assert len({r['scene_id'] for r in rows})==12
    adv,ret=gae([1.],[2.],3.,[False]);assert ret[0]==pytest.approx(1+.99*3)
    _,terminal=gae([1.],[2.],3.,[True]);assert terminal[0]==1


@pytest.mark.skipif(__import__('os').environ.get('GLMA_NO_TRAINING')=='1',reason='Explicit zero-training verification')
def test_end_to_end_cpu_ppo_topology_smoke(cache,report):
    args=parser().parse_args(['--output',str(ROOT/'runs'/'pytest_smoke'),'--episodes','4','--max-steps','48','--epochs','5'])
    # Preserve old run artifacts; repeat tests produce a fresh immutable run.
    base=Path(args.output);candidate=base;i=1
    while candidate.exists():candidate=base.with_name(base.name+f'_{i}');i+=1
    args.output=str(candidate)
    result=run(args)
    assert result['final_topology_loss']<result['initial_topology_loss']-1e-6
    assert result['training_steps']==192 and result['cpu_training_steps_per_second']>0
    assert result['evaluation_shield_failures']==0
    assert {r['scene_id'].rsplit('_',1)[0] for r in result['evaluation_episodes']}==set(DOMAINS)
    assert all(not r['shield_failure'] for r in result['training_episodes'])
    metrics=result['evaluation_metrics']
    for key in ('SR','CR'):assert 0<=metrics[key]<=1
    assert -1.000001<=metrics['AAS']<=1.000001 and np.isfinite(metrics['SCS'])
    assert metrics['step_latency_ms']>0 and metrics['normalized_jerk']>=0
    assert (candidate/'checkpoint.pt').is_file()
    frozen=torch.load(candidate/'checkpoint.pt',map_location='cpu',weights_only=False)['policy']
    assert torch.count_nonzero(frozen['semantic_head.weight'])==0
    torch.testing.assert_close(frozen['semantic_head.bias'],torch.full((3,),-1.))
    with np.load(candidate/'aas_calibration.npz',allow_pickle=False) as c:
        assert c['W_eval'].shape==(768,4) and np.linalg.matrix_rank(c['behavior'])==3
    report['pipeline'].update({'smoke_run':str(candidate),'initial_topology_loss':result['initial_topology_loss'],
        'final_topology_loss':result['final_topology_loss'],'evaluation_metrics':metrics,
        'cpu_training_steps_per_second':result['cpu_training_steps_per_second'],'benchmark_estimate':result['benchmark_estimate']})


def test_learned_sigmoid_head_and_no_goal_autopilot(cache):
    from train.train_ppo import tensors
    torch.manual_seed(7);p=GLMAPolicy(cache.input_dim)
    e=SwarmEnv(cache,p.adapter,p.margin,p.actuator,max_steps=8);obs,_=e.reset(seed=7)
    np.testing.assert_array_equal(e.base_reference(),np.zeros((5,3)))
    with torch.no_grad():
        action,_,_=p.act(tensors(obs),True)
        z=p.adapter(tensors(obs)['context']);omega=p.modulation(z)
    np.testing.assert_allclose(torch.sigmoid(action[0,3:]).numpy(),omega.numpy())
    p.zero_grad();a,logp,_=p.act(tensors(obs));(-logp).backward()
    assert p.semantic_head.weight.grad is not None and p.semantic_head.weight.grad.abs().sum()>0


def test_centered_anchor_subspace_ceiling(cache):
    from core.metrics import aas_projection_ceiling
    E=cache.data['eval_text'][:3]
    assert aas_projection_ceiling(E[0],E)==pytest.approx(1,abs=1e-8)
    for i in cache.manifest['hybrid_ids']:
        ceiling=aas_projection_ceiling(cache.data['eval_text'][i],E)
        assert 0<=ceiling<=1+1e-10


def test_velocity_density_has_no_extra_stochastic_style_coordinates(cache):
    torch.manual_seed(7);p=GLMAPolicy(cache.input_dim)
    e=SwarmEnv(cache,p.adapter,p.margin,p.actuator,max_steps=8);o,_=e.reset(seed=7)
    distribution,_=p.distribution_value(tensors(o))
    assert distribution.mean.shape==(5,3) and p.log_std.numel()==3
    a=np.zeros((5,6));a[:,0]=.4;b=a.copy();b[:,3:]=20
    first=e.acceleration_reference(a)
    e.velocity_reference_filtered.fill(0) # Compare the SAME governor state, differing telemetry only.
    np.testing.assert_allclose(first,e.acceleration_reference(b))


def test_m39_independent_agent_density_and_critic(cache):
    from train.train_ppo import flatten_agent_batch
    torch.manual_seed(7);p=GLMAPolicy(cache.input_dim)
    e=SwarmEnv(cache,p.adapter,p.margin,p.actuator,max_steps=4);o,_=e.reset(seed=1007);obs=tensors(o)
    action,lp,v=p.act_agents(obs)
    assert lp.shape==v.shape==(5,)
    d,_=p.distribution_value(obs,per_agent=True)
    torch.testing.assert_close(lp,d.log_prob(action[:,:3]).sum(-1))
    changed=action.detach().clone();changed[0,0]+=1
    new,_,_=p.evaluate_agents(obs,changed)
    torch.testing.assert_close(new[1:],lp[1:]) # Other agents cannot prematurely clip this ratio.
    batch=flatten_agent_batch({k:torch.stack([x,x]) for k,x in obs.items()})
    flat_lp,_,flat_v=p.evaluate_agents(batch,torch.stack([action,action]).reshape(10,1,6))
    torch.testing.assert_close(flat_lp.flatten(),lp.repeat(2),atol=2e-6,rtol=2e-6)
    assert flat_v.shape==(10,1)
    (-flat_lp.mean()).backward()
    assert p.semantic_head.weight.grad is None # Hierarchical head excludes step-velocity PPO.


def test_m39_exploration_and_no_head_only_vertical_drift(cache):
    p=GLMAPolicy(cache.input_dim);e=SwarmEnv(cache,p.adapter,p.margin,p.actuator,max_steps=4);o,_=e.reset(seed=1007)
    assert torch.allclose(p.log_std,torch.full((3,),-.35))
    with torch.no_grad():
        p.actor.weight.zero_();p.actor.bias.zero_();p.semantic_head.bias.copy_(torch.tensor([0.,-8.,0.]))
        d,_=p.distribution_value(tensors(o));assert d.mean[:,2].abs().max()<.01 # Tiny Safety sigmoid offset; no horizontal goal autopilot.
        p.log_std.fill_(100);d,_=p.distribution_value(tensors(o));assert torch.isfinite(d.scale).all() and d.scale.max()<2
        p.log_std.fill_(-100);d,_=p.distribution_value(tensors(o));assert d.scale.min()>0


def test_m39_vector_gae_does_not_mix_agents():
    a,r=gae([[1.,10.],[2.,20.]],[[0.,0.],[0.,0.]],np.zeros(2),[False,True])
    np.testing.assert_allclose(a[:,1],10*a[:,0]);assert a.shape==(2,2)
    assert r[-1].tolist()==[2.,20.]


def test_m39_style_requires_progress_and_uses_ned_height():
    from env.swarm_env import progress_style_reward
    for w in np.eye(3):
        np.testing.assert_array_equal(progress_style_reward(np.array([0.,-.01]),.02,np.array([1.7,.7]),2.,1.,w,2.),[0.,0.])
    safe=progress_style_reward(.01,.02,1.7,3.,0.,np.array([0.,1.,0.]),2.)
    low=progress_style_reward(.01,.02,.7,3.,0.,np.array([0.,1.,0.]),2.)
    assert safe>low
    smooth=progress_style_reward(.01,.02,1.7,3.,0.,np.array([0.,0.,1.]),2.)
    rough=progress_style_reward(.01,.02,1.7,3.,10.,np.array([0.,0.,1.]),2.)
    assert smooth>rough


def test_m39_curriculum_reaches_exact_canonical_distance():
    from train.train_ppo import curriculum_scale
    assert curriculum_scale(0,True)==1 and curriculum_scale(25,True)==0
    assert all(curriculum_scale(i,False)==0 for i in range(30))
    assert -3.5+curriculum_scale(25,True)*6.9==-3.5


def test_m39_per_agent_reward_accounting(cache):
    p=GLMAPolicy(cache.input_dim);e=SwarmEnv(cache,p.adapter,p.margin,p.actuator,max_steps=4,semantic_weight=2.)
    o,_=e.reset(seed=1007)
    with torch.no_grad():a=p.act(tensors(o),True)[0].numpy()
    _,reward,_,_,info=e.step(a)
    assert info['agent_rewards'].shape==(5,)
    assert reward==pytest.approx(info['agent_rewards'].mean())
    assert reward==pytest.approx(sum(e.reward_components[-1].values()))
    assert np.isfinite(info['agent_rewards']).all()


def test_m39_failfast_and_plateau_gates():
    from bench.run_m39_pilot import strict_go,plateau,parser,train_args
    cli=parser().parse_args([]);a=train_args(cli,'full')
    assert a.action_repeat==4 and a.max_steps==1400 and a.eval_episodes==9
    assert not strict_go({'SR':1},{},{},{},True)
    assert not plateau([{'episode':0,'SR':0,'anchor_AAS':0}])
    assert plateau([{'episode':i,'SR':1.,'anchor_AAS':.8} for i in (40,80,120)])


def test_m310_lazy_observation_does_not_change_physics(cache):
    import env.swarm_env as module
    torch.manual_seed(7);p=GLMAPolicy(cache.input_dim)
    a=SwarmEnv(cache,p.adapter,p.margin,p.actuator,max_steps=8)
    b=SwarmEnv(cache,p.adapter,p.margin,p.actuator,max_steps=8)
    a.reset(seed=1007);b.reset(seed=1007)
    for t in range(8):
        action=np.zeros((5,6));oa,ra,ta,xa,ia=a.step(action)
        ob,rb,tb,xb,ib=b.step(action,observe=t%4==3)
        np.testing.assert_array_equal(a._positions(),b._positions())
        assert ra==rb and ta==tb and xa==xb
        np.testing.assert_allclose(ia['agent_rewards'],ib['agent_rewards'])
        if t%4==3:
            for k in oa:np.testing.assert_array_equal(oa[k],ob[k])
        elif not b.finished:assert ob is None


def test_m310_certificate_cache_invalidates_and_preserves_gradient():
    from core.manifold import SpectralCapLinear,outward_norm_bound
    layer=SpectralCapLinear(4,3,.9);x=torch.ones(2,4)
    y=layer(x);cached=layer._bound_key;y.sum().backward();assert layer.weight.grad.norm()>0
    with torch.no_grad():layer.weight.mul_(2)
    layer(x);assert layer._bound_key!=cached
    assert outward_norm_bound(layer.effective_weight())<=.9


def test_m310_live_progress_is_flushed():
    from bench.run_m39_pilot import progress_logger
    class Sink:
        text='';flushed=False
        def write(self,s):self.text+=s
        def flush(self):self.flushed=True
    s=Sink();progress_logger(s,'Full')({'kind':'dev','episode':40,'metrics':{'SR':0.,'CR':0.,'AAS':.2}})
    assert s.flushed and 'Full dev ep 40' in s.text


def test_m311_every_semantic_head_row_has_physical_gradient(cache):
    torch.manual_seed(7);p=GLMAPolicy(cache.input_dim)
    e=SwarmEnv(cache,p.adapter,p.margin,p.actuator,max_steps=4);o,_=e.reset(seed=1007)
    a,lp,_=p.act_agents(tensors(o));(-lp.mean()).backward()
    assert torch.all(p.semantic_head.weight.grad.norm(dim=1)>1e-7)
    assert p.proprio[1].in_features==24


def test_m311_style_vanishes_inside_capture_zone():
    from env.swarm_env import progress_style_reward
    w=np.array([0.,1.,0.])
    assert progress_style_reward(.01,.02,1.7,3.,0.,w,2.,distance=.3)==0
    assert progress_style_reward(.01,.02,1.7,3.,0.,w,2.,distance=2.)>0


def test_m311_capture_cost_discourages_hovering(cache):
    p=GLMAPolicy(cache.input_dim);e=SwarmEnv(cache,p.adapter,p.margin,p.actuator,max_steps=4)
    e.reset(seed=1007);_,_,_,_,info=e.step(np.zeros((5,6)))
    assert e.reward_components[-1]['capture_cost']<0
    assert e.reward_components[-1]['terminal_bonus']==0
    assert info['episode']['max_agent_dist']>=info['episode']['goal_distance_mean'] if 'episode' in info else True


def test_m312_goal_branch_is_learned_and_has_unsaturated_signed_gradients(cache):
    torch.manual_seed(7);p=GLMAPolicy(cache.input_dim)
    assert torch.count_nonzero(p.goal_actor.weight)==0
    e=SwarmEnv(cache,p.adapter,p.margin,p.actuator,max_steps=4);o,_=e.reset(seed=1007)
    d,_=p.distribution_value(tensors(o));d.mean.sum().backward()
    assert p.goal_actor.weight.grad.norm()>0
    assert p.semantic_head.weight.grad.norm(dim=1).min()>0
    with torch.no_grad():p.actor.bias.fill_(1e6)
    d,_=p.distribution_value(tensors(o));assert d.mean.abs().max()<=.8


def test_m312_velocity_governor_all_channels_and_capture_cost(cache):
    p=GLMAPolicy(cache.input_dim);e=SwarmEnv(cache,p.adapter,p.margin,p.actuator,max_steps=4);e.reset(seed=1007)
    prev=e.velocity_reference_filtered.copy();e.acceleration_reference(np.full((5,6),100.))
    assert np.max(np.linalg.norm(e.velocity_reference_filtered-prev,axis=1))<=.8*e.dt+1e-10
    assert np.max(np.linalg.norm(e.velocity_reference_filtered,axis=1))<=.8


def test_m313b_altitude_taper_and_authority_span():
    p=GLMAPolicy(16);raw=torch.zeros(1,21);raw[:,2]=-1.4;raw[:,4]=.42
    goal=torch.tensor([[0.,3.,0.]]);logits=torch.tensor([[0.,3.,0.]])
    speeds=[]
    for w in torch.eye(3):
        cap,bias,smooth=p.modulation_parameters(w[None],raw,goal)
        command=p.modulate_navigation(logits,w[None],raw,goal)
        speeds.append(float(command.norm()))
        if w[1]==1:
            assert bias.item()==pytest.approx(float(.2*np.tanh(-.76)),abs=1e-6)
            assert p.modulation_parameters(w[None],raw,goal*.05)[1].item()==0
    assert min(speeds)==pytest.approx(.45975,abs=.003) and (.9<max(speeds)<1.05)


def test_m313b_balanced_optimal_style_credit():
    from env.swarm_env import progress_style_reward
    targets=[(.78,1.42,0.),(.61,1.69,0.),(.43,1.42,0.)]
    totals=[]
    for i,(v,h,j) in enumerate(targets):
        # Per-metre normalization: pure intents earn equal optimal credit.
        totals.append(float(progress_style_reward(.01,.02,h,3.,j,np.eye(3)[i],8.,distance=3.,speed=v)))
    np.testing.assert_allclose(totals,[.08,.08,.08],atol=1e-10)


def test_m314_centering_uses_only_training_anchors(cache):
    p=GLMAPolicy(cache.input_dim)
    z=p.adapter(p.training_anchor_contexts);centered=p.condition_latent(z)
    unit=torch.nn.functional.normalize(centered,dim=-1);cos=unit@unit.T
    assert torch.max(cos-torch.eye(3))<.1
    assert p.semantic_head.bias.requires_grad
    assert set(p.training_anchor_contexts.shape)==set((3,cache.input_dim))


def test_m314_recorded_physics_return_matrix_diagonal():
    from bench.reward_audit import matrix,intent_weights
    path=ROOT/'results/m317/reference_trajectories.json'
    records=json.loads(path.read_text())
    records=[[{k:np.asarray(v) if isinstance(v,list) else v for k,v in f.items()} for f in rr] for rr in records]
    m=matrix(records,intent_weights(FrozenCache()),gamma=.999,strength=8.)
    for i in range(3):assert m[i,i]>np.max(np.delete(m[i],i))+1.


def test_m315_post_ln_anchor_mean_and_logits_are_zero(cache):
    p=GLMAPolicy(cache.input_dim)
    with torch.no_grad():p.z_condition.bias.fill_(.7);p.z_condition.weight.mul_(1.7)
    z=p.condition_latent(p.adapter(p.training_anchor_contexts))
    assert z.mean(0).norm()<1e-5
    torch.testing.assert_close(p.semantic_head(z).mean(0),p.semantic_head.bias,atol=1e-5,rtol=0)


def test_m315_zero_goal_at_rest_has_no_translation_bias(cache):
    p=GLMAPolicy(cache.input_dim);e=SwarmEnv(cache,p.adapter,p.margin,p.actuator,max_steps=4)
    o,_=e.reset(seed=1007);o['proprio'][:,18:21]=0;o['proprio'][:,3:6]=0
    with torch.no_grad():p.actor.bias.fill_(10);d,_=p.distribution_value(tensors(o))
    torch.testing.assert_close(d.mean,torch.zeros_like(d.mean),atol=1e-7,rtol=0)


def test_m315_cruise_regulation_cannot_be_cancelled_by_actor_sink():
    p=GLMAPolicy(16);raw=torch.zeros(1,21);raw[:,2]=-1.2
    goal=torch.tensor([[0.,4.,0.]]);omega=torch.tensor([[0.,1.,0.]])
    cmd=p.modulate_navigation(torch.tensor([[0.,1.,10.]]),omega,raw,goal)
    assert cmd[0,2]<0 # NED upward despite arbitrarily positive actor z.


def test_hotfix_atomic_json_numpy_tensor_path_and_strict_finite(tmp_path):
    from train.train_ppo import atomic_json
    path=tmp_path/'nested.json'
    atomic_json(path,{'flag':np.bool_(True),'n':np.int64(7),'f':np.float32(.5),
                      'nested':[{'a':np.array([np.bool_(False)])},Path('x'),torch.tensor(3),torch.tensor([1.,2.])]})
    assert json.loads(path.read_text())=={'flag':True,'n':7,'f':.5,'nested':[{'a':[False]},'x',3,[1.,2.]]}
    original=path.read_bytes()
    for value in [np.float32(np.nan),np.float64(np.inf),np.array([-np.inf]),torch.tensor(float('nan'))]:
        with pytest.raises(ValueError):atomic_json(path,{'nested':[value]})
        assert path.read_bytes()==original


def test_hotfix_completed_report_recovery_has_no_training_call():
    import inspect
    from bench.run_m39_pilot import recover_report
    assert 'train_run(' not in inspect.getsource(recover_report)


def test_m316b_sparse_bias_one_vs_rest_and_trainable():
    p=GLMAPolicy(3,3)
    assert p.semantic_head.bias.requires_grad
    z=torch.eye(3)-torch.ones(3,3)/3
    with torch.no_grad():p.semantic_head.weight.copy_(6*torch.eye(3));p.semantic_head.bias.fill_(-1)
    w=torch.sigmoid(p.semantic_head(z))
    assert torch.diag(w).min()>.85
    assert w[~torch.eye(3,dtype=torch.bool)].max()<.15
    w.sum().backward();assert p.semantic_head.bias.grad.abs().sum()>0


def test_m316b_cruise_authority_and_care_altitude():
    p=GLMAPolicy(16);raw=torch.zeros(1,21);raw[:,2]=-1.42;goal=torch.tensor([[0.,3.,0.]])
    caps=[float(p.modulation_parameters(w[None],raw,goal)[0]) for w in torch.eye(3)]
    np.testing.assert_allclose(caps,[1.328,.628,.473],atol=1e-6)
    care=p.modulation_parameters(torch.tensor([[0.,0.,1.]]),raw,goal)
    assert abs(float(care[1]))<1e-7


def test_m316b_cosine_schedule_endpoints():
    multiplier=lambda f:.2+.4*(1+np.cos(np.pi*f))
    assert multiplier(0)==pytest.approx(1) and multiplier(1)==pytest.approx(.2)


def test_m317_altitude_regulation_with_small_xy_and_large_dz():
    p=GLMAPolicy(16);raw=torch.zeros(1,21);raw[:,2]=-3.2
    goal=torch.tensor([[.1,.1,1.8]]);w=torch.tensor([[0.,1.,0.]])
    _,bias,_=p.modulation_parameters(w,raw,goal)
    assert bias.item()>0
    cmd=p.modulate_navigation(torch.tensor([[0.,0.,-100.]]),w,raw,goal)
    assert cmd[0,2]>0 # NED downward, even with residual asking to climb.


def test_m317_real_reference_no_inversion_and_diagonal():
    r=json.loads((ROOT/'results/m317/AFTER_RETURNS.json').read_text())
    m=np.array(r['matrix']);assert all(m[i,i]>np.max(np.delete(m[i],i))+.5 for i in range(3))
    assert r['safety_margin']>.5 and r['urgency_margin']>.5


def test_m317_flat_sweep_cannot_pass_gate():
    from bench.run_m39_pilot import strict_go
    assert not strict_go({'SR':0},{'physical_sweep_speed_span':.0009,'physical_sweep_rho':1.},{},{},True)


def test_m318b_all_semantic_rows_receive_mean_gradients(cache):
    torch.manual_seed(7);p=GLMAPolicy(cache.input_dim)
    e=SwarmEnv(cache,p.adapter,p.margin,p.actuator,max_steps=4);o,_=e.reset(seed=7)
    norms=[]
    for speed in (.3,.7):
        o['proprio'][:,4]=speed;p.zero_grad()
        d,_=p.distribution_value(tensors(o));d.mean.sum().backward()
        row=p.semantic_head.weight.grad.norm(dim=1)
        assert torch.all(row>1e-7);norms.append(row.tolist())
    (ROOT/'results/m318b/GRADIENTS.json').write_text(json.dumps(norms))


def test_m318b_zero_head_initialization_is_prompt_unbiased(cache):
    p=GLMAPolicy(cache.input_dim);assert torch.count_nonzero(p.semantic_head.weight)==0
    w=p.modulation(p.adapter(p.training_anchor_contexts))
    torch.testing.assert_close(w,w[0].expand_as(w))


def test_m318b_real_deterministic_and_noisy_return_diagonal():
    r=json.loads((ROOT/'results/m318b/REFERENCES.json').read_text())
    for name in ('deterministic','stochastic'):
        m=np.array(r[name]['matrix'])
        assert all(m[i,i]>np.max(np.delete(m[i],i))+.1 for i in range(3))


def test_m318b_remaining_gaps_and_strict_json(tmp_path):
    from bench.run_m39_pilot import report_gaps
    from train.train_ppo import atomic_json
    r={'GO':False,'status':'navigation_gate_failed','reason':'Canonical SR below80%'}
    r['remaining_gaps']=report_gaps(r);atomic_json(tmp_path/'report.json',r)
    assert json.loads((tmp_path/'report.json').read_text())['remaining_gaps']==['Canonical SR below80%']
    assert report_gaps({'GO':True,'remaining_gaps':['stale']})==[]


def test_m318b_remaining_gaps_does_not_preserve_stale_pending():
    from bench.run_m39_pilot import report_gaps
    assert report_gaps({'GO':False,'status':'execution_failed','error':'solver failure','remaining_gaps':['pending']})==['solver failure']


def test_m319_finite_episode_targets_are_true_discounted_returns():
    rewards=np.array([[1.,2.],[3.,4.],[5.,6.]],np.float32)
    a,r=gae(rewards,np.ones_like(rewards)*77,np.zeros(2),[False,False,False],gamma=.999,lam=1.)
    expected=np.array([rewards[0]+.999*rewards[1]+.999**2*rewards[2],rewards[1]+.999*rewards[2],rewards[2]])
    np.testing.assert_allclose(r,expected,atol=2e-5)
    assert r.max()<20 # Cannot bootstrap a constant77 into these finite returns.


def test_m319_learned_policy_counterfactual_returns():
    m=np.array(json.loads((ROOT/'results/m319/AFTER.json').read_text())['matrix'])
    assert all(m[i,i]>np.max(np.delete(m[i],i)) for i in range(3))


def test_m319_gradient_audit_does_not_claim_pass_for_wrong_directions():
    r=json.loads((ROOT/'results/m319/AFTER.json').read_text())
    g=np.array([x['direction'] for x in r['gradients']])
    assert g.shape==(3,3) and np.isfinite(g).all()
    gate=all(g[i,i]>0 and g[i,i]>np.max(np.delete(g[i],i)) for i in range(3))
    assert gate==r['gradient_gate_passed']
    if not gate:assert r['GO'] is False # Never call an incorrect gradient a pass.


def test_m320_episode_semantic_surrogate_exact_ratio():
    p=GLMAPolicy(16);new=torch.tensor([.1,-.2],requires_grad=True);old=torch.tensor([.0,.0]);a=torch.tensor([2.,-1.])
    expected=-torch.minimum(new.exp()*a,new.exp().clamp(.8,1.2)*a).mean()
    torch.testing.assert_close(p.episode_surrogate(new,old,a),expected)


def test_m320_held_semantics_detached_and_eval_is_mean(cache):
    torch.manual_seed(7);p=GLMAPolicy(cache.input_dim);e=SwarmEnv(cache,p.adapter,p.margin,p.actuator,max_steps=4);o,_=e.reset(seed=7);obs=tensors(o)
    sample,oldlp,baseline=p.begin_semantic_episode(obs['context'],.85)
    a,lp,_=p.act_agents(obs);b,_,_=p.act_agents(obs)
    torch.testing.assert_close(a[:,3:],b[:,3:]);torch.testing.assert_close(a[0,3:],sample)
    p.zero_grad();(-lp.mean()).backward();assert p.semantic_head.weight.grad is None
    with torch.no_grad():ev=p.act(obs,True)[0];z=p.condition_latent(p.adapter(obs['context']));torch.testing.assert_close(ev[0,3:],p.semantic_head(z))
    dist,value=p.episode_distribution(obs['context'],.85);p.zero_grad();(-dist.log_prob(sample).sum()).backward()
    assert p.semantic_head.weight.grad.norm()>0 and not oldlp.requires_grad and baseline.numel()==1
    p.end_semantic_episode();assert p._episode_logits is None


def test_m320_no_prompt_id_episode_policy_and_unbiased_initial(cache):
    import inspect
    p=GLMAPolicy(cache.input_dim)
    assert 'prompt_id' not in inspect.signature(p.begin_semantic_episode).parameters
    assert torch.count_nonzero(p.semantic_head.weight)==0
    w=p.modulation(p.adapter(p.training_anchor_contexts));torch.testing.assert_close(w,w[0].expand_as(w))


def test_m320_episode_return_is_mean_agents_and_single_reward_scale():
    from train.train_ppo import discounted_episode_return
    r=discounted_episode_return([np.full(5,.1),np.full(5,.2)],.999)
    assert r==pytest.approx(.2998)


def test_m320_learned_trunk_returns_and_honest_gradient_gate():
    r=json.loads((ROOT/'results/m320/REPORT_M320.json').read_text());m=np.array(r['matrix'])
    assert all(m[i,i]>np.max(np.delete(m[i],i))+2.5 for i in range(3))
    assert 25<r['style_totals'][0]<35
    g=np.array(r['gradient_directions']);gate=all(g[i,i]>0 and g[i,i]>np.max(np.delete(g[i],i)) for i in range(3))
    assert bool(gate)==r['gradient_gate']
    if not gate:assert r['GO'] is False


def test_m329_stage_readiness_and_persistence():
    from train.train_ppo import semantic_phase
    def rows(sr,speed):return [{'episode':i,'SR':sr,'mean_speed':speed,'ep_det_mag':.90} for i in range(120)]
    assert semantic_phase(64,rows(1.,.6))==(False,0)
    assert semantic_phase(65,rows(.9,.50))==(False,0)
    assert semantic_phase(75,rows(.9,.53))==(True,0)
    assert semantic_phase(75,rows(.9,.49))==(False,0)
    assert semantic_phase(95,rows(.8,.3))==(False,0)
    assert semantic_phase(100,rows(.8,.3))==(False,0)
    assert semantic_phase(130,rows(.8,.3))==(True,0)
    assert semantic_phase(110,rows(.79,.7))==(False,0)
    assert semantic_phase(120,[{'episode':65,'SR':0.,'mean_speed':0.,'semantic_active':True}])==(True,55)


def test_m321_broad_reward_has_useful_speed_tails():
    from env.swarm_env import progress_style_reward
    a=progress_style_reward(.01,.02,1.42,3.,0.,np.eye(3)[0],16.,3.,speed=.4)
    b=progress_style_reward(.01,.02,1.42,3.,0.,np.eye(3)[0],16.,3.,speed=.41)
    assert b>a>0 and b-a>1e-4


def test_m321_measured_monotone_paths_and_return_matrix():
    r=json.loads((ROOT/'results/m321/REPORT_M321.json').read_text())
    m=np.array(r['matrix'])
    assert all(m[i,i]>np.max(np.delete(m[i],i))+2.5 for i in range(3))
    for row in r['paths']:assert np.all(np.diff([x['return'] for x in row])>0)


def test_m321_orthogonal_gaussian_episode_gradient_gate():
    r=json.loads((ROOT/'results/m321/ORTHOGONAL_CHECK.json').read_text())
    g=np.array(r['directions'])
    assert all(g[i,i]>0 and g[i,i]>np.max(np.delete(g[i],i)) for i in range(3))
    cov=np.array(r['covariance'])
    np.testing.assert_allclose(cov,np.eye(3)*np.trace(cov)/3,atol=2e-6)


def test_m322_navigation_and_style_reward_channels(cache):
    p=GLMAPolicy(cache.input_dim);e=SwarmEnv(cache,p.adapter,p.margin,p.actuator,max_steps=4,semantic_weight=16.)
    e.reset(seed=7);_,r,_,_,info=e.step(np.zeros((5,3)))
    np.testing.assert_allclose(info['agent_navigation_rewards']+info['agent_style_rewards'],info['agent_rewards'])
    assert info['agent_style_rewards'].mean()==pytest.approx(e.reward_components[-1]['semantic_cost'])
    from train.train_ppo import completion_style_return
    terms=[{'semantic_cost':3.,'goal_progress':10000.},{'semantic_cost':7.,'arrival':1000.}]
    assert completion_style_return(terms,.5,False)==pytest.approx(.5)
    assert completion_style_return(terms,0.,False)==0
    assert completion_style_return(terms,1.,True)==0


def test_m322_w1_never_has_positive_speed_authority():
    p=GLMAPolicy(16);raw=torch.zeros(1,21);raw[:,2]=-1.42;goal=torch.tensor([[0.,3.,0.]])
    w=torch.tensor([[.4,.4,.4]],requires_grad=True)
    cap,bias,persistence=p.modulation_parameters(w,raw,goal)
    g=torch.autograd.grad(cap.sum(),w,retain_graph=True)[0]
    assert g[0,0]>0 and g[0,1]==0 and g[0,2]<0
    assert torch.autograd.grad(bias.sum(),w)[0][0,1]<0 # NED upward velocity
    assert cap.item()<=1.05 and persistence.item()>0


def test_m322_antithetic_log_probability_and_pair_baseline(cache):
    from train.train_ppo import paired_semantic_advantages
    p=GLMAPolicy(cache.input_dim);ctx=p.training_anchor_contexts[0];eps=torch.tensor([.2,-.4,.6])
    plus=p.begin_semantic_episode(ctx,.9,eps)[0];p.end_semantic_episode()
    minus=p.begin_semantic_episode(ctx,.9,-eps)[0];p.end_semantic_episode()
    d,_=p.episode_distribution(ctx,.9)
    torch.testing.assert_close(plus+minus,2*d.mean)
    torch.testing.assert_close(d.log_prob(plus),d.log_prob(minus))
    values=torch.tensor([12.,8.,40.,10.])
    a=paired_semantic_advantages(values)
    torch.testing.assert_close(a,torch.tensor([.2,-.2,1.5,-1.5]))
    torch.testing.assert_close(a,paired_semantic_advantages(values+torch.tensor([50.,50.,100.,100.])))
    with pytest.raises(ValueError):paired_semantic_advantages(torch.tensor([1.]))


def test_m322_orthogonal_gaussian_sampler_is_isotropic():
    from train.train_ppo import orthogonal_gaussian_directions
    g=torch.Generator().manual_seed(1700);d=orthogonal_gaussian_directions(g)
    cov=d.T@d/3
    torch.testing.assert_close(cov,torch.eye(3)*cov.trace()/3,atol=1e-6,rtol=1e-6)
    # No direction is selected using returns, prompts, tests or evaluation AAS.
    assert d.shape==(3,3) and torch.isfinite(d).all()


def test_m322_style_weight_cannot_change_navigation_targets(cache):
    torch.manual_seed(11);p=GLMAPolicy(cache.input_dim)
    a=SwarmEnv(cache,p.adapter,p.margin,p.actuator,max_steps=10,semantic_weight=0.)
    b=SwarmEnv(cache,p.adapter,p.margin,p.actuator,max_steps=10,semantic_weight=16.)
    a.reset(seed=11);b.reset(seed=11);style=0.
    for _ in range(6):
        action=np.tile([0.,.5,0.,-1.,-1.,-1.],(5,1))
        _,_,_,_,ia=a.step(action);_,_,_,_,ib=b.step(action)
        np.testing.assert_allclose(ia['agent_navigation_rewards'],ib['agent_navigation_rewards'])
        style+=float(ib['agent_style_rewards'].sum())
    assert style>0


def test_m322_full_and_ablations_share_objective(tmp_path):
    from bench.run_m39_pilot import parser,train_args
    cli=parser().parse_args(['--output',str(tmp_path)])
    rows=[train_args(cli,k,episodes=2) for k in ['full','no_ltopo','mlp']]
    for name in ['gamma','semantic_weight','semantic_warmup','epochs','action_repeat']:
        assert all(getattr(a,name)==getattr(rows[0],name) for a in rows)


def test_m322_episode_speed_band_is_physical_and_completion_gated():
    from train.train_ppo import completion_style_return
    parts=[{'semantic_cost':100.}];w=np.array([0.,1.,0.])
    own=completion_style_return(parts,1.,False,.54,w)
    slow=completion_style_return(parts,1.,False,.43,w)
    assert own>slow>0
    assert completion_style_return(parts,0.,False,.54,w)==0
    assert completion_style_return(parts,1.,True,.54,w)==0


def test_m322_mixed_held_semantic_batch_uses_each_recorded_sample(cache):
    from train.train_ppo import flatten_agent_batch
    torch.manual_seed(21);p=GLMAPolicy(cache.input_dim);e=SwarmEnv(cache,p.adapter,p.margin,p.actuator,max_steps=4)
    obs=tensors(e.reset(seed=21)[0]);actions=[];logps=[]
    for eps in [torch.tensor([.4,-.2,.7]),torch.tensor([-.4,.2,-.7])]:
        p.begin_semantic_episode(obs['context'],.9,eps);a,lp,_=p.act_agents(obs);actions.append(a.detach());logps.append(lp.detach());p.end_semantic_episode()
    batch=flatten_agent_batch({k:torch.stack([v,v]) for k,v in obs.items()})
    lp,_,_=p.evaluate_agents(batch,torch.stack(actions).reshape(10,1,6))
    torch.testing.assert_close(lp.flatten(),torch.cat(logps),atol=2e-6,rtol=2e-6)
    (-lp.mean()).backward();assert p.semantic_head.weight.grad is None


def test_m322_real_learned_trunk_return_and_gradient_gates():
    r=json.loads((ROOT/'results/m322/AFTER.json').read_text());m=np.array(r['matrix'])
    assert all(m[i,i]>max(v for j,v in enumerate(m[i]) if j!=i)+2.5 for i in range(3))
    assert min(r['cross_channel_margins'])>0
    g=np.array(r['gradient_directions'])
    assert all(g[i,i]>0 and g[i,i]>np.max(np.delete(g[i],i)) for i in range(3))


def test_m323_semantic_schedule_and_equal_ablation_defaults(tmp_path):
    from train.train_ppo import parser,semantic_lr_multiplier
    from bench.run_m39_pilot import parser as pilot_parser,train_args
    a=parser().parse_args([])
    assert a.semantic_lr==.018 and a.semantic_epochs==6 and a.pair_adv_scale==10.
    assert a.semantic_warmup==65 and a.semantic_target_kl==.20
    assert semantic_lr_multiplier(0)==pytest.approx(1.)
    assert semantic_lr_multiplier(28)==pytest.approx(1.)
    assert semantic_lr_multiplier(65)==pytest.approx(1.)
    assert semantic_lr_multiplier(120)==pytest.approx(.005)
    assert semantic_lr_multiplier(160)==pytest.approx(.005)
    cli=pilot_parser().parse_args(['--output',str(tmp_path)])
    runs=[train_args(cli,k) for k in ['full','no_ltopo','mlp']]
    for name in ['semantic_lr','semantic_epochs','semantic_warmup','pair_adv_scale','semantic_target_kl']:
        assert all(getattr(r,name)==getattr(a,name) for r in runs)


def test_m323_semantic_step_backtracking_enforces_gaussian_kl():
    from train.train_ppo import semantic_optimizer_step
    p=torch.nn.Parameter(torch.zeros(3));opt=torch.optim.Adam([p],lr=2.)
    (-p.sum()).backward();old=torch.zeros(3)
    scale,kl=semantic_optimizer_step(opt,[p],lambda:torch.distributions.Normal(p,torch.ones(3)),old,.025)
    assert 0<scale<1 and kl<=.025 and p.min()>0


def test_m323_soft_outer_logit_band_keeps_gradient():
    from train.train_ppo import semantic_logit_regularization
    x=torch.tensor([3.,-3.],requires_grad=True);semantic_logit_regularization(x).backward()
    assert x.grad[0]>0 and x.grad[1]<0


def test_m324b_only_authorized_sweep_go_condition_changes():
    import ast
    before=ast.parse((ROOT/'results/m324/run_m39_pilot.py.before').read_text())
    after=ast.parse((ROOT/'bench/run_m39_pilot.py').read_text())
    class RemoveAuthorizedSweep(ast.NodeTransformer):
        def visit_If(self,node):
            text=ast.unparse(node.test)
            if 'physical_sweep_speed_span' in text or 'interpolation_sweep_passes' in text:return None
            return self.generic_visit(node)
    for name in ['strict_go','plateau','report_gaps']:
        a=next(x for x in before.body if isinstance(x,ast.FunctionDef) and x.name==name)
        b=next(x for x in after.body if isinstance(x,ast.FunctionDef) and x.name==name)
        assert ast.dump(RemoveAuthorizedSweep().visit(a))==ast.dump(RemoveAuthorizedSweep().visit(b))


def test_m324_continuous_context_is_exact_real_text_interpolation(cache):
    p=GLMAPolicy(cache.input_dim);e=SwarmEnv(cache,p.adapter,p.margin,p.actuator,max_steps=4)
    context=cache.context(2,'hospital_wards_0');dim=cache.data['text'].shape[1]
    context[:dim]=torch.as_tensor(.5*(cache.data['text'][0]+cache.data['text'][2])*cache.manifest['context_scale'])
    obs,_=e.reset(seed=7,options={'context_override':context})
    torch.testing.assert_close(torch.as_tensor(obs['context']),context)
    torch.testing.assert_close(context[dim:],cache.context(2,'hospital_wards_0')[dim:])
    with pytest.raises(ValueError):e.reset(seed=7,options={'context_override':torch.ones(2)})


def test_m324_velocity_mean_envelope_and_finite_capture(cache):
    p=GLMAPolicy(cache.input_dim);e=SwarmEnv(cache,p.adapter,p.margin,p.actuator,max_steps=4);obs=tensors(e.reset(seed=7)[0])
    with torch.no_grad():p.goal_actor.weight.fill_(20.)
    for distance in [0.,.2,.35,.8,3.,10.]:
        o={k:v.clone() for k,v in obs.items()};o['proprio'][:,18:21]=distance
        d,_=p.distribution_value(o,per_agent=True)
        assert torch.isfinite(d.mean).all() and d.mean.norm(dim=-1).max()<=1.05+1e-6


def test_m324_kl_backtracking_uses_new_limit():
    from train.train_ppo import semantic_optimizer_step
    p=torch.nn.Parameter(torch.zeros(3));opt=torch.optim.Adam([p],lr=2.);(-p.sum()).backward()
    scale,kl=semantic_optimizer_step(opt,[p],lambda:torch.distributions.Normal(p,torch.ones(3)),torch.zeros(3),.15)
    assert 0<scale<=1 and kl<=.15


def test_m324b_strong_outer_logit_penalty_is_exact():
    from train.train_ppo import semantic_logit_regularization
    x=torch.tensor([2.3,2.4,2.5,-3.],requires_grad=True)
    expected=1e-5*x.square().mean()+.5*torch.relu(x.abs()-2.4).square().mean()
    torch.testing.assert_close(semantic_logit_regularization(x),expected)
    expected.backward();assert x.grad[2]>.02 and x.grad[3]<-.14


@pytest.mark.parametrize('field,value',[('interp_sweep_rho',.799999),('interp_sweep_speed_span',.099999),('interp_sweep_QP_failures',1),('interp_sweep_tracking_violations',1),('interp_sweep_rho',float('nan')),('interp_sweep_speed_span',float('inf'))])
def test_m324b_interpolation_gate_rejects_violations(field,value):
    from bench.run_m39_pilot import interpolation_sweep_passes
    row={'interp_sweep_rho':.80,'interp_sweep_speed_span':.10,'interp_sweep_QP_failures':0,'interp_sweep_tracking_violations':0}
    assert interpolation_sweep_passes(row)
    row[field]=value;assert not interpolation_sweep_passes(row)


def test_m324b_numeral_remains_diagnostic_and_summary_is_labelled(capsys):
    import copy
    from bench.run_m39_pilot import strict_go,print_summary,interpolation_sweep_passes
    proof=json.loads((ROOT/'results/m324/PRE_PILOT_PROOF.json').read_text());full=copy.deepcopy(proof['frozen_head_evaluation'])
    no={'QP_failures':0,'tracking_violations':0,'CR':0.,'anchor_AAS':full['anchor_AAS']-.1,'hybrid_raw_AAS':full['hybrid_raw_AAS']-.1}
    mlp={'QP_failures':0,'tracking_violations':0,'CR':0.,'SR':full['SR']}
    assert full['physical_sweep_rho']<0 and interpolation_sweep_passes(full)
    assert strict_go({'SR':0.},full,no,mlp,True)
    full['interp_sweep_rho']=.79;assert not strict_go({'SR':0.},full,no,mlp,True)
    full.update(model='fixture',episode=0)
    print_summary({'curve':[full],'GO':False})
    out=capsys.readouterr().out;assert 'interp_rho interp_span num_rho num_span' in out
    assert 'physical_sweep_episodes' in full


def test_m325_lr_final_floor():
    from train.train_ppo import semantic_lr_multiplier
    assert semantic_lr_multiplier(28)==pytest.approx(1.)
    for age in [120,160,200,240]:assert .018*semantic_lr_multiplier(age)==pytest.approx(.00009)


def test_m327_two_stage_schedule():
    from train.train_ppo import semantic_lr_multiplier,semantic_kl_limit,semantic_exploration_sigma,navigation_lr_multiplier,navigation_tail_multiplier
    for age in [0,45]:
        assert semantic_lr_multiplier(age)==pytest.approx(1.)
        assert semantic_kl_limit(age)==pytest.approx(.2)
    assert semantic_lr_multiplier(65)==pytest.approx(1.)
    assert semantic_kl_limit(65)==pytest.approx(.2)
    for age in [120,200]:
        assert semantic_lr_multiplier(age)==pytest.approx(.005)
        assert semantic_kl_limit(age)==pytest.approx(.01)
        assert semantic_exploration_sigma(age)==pytest.approx(.3)
    assert semantic_exploration_sigma(0)==pytest.approx(.9)
    assert semantic_exploration_sigma(90)==pytest.approx(.45)
    for ep in [0,80,239]:
        assert navigation_lr_multiplier(ep,240,0,False)==1.
        assert navigation_lr_multiplier(ep,240,20,True)==0.
        assert navigation_tail_multiplier(20,True)==0.


@pytest.mark.parametrize('kind',['full','no_ltopo','mlp'])
def test_m328_stage2_awr_updates_head_only_on_real_training_contexts(cache,kind):
    from train.train_ppo import configure_training_stage
    from baselines.factory import build_policy
    p=build_policy(cache,encoder_type='mlp' if kind=='mlp' else 'attention')
    configure_training_stage(p,False)
    assert not p.semantic_head.weight.requires_grad
    configure_training_stage(p,True)
    before={k:v.clone() for k,v in p.state_dict().items()}
    assert {n for n,q in p.named_parameters() if q.requires_grad}=={'semantic_head.weight','semantic_head.bias'}
    assert not p.training
    from train.train_ppo import awr_update
    with torch.no_grad():
        z=p.condition_latent(p.adapter(p.training_anchor_contexts))
    replay=[]
    for i in range(3):
        ell=torch.full((3,),-2.2);ell[i]=2.2
        replay.append({'z':z[i].clone(),'ell':ell,'return':5.})
    awr_update(p.semantic_head,replay)
    assert any(not torch.equal(before[k],v) for k,v in p.state_dict().items() if k.startswith('semantic_head.'))
    for k,v in p.state_dict().items():
        if not k.startswith('semantic_head.'):assert torch.equal(before[k],v),k


def test_m328_local_awr_weights_balance_duplicated_clusters():
    from train.train_ppo import awr_weights
    z=torch.tensor([[1.,0.]]*3+[[0.,1.]])
    w,b=awr_weights(z,torch.ones(4))
    assert w[:3].sum()==pytest.approx(float(w[3]),abs=1e-4)
    torch.testing.assert_close(b,torch.ones(4))


def test_m328_awr_convex_regression_and_schema():
    from train.train_ppo import awr_update
    z=torch.eye(3);head=torch.nn.Linear(3,3);D=[]
    for i in range(3):
        target=torch.full((3,),-2.2);target[i]=2.2
        D.append({'z':z[i],'ell':target,'return':5.})
    before=None
    for _ in range(20):
        stats=awr_update(head,D,lambda_w=.02)
        if before is None:before=stats['loss_before']
    w=torch.sigmoid(head(z)).detach()
    assert stats['loss_after']<before
    assert w.diag().min()>.78 and w[~torch.eye(3,dtype=torch.bool)].max()<.22
    with pytest.raises(ValueError):awr_update(head,[dict(D[0],prompt_id=0)])


def test_m328_awr_replay_serialization_exact_update_equivalence(tmp_path):
    from train.train_ppo import awr_update
    import copy
    head=torch.nn.Linear(3,3);other=copy.deepcopy(head);D=[]
    for i in range(3):
        target=torch.full((3,),-2.2);target[i]=2.2
        D.append({'z':torch.eye(3)[i],'ell':target,'return':5.})
    torch.save({'head':head.state_dict(),'replay':D[:2]},tmp_path/'replay.pt')
    saved=torch.load(tmp_path/'replay.pt',weights_only=False);other.load_state_dict(saved['head'])
    resumed=saved['replay']+D[2:]
    awr_update(head,D);awr_update(other,resumed)
    for a,b in zip(head.parameters(),other.parameters()):torch.testing.assert_close(a,b,atol=0,rtol=0)


def test_m329_baseline_does_not_mix_cross_scene_cosine_neighbors():
    from train.train_ppo import awr_weights
    z=torch.tensor([[1.,0.],[1.,0.],[1.,.01],[1.,.01]])
    returns=torch.tensor([0.,2.,100.,102.])
    w,b=awr_weights(z,returns)
    torch.testing.assert_close(b,torch.tensor([1.,1.,101.,101.]))
    torch.testing.assert_close(w[:2],w[2:])


def test_m329_prior_exploration_avoids_early_head_feedback(cache):
    from train.train_ppo import begin_awr_episode,configure_training_stage
    p=GLMAPolicy(cache.input_dim);configure_training_stage(p,True)
    with torch.no_grad():p.semantic_head.bias.fill_(4.)
    eps=torch.tensor([.3,-.4,.6]);a=begin_awr_episode(p,p.training_anchor_contexts[0],1.6,eps,0)[0]
    torch.testing.assert_close(a,1.6*eps)
    b=begin_awr_episode(p,p.training_anchor_contexts[0],1.6,-eps,0)[0]
    torch.testing.assert_close(a+b,torch.zeros(3))


def test_m329_rolling_checkpoint_restore_uses_training_only():
    from train.train_ppo import stage1_rolling_decision
    good=[{'SR':1.,'mean_speed':.51,'ep_det_mag':.91}]*10
    action,score=stage1_rolling_decision(good,None)
    assert action=='save'
    assert score==pytest.approx((True,.91,.91,.51))
    bad=[{'SR':.4,'mean_speed':.35,'ep_det_mag':.61}]*10
    assert stage1_rolling_decision(bad,score)[0]=='restore'
    assert stage1_rolling_decision(good,score)[0]=='keep'


def test_m330_critic_dpg_replay_resume_and_off_channels(tmp_path):
    from train.train_ppo import critic_dpg_update
    import copy
    rng=torch.Generator().manual_seed(330)
    replay=[]
    for i in range(3):
        for _ in range(30):
            ell=torch.randn(3,generator=rng)*1.8;w=ell.sigmoid()
            reward=6*w[i]-2*(w.sum()-w[i])-.5*w.square().sum()
            replay.append({'z':torch.eye(3)[i],'ell':ell,'return':float(reward)})
    head=torch.nn.Linear(3,3)
    with torch.no_grad():head.weight.zero_();head.bias.fill_(-1.)
    other=copy.deepcopy(head)
    torch.save({'head':head.state_dict(),'replay':replay},tmp_path/'resume.pt')
    saved=torch.load(tmp_path/'resume.pt',weights_only=False);other.load_state_dict(saved['head'])
    result=critic_dpg_update(head,replay);critic_dpg_update(other,saved['replay'])
    for a,b in zip(head.parameters(),other.parameters()):torch.testing.assert_close(a,b,atol=0,rtol=0)
    w=head(torch.eye(3)).sigmoid().detach()
    assert w.diag().min()>.78
    assert w[~torch.eye(3,dtype=torch.bool)].max()<.22
    assert result['loss_after']<result['loss_before']
    with pytest.raises(ValueError):critic_dpg_update(head,[dict(replay[0],prompt_id=0)])


@pytest.mark.parametrize('kind',['full','no_ltopo','mlp'])
def test_m330_critic_dpg_freezes_body(cache,kind):
    from train.train_ppo import configure_training_stage,critic_dpg_update
    from baselines.factory import build_policy
    p=build_policy(cache,encoder_type='mlp' if kind=='mlp' else 'attention')
    configure_training_stage(p,True)
    before={k:v.clone() for k,v in p.state_dict().items()}
    with torch.no_grad():z=p.condition_latent(p.adapter(p.training_anchor_contexts))
    rng=torch.Generator().manual_seed(330);D=[]
    for i in range(3):
        for _ in range(10):
            ell=torch.randn(3,generator=rng);w=ell.sigmoid()
            D.append({'z':z[i],'ell':ell,'return':float(w[i]-w.sum()/3)})
    critic_dpg_update(p.semantic_head,D)
    for k,v in p.state_dict().items():
        if not k.startswith('semantic_head.'):assert torch.equal(v,before[k])


def test_m331_paired_ppo_midbatch_resume_and_schedule(tmp_path):
    import copy
    from train.train_ppo import paired_semantic_ppo_update,semantic_lr_multiplier,semantic_kl_limit,semantic_exploration_sigma
    torch.manual_seed(331);head=torch.nn.Linear(3,3)
    with torch.no_grad():head.weight.zero_();head.bias.fill_(-1.)
    opt=torch.optim.Adam(head.parameters(),lr=.018);D=[]
    for i in range(6):
        z=torch.eye(3)[i%3];mean=head(z).detach();eps=torch.randn(3)
        for sign in [1,-1]:
            ell=mean+sign*.9*eps;d=torch.distributions.Normal(mean,.9)
            D.append({'z':z,'ell':ell,'old_mean':mean,'old_logp':d.log_prob(ell).sum(),'sigma':.9,'return':float(ell.sigmoid()[i%3]*10)})
    # Interrupt with an unmatched half-pair. Optimizer and buffer resume exactly.
    torch.save({'head':head.state_dict(),'optimizer':opt.state_dict(),'batch':D[:7],'rng':torch.get_rng_state()},tmp_path/'mid.pt')
    saved=torch.load(tmp_path/'mid.pt',weights_only=False);other=copy.deepcopy(head);other.load_state_dict(saved['head']);op2=torch.optim.Adam(other.parameters(),lr=.018);op2.load_state_dict(saved['optimizer']);torch.set_rng_state(saved['rng'])
    stats=paired_semantic_ppo_update(head,opt,D,11);paired_semantic_ppo_update(other,op2,saved['batch']+D[7:],11)
    assert head.weight.abs().sum()>0
    for a,b in zip(head.parameters(),other.parameters()):torch.testing.assert_close(a,b,atol=0,rtol=0)
    assert stats['kl']<=.2
    with pytest.raises(ValueError):paired_semantic_ppo_update(head,opt,D[:6],11)
    with pytest.raises(ValueError):paired_semantic_ppo_update(head,opt,[dict(D[0],prompt_id=0)]+D[1:],11)
    for age in [0,72]:
        assert semantic_lr_multiplier(age)==pytest.approx(1.)
        assert semantic_kl_limit(age)==pytest.approx(.2)
    for age in [120,200]:
        assert semantic_lr_multiplier(age)==pytest.approx(.005)
        assert semantic_kl_limit(age)==pytest.approx(.01)
        assert semantic_exploration_sigma(age)==pytest.approx(.3)


@pytest.mark.parametrize('kind',['full','no_ltopo','mlp'])
def test_m331_head_only_paired_update(cache,kind):
    from train.train_ppo import configure_training_stage,paired_semantic_ppo_update
    from baselines.factory import build_policy
    p=build_policy(cache,encoder_type='mlp' if kind=='mlp' else 'attention');configure_training_stage(p,True)
    before={k:v.clone() for k,v in p.state_dict().items()};D=[]
    with torch.no_grad():z=p.condition_latent(p.adapter(p.training_anchor_contexts))
    for pair in range(6):
        x=z[pair%3];mean=p.semantic_head(x).detach();eps=torch.tensor([.4,-.7,.9])
        for sign in [1,-1]:
            ell=mean+sign*.9*eps;d=torch.distributions.Normal(mean,.9)
            D.append({'z':x,'ell':ell,'old_mean':mean,'old_logp':d.log_prob(ell).sum(),'sigma':.9,'return':float(ell.sigmoid()[pair%3]*10)})
    paired_semantic_ppo_update(p.semantic_head,torch.optim.Adam(p.semantic_head.parameters(),lr=.018),D,11)
    assert any(not torch.equal(v,before[k]) for k,v in p.state_dict().items() if k.startswith('semantic_head.'))
    assert all(torch.equal(v,before[k]) for k,v in p.state_dict().items() if not k.startswith('semantic_head.'))


def test_m331b_training_anchor_minimum_norm_and_resume(tmp_path):
    import copy
    from train.train_ppo import training_anchor_projector,paired_semantic_ppo_update
    anchors=torch.tensor([[1.,0.,0.,0.],[0.,1.,0.,0.],[-1.,-1.,0.,0.]])
    P=training_anchor_projector(anchors)
    head=torch.nn.Linear(4,3)
    with torch.no_grad():
        original=head(anchors).clone();head.weight.copy_(head.weight@P)
        torch.testing.assert_close(head(anchors),original)
        head.weight.zero_();head.bias.fill_(-1.)
    opt=torch.optim.Adam(head.parameters(),lr=.018);D=[]
    for pair in range(6):
        z=anchors[pair%3];mean=head(z).detach();eps=torch.tensor([.8,-.7,.5])
        for sign in [1,-1]:
            ell=mean+.9*sign*eps;d=torch.distributions.Normal(mean,.9)
            D.append({'z':z,'ell':ell,'old_mean':mean,'old_logp':d.log_prob(ell).sum(),'sigma':.9,'return':float(ell.sigmoid()[pair%3]*10)})
    # Exact optimizer/buffer resume, including an unmatched half-pair.
    torch.save({'head':head.state_dict(),'opt':opt.state_dict(),'buffer':D[:7]},tmp_path/'mid.pt')
    saved=torch.load(tmp_path/'mid.pt',weights_only=False);other=copy.deepcopy(head);other.load_state_dict(saved['head']);opt2=torch.optim.Adam(other.parameters(),lr=.018);opt2.load_state_dict(saved['opt'])
    paired_semantic_ppo_update(head,opt,D,11,anchor_features=anchors)
    paired_semantic_ppo_update(other,opt2,saved['buffer']+D[7:],11,anchor_features=anchors)
    for a,b in zip(head.parameters(),other.parameters()):torch.testing.assert_close(a,b,atol=0,rtol=0)
    torch.testing.assert_close(head.weight@(torch.eye(4)-P),torch.zeros_like(head.weight),atol=1e-7,rtol=0)
    assert head.weight.abs().sum()>0


def test_m333b_authority_window_and_snapshot_eligibility(tmp_path):
    from train.train_ppo import semantic_phase,stage1_rolling_decision,stage1_readiness_append,stage1_lr_multiplier
    mature=[{'episode':i,'SR':1.,'mean_speed':.55,'ep_det_mag':.92} for i in range(10)]
    immature=[dict(r,ep_det_mag=.61) for r in mature]
    assert semantic_phase(100,immature)==(False,0)
    assert semantic_phase(75,mature)==(True,0)
    assert stage1_rolling_decision(mature,None)[0]=='save'
    failed=mature[:-1]+[dict(mature[-1],SR=0.)]
    assert stage1_rolling_decision(failed,None)[0]=='keep'
    reset=stage1_readiness_append(mature,mature[-1],True)
    assert reset==[] and semantic_phase(130,reset)==(False,0)
    assert stage1_lr_multiplier(50,mature)==.5
    assert stage1_lr_multiplier(49,mature)==1.
    torch.save({'window':mature[:6]},tmp_path/'window.pt')
    resumed=torch.load(tmp_path/'window.pt',weights_only=False)['window']
    for r in mature[6:]:resumed=stage1_readiness_append(resumed,r)
    assert resumed==mature


def test_m333b_authority_is_noise_free_and_nonintrusive(cache):
    from train.train_ppo import measure_navigation_authority
    from baselines.factory import build_policy
    p=build_policy(cache);logits=torch.tensor([[[.2,.3,-.1]]]);omega=torch.ones_like(logits)*.269
    raw=torch.zeros(1,1,21);raw[...,2]=-1.4;goal=torch.ones(1,1,3)
    original=p.modulate_navigation
    with measure_navigation_authority(p,True) as samples:
        actual=p.modulate_navigation(logits,omega,raw,goal)
    torch.testing.assert_close(actual,original(logits,omega,raw,goal))
    assert samples==pytest.approx([float(torch.tanh(p.NAVIGATION_GAIN*logits).norm(dim=-1).mean())])
