import json
from pathlib import Path
import numpy as np
import pytest
import torch
from core.hocbf_qp import HOCBFQP,barrier_constraints
from bench._cold_qp_reference import barrier_constraints as cold_barriers,HOCBFQP as ColdQP
from encoders.cache import FrozenCache
from env.swarm_env import SwarmEnv
from baselines.factory import METHODS,LEARNED,build_policy,planner,choose_action
from bench.run_m3 import parser,finalize,main,configurations,episode_specs
from bench.stats import cohen_d,compare

@pytest.fixture(scope='module')
def cache():
    torch.set_num_threads(1);return FrozenCache()

@pytest.mark.parametrize('method',METHODS)
@pytest.mark.parametrize('shield',['off','hocbf'])
def test_same_interface_methods(method,shield,cache,monkeypatch):
    torch.manual_seed(7);policy=build_policy(cache,method) if method in LEARNED else None
    control=policy or build_policy(cache);controller=planner(cache,method)
    e=SwarmEnv(cache,control.adapter,control.margin,control.actuator,shield=shield=='hocbf',max_steps=8,action_gain=1.2)
    calls=[];solve=e.solver.solve if hasattr(e,'solver') else HOCBFQP.solve
    original=HOCBFQP.solve
    def spy(*a,**kw):calls.append(a[0]);return original(*a,**kw)
    monkeypatch.setattr(HOCBFQP,'solve',spy);obs,_=e.reset(seed=33)
    for t in range(4):
        action=choose_action(method,controller,policy,obs,e)
        assert action.shape==((5,6) if method=='GLMA-Full' else (5,3)) and np.isfinite(action).all()
        obs,_,term,trunc,info=e.step(action);assert not term and not trunc
    assert len(calls)==(4 if shield=='hocbf' else 0)
    if calls:assert all(s is e.solver for s in calls) and e.solver.setup_count==1 and e.solver.update_count==3
    assert np.isfinite(np.stack([s.pack() for s in e.states])).all()
    if method in ('MAPPO','PPO+CBF','HEIGHT'):
        x={k:torch.from_numpy(v.copy()) for k,v in obs.items()}
        with torch.no_grad():a=policy.act(x,True)[0];x['context']=torch.zeros_like(x['context']);b=policy.act(x,True)[0]
        torch.testing.assert_close(a,b)


def test_cached_qp_is_same_math_and_updates_structural_zeros(cache):
    torch.manual_seed(7);p=build_policy(cache);e=SwarmEnv(cache,p.adapter,p.margin,p.actuator,max_steps=48,shield_space='motor');e.reset(seed=101)
    e.solver=HOCBFQP(e.plants,.12,2.,2.,eps_abs=1e-9,eps_rel=1e-9)
    old=ColdQP(e.plants,.12,2.,2.,eps_abs=1e-9,eps_rel=1e-9)
    for t in range(12):
        new=e.solver.barriers(e.states,e.obstacles,e.semantic.delta)
        reference=cold_barriers(e.plants,e.states,e.obstacles,.12,e.semantic.delta,2.,2.)
        for k in ('h','psi1','A','rhs'):np.testing.assert_allclose(getattr(new,k),getattr(reference,k),atol=1e-12,rtol=1e-12)
        u=e.motor_reference(np.zeros((5,3)));a=e.solver.solve(e.states,e.obstacles,e.semantic.delta,u);b=old.solve(e.states,e.obstacles,e.semantic.delta,u)
        np.testing.assert_allclose(a.u,b.u,atol=2e-7)
        e.step(np.zeros((5,3)))
    assert e.solver.setup_count==1 and e.solver.update_count==23
    assert np.max(np.abs(e.states[0].R-np.eye(3)))>0


def test_failed_qp_does_not_forge_a_physics_sample(cache,monkeypatch):
    from core.hocbf_qp import QPInfeasible
    torch.manual_seed(3);p=build_policy(cache);e=SwarmEnv(cache,p.adapter,p.margin,p.actuator,max_steps=8);e.reset(seed=4)
    def fail(*a,**kw):raise QPInfeasible('deliberate mathematical fixture')
    monkeypatch.setattr(e.solver,'solve',fail);_,_,term,_,info=e.step(np.zeros((5,3)))
    assert term and info['shield_failure'] and not e.collision and len(e.positions)==1 and e.tick==0


def test_full_suite_plan_has_paired_stresses_and_no_duplicate_train_keys(cache):
    configs=configurations('full');assert len({c['name'] for c in configs})==len(configs)
    manifest=json.loads((cache.assets/'eval_manifest.json').read_text())
    for c in configs:
        rows=episode_specs(c,manifest,'full');assert len(rows)>=50
        if c['stress'].get('intensity_sweep'):assert len(rows)==2500
        if c['stress'].get('contradictory'):assert len(rows)==100
    for method in METHODS:
        if method!='GLMA-Full':assert {c['shield'] for c in configs if c['method']==method}=={'off','hocbf'}


@pytest.mark.skipif(__import__('os').environ.get('GLMA_NO_TRAINING')=='1',reason='Explicit zero-training verification')
def test_pilot_runner_two_workers_json_and_resume(tmp_path):
    a=finalize(parser().parse_args(['--preset','pilot','--workers','2','--output',str(tmp_path/'runner'),'--methods','SFM','MAPPO','HEIGHT']))
    result=main(a);assert 'GLMA-Full__hocbf' in result
    summary=tmp_path/'runner'/'aggregate.json';before=summary.read_bytes()
    paths=list((tmp_path/'runner'/'configs').glob('*/episodes/*.json'));times={p:p.stat().st_mtime_ns for p in paths}
    assert paths and all(json.loads(p.read_text())['metrics']['CR_percent'] in (0.,100.) for p in paths)
    stats=json.loads((tmp_path/'runner'/'statistics.json').read_text());assert stats['metrics']
    a.resume=True;main(a)
    assert all(p.stat().st_mtime_ns==times[p] for p in paths)
    assert summary.read_bytes()==before


def test_real_statistics_and_effect_size():
    groups={}
    for i,name in enumerate(('GLMA-Full__hocbf','other','third')):
        groups[name]=[{'seed':k,'metrics':{'SR':float(k%3!=0),'CR':float(k%7==0),'AAS':.1*k+.01*i,'SCS':.2*k+.02*i,'normalized_jerk':float(k+i)}} for k in range(50)]
    s=compare(groups,minimum_n=50)
    assert s['metrics']['AAS']['status']=='computed'
    assert s['metrics']['AAS']['anova']['p'] is not None
    assert 0<=s['metrics']['AAS']['dunnett']['other']['adjusted_p']<=1
    assert cohen_d([1,2,3],[2,3,4])==pytest.approx(-1.)


def test_density_and_lag_are_actual_environment_interventions(cache):
    torch.manual_seed(7);p=build_policy(cache)
    e=SwarmEnv(cache,p.adapter,p.margin,p.actuator,max_steps=40,density=.5,sensor_lag=.5,speed_multiplier=1.5)
    obs,_=e.reset(seed=123);first=obs['proprio'].copy()
    assert sum(s.human for s in e.shapes)==27
    for i in range(28):
        obs,_,term,_,_=e.step(np.zeros((5,3)));assert not term
        if i<25:np.testing.assert_array_equal(obs['proprio'],first)
    assert not np.array_equal(obs['proprio'],first)
    assert np.max(np.abs(obs['proprio'][:,:3]-e._positions()))>0


def test_awgn_uses_new_real_encoder_outputs(cache):
    from encoders.stress_features import prepare
    import hashlib
    path=prepare(-10)
    manifest=json.loads(path.with_suffix('.json').read_text())
    assert manifest['executed'] and manifest['model_id']=='facebook/wav2vec2-base-960h'
    assert hashlib.sha256(path.read_bytes()).hexdigest()==manifest['sha256']
    with np.load(path,allow_pickle=False) as f:
        assert f['embeddings'].shape==cache.data['acoustic'].shape
        assert np.linalg.norm(f['embeddings']-cache.data['acoustic'])>1e-4


@pytest.mark.skipif(__import__('os').environ.get('GLMA_NO_TRAINING')=='1',reason='Explicit zero-training verification')
def test_training_resume_restores_rng_optimizer_and_weights(tmp_path,monkeypatch):
    # Exercise the post-warmup semantic mini-batch in this existing tiny PPO test.
    monkeypatch.setattr('train.train_ppo.semantic_phase',lambda episode,history,warmup=30:(True,episode))
    from train.train_ppo import parser as tp,run
    args=tp().parse_args(['--episodes','2','--max-steps','8','--epochs','1','--eval-episodes','1','--output',str(tmp_path/'resumed')])
    # Split this EXISTING two-episode test mid-antithetic pair, without adding episodes.
    import train.train_ppo as training
    actual_clock=training.perf_counter;offset=[0.]
    monkeypatch.setattr(training,'perf_counter',lambda:actual_clock()+offset[0])
    args.log_every=1;args.progress_callback=lambda event:offset.__setitem__(0,1000.)
    args.wall_seconds=60.;partial=run(args);assert partial['episodes_trained']==1
    saved=torch.load(tmp_path/'resumed'/'last.pt',map_location='cpu',weights_only=False)
    assert saved['training_stage']==2 and saved['stage2_started_episode']==0
    assert saved['pending_pair'] is not None and len(saved['semantic_buffer'])==1
    offset[0]=0.;args.progress_callback=None
    args.resume=True;args.wall_seconds=0.;resumed=run(args);assert resumed['episodes_trained']==2
    args.resume=False;args.output=str(tmp_path/'continuous');continuous=run(args)
    a=torch.load(tmp_path/'resumed'/'checkpoint.pt',map_location='cpu',weights_only=False)
    b=torch.load(tmp_path/'continuous'/'checkpoint.pt',map_location='cpu',weights_only=False)
    ra=torch.load(tmp_path/'resumed'/'last.pt',map_location='cpu',weights_only=False)['semantic_buffer']
    rb=torch.load(tmp_path/'continuous'/'last.pt',map_location='cpu',weights_only=False)['semantic_buffer']
    assert len(ra)==len(rb)==2
    for x,y in zip(ra,rb):
        assert set(x)==set(y)=={'z','ell','return','old_logp','old_mean','sigma'}
        torch.testing.assert_close(x['z'],y['z']);torch.testing.assert_close(x['ell'],y['ell']);assert x['return']==y['return']
    for key in a['policy']:torch.testing.assert_close(a['policy'][key],b['policy'][key],atol=1e-7,rtol=1e-6)
    assert resumed['final_topology_loss']==pytest.approx(continuous['final_topology_loss'],abs=1e-7)
    # Existing two-episode fixture exercises a complete matched antithetic pair.
    rows=continuous['training_episodes']
    assert rows[0]['scene_id']==rows[1]['scene_id'] and rows[0]['prompt_id']==rows[1]['prompt_id']
    w=np.array([row['semantic_weights'] for row in rows]);logits=np.log(w/(1-w))
    np.testing.assert_allclose(logits.sum(0),np.full(3,-2.),atol=1e-5)


def test_baseline_shield_cli_selects_the_requested_interface():
    args=finalize(parser().parse_args(['--preset','pilot','--shield','hocbf']))
    assert args.shield=='hocbf' and args.workers==1


def test_workspace_affine_hocbf_derivative_and_guard(cache):
    torch.manual_seed(7);p=build_policy(cache);e=SwarmEnv(cache,p.adapter,p.margin,p.actuator,max_steps=8);e.reset(seed=33)
    b=e.solver.barriers(e.states,e.obstacles,e.semantic.delta)
    indices=[i for i,k in enumerate(b.kinds) if k=='workspace'];assert len(indices)==30
    u=np.zeros((5,3))
    for k in indices:
        agent,axis,side=b.labels[k];sign=1 if side==0 else -1;state=e.states[agent]
        expected=sign*u[agent,axis]+(e.k1+e.k2)*sign*state.v[axis]+e.k1*e.k2*b.h[k]-e.a_track_margin
        assert (b.A[k]@u.ravel()-b.rhs[k])==pytest.approx(expected)
    assert e.solver.solve(e.states,e.obstacles,e.semantic.delta,u).min_residual>=-1e-7
    e.states[0].p[0]=4.1
    from core.hocbf_qp import QPInfeasible
    with pytest.raises(QPInfeasible):e.solver.solve(e.states,e.obstacles,e.semantic.delta,u)


def test_training_only_centered_aas_separates_anchors(tmp_path,cache):
    from train.train_ppo import calibrate_aas,parser
    from core.metrics import cosine_aas,load_aas
    torch.manual_seed(7);p=build_policy(cache);a=parser().parse_args([])
    W=calibrate_aas(cache,p,a,tmp_path)
    with np.load(tmp_path/'aas_calibration.npz') as f:B=f['behavior'];E=f['reference'];means=f['behavior_mean']
    matrix=np.array([[cosine_aas(b[None],W,e) for e in E] for b in B])
    assert np.diag(matrix).min()>.99 and matrix[~np.eye(3,dtype=bool)].max()<.5
    loaded=load_aas(tmp_path/'aas_calibration.npz')
    assert cosine_aas(B,loaded,E[0])==pytest.approx(cosine_aas(B,W,E[0]))


def test_controlled_slew_rollout_has_zero_sampled_tracking_violations(cache):
    torch.manual_seed(7);p=build_policy(cache)
    e=SwarmEnv(cache,p.adapter,p.margin,p.actuator,max_steps=65,a_track_margin=.45,a_slew_max=.8)
    e.reset(seed=33)
    for i in range(60):
        _,_,term,_,_=e.step(np.zeros((5,3)))
        assert not term
    assert e.episode_metrics()['tracking_bound_violations']==0


def test_latent_semantic_weights_do_not_branch_on_executed_prompt_id(cache):
    torch.manual_seed(7);p=build_policy(cache)
    e=SwarmEnv(cache,p.adapter,p.margin,p.actuator,max_steps=8,latent_semantics=True)
    e.reset(seed=7);weights=e.semantic_weights.copy();e.prompt_id=2
    e.acceleration_reference(np.zeros((5,3)))
    np.testing.assert_array_equal(e.semantic_weights,weights)
    e.reset(seed=7,options={'prompt_id':2})
    np.testing.assert_array_equal(e.semantic_weights,weights) # No prototype lookup at reset.


def test_m3b_full_protocol_defaults_and_training_options(tmp_path):
    from bench.run_m3 import CALIBRATION,train_options
    a=finalize(parser().parse_args(['--preset','full','--workers','4','--resume']))
    expected={'train_episodes':320,'max_steps':1400,'train_max_steps':1400,'epochs':4,'batch_size':256,'semantic_weight':16.,'action_gain':1.1,'a_track_margin':.5,'a_slew_max':.8,'action_repeat':4,'latent_semantics':True,'finite_episode':True,'gamma':.999,'gae_lambda':1.,'train_curriculum':False}
    for k,v in expected.items():assert getattr(a,k)==v,k
    assert Path(a.aas_calibration)==CALIBRATION
    for c in configurations('full'):
        if c['method'] not in ('GLMA-Full','MAPPO','PPO+CBF','HEIGHT'):continue
        t=train_options(c,tmp_path,a)
        assert t.max_steps==1400 and t.action_gain==1.1 and t.semantic_weight==16.
        assert t.finite_episode and t.gamma==.999 and t.gae_lambda==1.
        assert t.target_kl==.025 and not t.train_curriculum
        assert t.aas_calibration==str(tmp_path/'shared/aas_calibration.npz')


def test_m3b_locked_calibration_and_m333_gate(tmp_path,monkeypatch):
    import bench.run_m3 as runner
    a=finalize(parser().parse_args(['--preset','full']))
    runner.validate_prerequisites(a)
    assert runner.CONVERGENCE==runner.ROOT/'results/m333/pilot/REPORT_M39.json'
    report=tmp_path/'gate.json';report.write_text('{"GO": false}');monkeypatch.setattr(runner,'CONVERGENCE',report)
    with pytest.raises(RuntimeError):runner.validate_prerequisites(a)
    report.write_text('{"GO": true}');runner.validate_prerequisites(a)
    a.aas_calibration=str(tmp_path/'other.npz')
    with pytest.raises(ValueError):runner.validate_prerequisites(a)


def test_m3b_continuous_sweep_summary_fields(cache,monkeypatch):
    import bench.run_m3 as runner
    class Dummy:
        def __init__(self,*a,**k):self.finished=False
        def reset(self,seed,options):self.alpha=float(options['context_override'][0]);return {},{}
        def step(self,*a,**k):self.finished=True;return {},0.,True,False,{}
        def episode_metrics(self):return {'mean_speed':self.alpha,'shield_failure':False,'tracking_bound_violations':0}
    monkeypatch.setattr(runner,'SwarmEnv',Dummy);monkeypatch.setattr(runner,'choose_action',lambda *a:np.zeros((5,3)))
    control=type('Control',(),{'adapter':None,'margin':None,'actuator':None})()
    a=finalize(parser().parse_args(['--preset','full']));r=runner.interpolation_sweep(cache,None,None,control,configurations('full')[0],{},a)
    for key in ('interp_sweep_rho','interp_sweep_speed_span','interp_sweep_QP_failures','interp_sweep_tracking_violations'):assert key in r
    assert len(r['interp_sweep_episodes'])==5
    assert r['interp_sweep_QP_failures']==r['interp_sweep_tracking_violations']==0


def spawn_autograd_step(value):
    # Top-level callable is importable/picklable under spawn.
    import os,torch,multiprocessing
    x=torch.tensor(float(value),requires_grad=True);(x*x).backward()
    return float(x.grad),multiprocessing.get_start_method(),torch.get_num_threads(),os.environ['OMP_NUM_THREADS']


def test_spawn_autograd_after_parent_backward():
    from bench.run_m3 import pooled_jobs
    x=torch.tensor(3.,requires_grad=True);(x*x).backward()
    rows=pooled_jobs(spawn_autograd_step,[(2.,),(4.,)],2)
    assert sorted(r[0] for r in rows)==[4.,8.]
    assert all(r[1:] == ('spawn',1,'1') for r in rows)
