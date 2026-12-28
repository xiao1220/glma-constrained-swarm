"""Offline, incremental HCL-family continuous-control adaptation; not official HCL.

Local source: ECML_PKDD_2026_selected_extracts.json, HCL pp. 323--324.
The verified extract describes short-term perception, long-term recurrent intent,
intent-generated output weights and temporal KL anchoring. K=4, network widths,
unit-variance Gaussian intent KL, pooled *observed neighbors*, continuous Gaussian
outputs and the PPO optimizer below are explicit local adaptations. They are NOT
claimed to reproduce the authors' full method, hyperparameters or AVC/SMAC scores.
No held-out prompt identifiers enter a policy, sampler, loss or critic.
"""
import os
for _name in ('HF_HUB_OFFLINE','TRANSFORMERS_OFFLINE','OPENBLAS_NUM_THREADS',
              'OMP_NUM_THREADS','MKL_NUM_THREADS','VECLIB_MAXIMUM_THREADS'):
    os.environ[_name]='1'
os.environ['PYTHONDONTWRITEBYTECODE']='1'
import argparse
import contextlib
import copy
import hashlib
import json
import multiprocessing
import platform
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
sys.dont_write_bytecode=True
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
import numpy as np
import torch
from torch import nn
from torch.distributions import Normal
from baselines.factory import build_policy
from bench.stats import summarize, read_rows
from core.metrics import load_aas
from encoders.cache import FrozenCache
from env.geometry import DOMAINS
from env.swarm_env import SwarmEnv
from train.train_ppo import atomic_json, tensors, gae

CALIBRATION=ROOT/'results/m36/calibration/aas_calibration.npz'
REFERENCE=ROOT/'results/m3_full'
COMMON_CONTROL=REFERENCE/'shared/common_control.pt'
PROTECTED=('train/train_ppo.py','models/glma_policy.py','env/swarm_env.py',
           'bench/run_m39_pilot.py','bench/run_m3.py','core/dynamics.py',
           'core/hocbf_qp.py','results/m36/calibration/aas_calibration.npz')
JOBS=('HCL_unshielded','HCL_cbf')
EVALUATIONS=(('HCL__off','HCL_unshielded',False),
             ('HCL__hocbf','HCL_unshielded',True),
             ('HCL+CBF__hocbf','HCL_cbf',True))
CITATION={'key':'chen2026hcl','title':'Hierarchical Cognitive Learning for Cooperative Multi-agent Reinforcement Learning',
          'authors':'Hao Chen; Meiqi Wu; Yang Yu; Kaiqi Huang; Jianbin Jiao',
          'conference':'ECML PKDD 2026','proceedings_year':2027,'pages':'323--339',
          'doi':'10.1007/978-3-032-37670-1_19','implementation':'local shared-interface HCL-family adaptation, not official reproduction'}


def threads():
    torch.set_num_threads(1)
    try:torch.set_num_interop_threads(1)
    except RuntimeError:pass


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def finite_tree(value):
    if isinstance(value,dict):return all(finite_tree(x) for x in value.values())
    if isinstance(value,(tuple,list)):return all(finite_tree(x) for x in value)
    return not isinstance(value,(float,np.floating)) or bool(np.isfinite(value))


def write_json(path,value):
    if not finite_tree(value):raise FloatingPointError('Non-finite JSON payload')
    atomic_json(path,value)


def atomic_torch(path,state):
    path=Path(path);temporary=path.with_suffix('.tmp')
    torch.save(state,temporary);temporary.replace(path)


def protected_hashes():
    expected=json.loads((REFERENCE/'M4A_AUDIT_REPORT.json').read_text())['protected_hashes']
    actual={name:sha(ROOT/name) for name in PROTECTED}
    if any(actual[n]!=expected[n] for n in PROTECTED):raise ValueError('Protected-source/calibration hash mismatch')
    return actual


class HCLPolicy(nn.Module):
    """Shared decentralized agents + centralized team value.

    Each agent pools its *own observed* neighbor tokens, never another agent's
    private state. The recurrent intent is per agent, held for K decisions. PPO
    re-evaluates the stored K-block start observation and pre-update memory;
    this is one cognitive-event truncated BPTT, NOT a detached intent feature.
    """
    def __init__(self,input_dim,intent_dim=32,k=4):
        super().__init__();self.k=k;self.intent_dim=intent_dim
        self.local=nn.Sequential(nn.Linear(21+48*4+4*6+4*6,64),nn.Tanh(),nn.Linear(64,64),nn.Tanh())
        self.neighbor=nn.Sequential(nn.Linear(6,32),nn.Tanh())
        self.context=nn.Sequential(nn.Linear(input_dim,32),nn.Tanh())
        self.cognitive=nn.GRUCell(64+32+32,intent_dim)
        self.fusion=nn.Sequential(nn.Linear(64+32,64),nn.Tanh())
        self.actor=nn.Linear(64,3)
        self.hyper=nn.Linear(intent_dim,3*64+3)
        self.critic=nn.Sequential(nn.Linear(5*(64+intent_dim),128),nn.Tanh(),nn.Linear(128,1))
        self.log_std=nn.Parameter(torch.full((3,),-1.))
        for layer in (self.actor,self.hyper):
            nn.init.orthogonal_(layer.weight,gain=.01);nn.init.zeros_(layer.bias)
        self.reset_memory()

    def reset_memory(self):
        self.decisions=0;self.held=None;self.block_observation=None;self.previous=None

    def features(self,obs):
        local=self.local(torch.cat([obs['proprio'],obs['rays'].flatten(-2),
                                   obs['neighbors'].flatten(-2),obs['humans'].flatten(-2)],-1))
        short=self.neighbor(obs['neighbors']).mean(-2)
        return local,short

    def intent(self,obs,previous):
        local,short=self.features(obs)
        context=self.context(obs['context']).unsqueeze(-2).expand(*local.shape[:-1],32)
        x=torch.cat([local,short,context],-1)
        return self.cognitive(x.reshape(-1,x.shape[-1]),previous.reshape(-1,self.intent_dim)).reshape(*local.shape[:-1],self.intent_dim)

    def distribution_value(self,obs,block,previous):
        local,short=self.features(obs);intent=self.intent(block,previous)
        features=self.fusion(torch.cat([local,short],-1))
        generated=self.hyper(intent);weights=generated[...,:192].reshape(*features.shape[:-1],3,64)
        mu=self.actor(features)+torch.einsum('...ij,...j->...i',weights,features)/8.+generated[...,192:]
        value=self.critic(torch.cat([local,intent],-1).flatten(-2)).squeeze(-1)
        return Normal(mu,self.log_std.exp().expand_as(mu)),value,intent

    def act(self,obs,deterministic=False):
        update=self.decisions%self.k==0
        if update:
            self.previous=torch.zeros(obs['proprio'].shape[0],self.intent_dim) if self.held is None else self.held.detach().clone()
            self.block_observation={k:v.detach().clone() for k,v in obs.items()}
        d,v,intent=self.distribution_value(obs,self.block_observation,self.previous)
        self.held=intent.detach();self.decisions+=1
        action=d.mean if deterministic else d.sample()
        record={'block':self.block_observation,'previous':self.previous,'cognitive_update':update}
        return action,d.log_prob(action).sum((-1,-2)),v,record

    def evaluate(self,obs,block,previous,action):
        d,v,intent=self.distribution_value(obs,block,previous)
        # KL[N(intent,I)||N(previous,I)] is a transparent local temporal anchor.
        temporal_kl=.5*(intent-previous).square().sum(-1).mean()
        return d.log_prob(action).sum((-1,-2)),d.entropy().sum((-1,-2)),v,temporal_kl


def common_interface(cache):
    torch_state=torch.get_rng_state();control=build_policy(cache)
    shared=torch.load(COMMON_CONTROL,map_location='cpu',weights_only=False)
    for name in ('adapter','margin','actuator'):getattr(control,name).load_state_dict(shared[name])
    control.eval().requires_grad_(False);torch.set_rng_state(torch_state)
    return control


def environment(cache,control,scene,prompt,shield,protocol,steps=None,evaluation=False,context=None):
    return SwarmEnv(cache,control.adapter,control.margin,control.actuator,scene,prompt,
        modality='full',no_llm=False,shield=shield,max_steps=steps or protocol['max_steps'],
        evaluation_map=load_aas(CALIBRATION) if evaluation else None,
        action_gain=1.1,semantic_weight=16. if not evaluation else 0.,training_curriculum=0.,
        a_track_margin=.50,a_slew_max=.8,latent_semantics=False)


def metric_aliases(env):
    m=env.episode_metrics()
    m['qp_failures']=int(bool(m['shield_failure']))
    m['tracking_violations']=m['tracking_bound_violations']
    if not finite_tree(m):raise FloatingPointError('Non-finite environment metrics')
    return m


def train_one(key,root,protocol,resume):
    threads();root=Path(root);folder=root/'training'/key;folder.mkdir(parents=True,exist_ok=True)
    checkpoint=folder/'checkpoint.pt';done=folder/'metrics.json'
    if resume and checkpoint.exists() and done.exists():
        m=json.loads(done.read_text())
        if m.get('training_complete') and m['protocol_hash']==protocol['protocol_hash']:
            if m['checkpoint_sha256']!=sha(checkpoint):raise ValueError('Completed checkpoint changed')
            return m
    torch.manual_seed(7);np.random.seed(7);cache=FrozenCache();model=HCLPolicy(cache.input_dim)
    control=common_interface(cache);critic=list(model.critic.parameters());ids={id(p) for p in critic}
    optimizer=torch.optim.Adam([{'params':[p for p in model.parameters() if id(p) not in ids],'lr':3e-4},
                                {'params':critic,'lr':9e-4}])
    history=[];first=0;prior_wall=0.;last=folder/'last.pt';steps_total=0
    if resume and last.exists():
        saved=torch.load(last,map_location='cpu',weights_only=False)
        if saved['protocol_hash']!=protocol['protocol_hash'] or saved['training_key']!=key:raise ValueError('Resume protocol mismatch')
        model.load_state_dict(saved['policy']);optimizer.load_state_dict(saved['optimizer'])
        torch.set_rng_state(saved['torch_rng']);np.random.set_state(saved['numpy_rng'])
        first=saved['next_episode'];history=saved['history'];prior_wall=saved['training_wall_seconds'];steps_total=saved['training_steps']
    start=time.perf_counter();layouts=[f'{d}_{i}' for i in range(4) for d in DOMAINS]
    ids_train=cache.train_ids
    def state(next_episode,complete=False):
        return {'policy':model.state_dict(),'optimizer':optimizer.state_dict(),'training_key':key,
            'protocol_hash':protocol['protocol_hash'],'config':protocol,'next_episode':next_episode,'history':history,
            'training_steps':steps_total,'training_wall_seconds':prior_wall+time.perf_counter()-start,
            'torch_rng':torch.get_rng_state(),'numpy_rng':np.random.get_state(),'recurrent_boundary':'episode reset; no mid-episode checkpoint',
            'training_complete':complete}
    write_json(folder/'train_config.json',{**protocol,'training_key':key,'training_shield':key=='HCL_cbf',
        'architecture':str(model),'parameter_count':sum(p.numel() for p in model.parameters()),
        'active_parameter_count':sum(p.numel() for p in model.parameters() if p.requires_grad),
        'external_frozen_interface_parameters':sum(getattr(control,n).numel() if torch.is_tensor(getattr(control,n)) else sum(p.numel() for p in getattr(control,n).parameters()) for n in ('adapter','margin','actuator'))})
    model.train()
    for episode in range(first,protocol['episodes']):
        scene=layouts[episode%len(layouts)];prompt=int(ids_train[(episode//len(layouts)+episode)%len(ids_train)])
        assert cache.data['splits'][prompt]=='train'
        env=environment(cache,control,scene,prompt,key=='HCL_cbf',protocol)
        obs,_=env.reset(seed=1000+7+episode,options={'reverse_route':bool(episode%2)})
        model.reset_memory();obs_rows=[];blocks=[];previous=[];actions=[];oldlp=[];values=[];rewards=[];terms=[]
        while not env.finished:
            current=tensors(obs)
            with torch.no_grad():action,lp,value,record=model.act(current)
            reward_sum=0.;terminated=False
            for repeat in range(4):
                obs,reward,terminated,truncated,info=env.step(action.numpy(),observe=repeat==3);steps_total+=1
                # EXACT shared learned-baseline task reward, not AAS or style.
                reward_sum+=(reward-np.asarray(info.get('agent_style_rewards',np.zeros(5))).mean())*(.999**(repeat/4))
                if terminated or truncated:break
            obs_rows.append(current);blocks.append(record['block']);previous.append(record['previous'])
            actions.append(action);oldlp.append(lp);values.append(float(value));rewards.append(.1*reward_sum);terms.append(terminated)
        # Finite deadline: zero bootstrap at success, collision, QP termination or timeout.
        advantages,returns=gae(rewards,values,0.,terms,gamma=.999,lam=1.)
        advantages=torch.as_tensor(advantages,dtype=torch.float32)
        advantages=(advantages-advantages.mean())/(advantages.std(unbiased=False)+1e-8)
        returns=torch.as_tensor(returns,dtype=torch.float32);oldlp=torch.stack(oldlp);actions=torch.stack(actions)
        batch={k:torch.stack([r[k] for r in obs_rows]) for k in obs_rows[0]}
        cognitive_batch={k:torch.stack([r[k] for r in blocks]) for k in blocks[0]};previous=torch.stack(previous)
        losses=[];kls=[];stop=False
        for epoch in range(4):
            for indices in torch.randperm(len(actions)).split(256):
                obs_sub={k:v[indices] for k,v in batch.items()};block_sub={k:v[indices] for k,v in cognitive_batch.items()}
                lp,entropy,value,temporal=model.evaluate(obs_sub,block_sub,previous[indices],actions[indices])
                ratio=(lp-oldlp[indices]).clamp(-20,20).exp();delta=(lp-oldlp[indices]).detach()
                kl=float(((ratio.detach()-1)-delta).mean());kls.append(kl)
                if kl>.025:stop=True;break
                surrogate=torch.minimum(ratio*advantages[indices],ratio.clamp(.8,1.2)*advantages[indices])
                loss=-surrogate.mean()+.5*nn.functional.smooth_l1_loss(value,returns[indices])-.01*entropy.mean()+.01*temporal
                if not torch.isfinite(loss):raise FloatingPointError('Non-finite HCL PPO loss')
                optimizer.zero_grad();loss.backward();nn.utils.clip_grad_norm_(model.parameters(),.5);optimizer.step();losses.append(float(loss.detach()))
            if stop:break
        history.append({**metric_aliases(env),'episode':episode+1,'approx_kl':float(np.mean(kls)),
                        'optimization_loss':float(np.mean(losses)) if losses else 0.,'cognitive_decisions':model.decisions})
        if (episode+1)%protocol['checkpoint_every']==0:atomic_torch(last,state(episode+1))
    model.reset_memory();final_wall=prior_wall+time.perf_counter()-start
    final_state=state(len(history),True);final_state['training_wall_seconds']=final_wall
    atomic_torch(last,final_state);atomic_torch(checkpoint,final_state)
    result={'training_complete':len(history)==protocol['episodes'],'episodes_trained':len(history),
        'target_episodes':protocol['episodes'],'training_steps':steps_total,'training_wall_seconds':final_wall,
        'parameter_count':sum(p.numel() for p in model.parameters()),'active_parameter_count':sum(p.numel() for p in model.parameters() if p.requires_grad),
        'checkpoint_sha256':sha(checkpoint),'protocol_hash':protocol['protocol_hash'],'training_key':key,'training_episodes':history}
    write_json(done,result);return result


def eval_one(config,root,protocol,resume):
    threads();name,key,shield=config;root=Path(root);folder=root/'configs'/name;episodes=folder/'episodes';episodes.mkdir(parents=True,exist_ok=True)
    checkpoint=root/'training'/key/'checkpoint.pt';cp_sha=sha(checkpoint);complete=folder/'summary.json'
    if resume and complete.exists():
        old=json.loads(complete.read_text())
        if old.get('complete') and old['protocol_hash']==protocol['protocol_hash'] and old['checkpoint_sha256']==cp_sha:
            rows=read_rows(episodes)
            if len(rows)==old['expected_episodes']:return name,old
    saved=torch.load(checkpoint,map_location='cpu',weights_only=False)
    if not saved.get('training_complete') or saved['protocol_hash']!=protocol['protocol_hash']:raise ValueError('Evaluation requires completed training')
    cache=FrozenCache();torch.manual_seed(7);model=HCLPolicy(cache.input_dim);model.load_state_dict(saved['policy']);model.eval();control=common_interface(cache)
    specs=json.loads((ROOT/'assets/eval_manifest.json').read_text())['episodes']
    if protocol['smoke']:specs=[specs[0],specs[18]]
    expected=[{**s,'episode_id':f"seed{s['seed']}_prompt{s['prompt_id']}_scene{s['scene_id']}"} for s in specs]
    write_json(folder/'config.json',{'name':name,'method':'HCL+CBF' if key=='HCL_cbf' else 'HCL','shield':'hocbf' if shield else 'off',
        'train_key':key,'suite':'main_b1','protocol_hash':protocol['protocol_hash'],'checkpoint_config':saved['config'],'citation':CITATION})
    for spec in expected:
        target=episodes/(spec['episode_id']+'.json')
        if resume and target.exists():
            old=json.loads(target.read_text())
            if old['protocol_hash']!=protocol['protocol_hash'] or old['checkpoint_sha256']!=cp_sha or old['episode_id']!=spec['episode_id']:raise ValueError('Stale evaluation episode')
            if not finite_tree(old):raise FloatingPointError('Invalid saved episode')
            continue
        env=environment(cache,control,spec['scene_id'],spec['prompt_id'],shield,protocol,evaluation=True)
        obs,_=env.reset(seed=spec['seed']);model.reset_memory();latencies=[];start=time.perf_counter()
        while not env.finished:
            tick=time.perf_counter()
            with torch.no_grad():action=model.act(tensors(obs),deterministic=True)[0].numpy()
            latencies.append((time.perf_counter()-tick)*1000)
            for repeat in range(4):
                obs,_,term,trunc,_=env.step(action,observe=repeat==3)
                if term or trunc:break
        metrics=metric_aliases(env);metrics['inference_latency_ms']=float(np.mean(latencies));metrics['CR_percent']=100*metrics['CR']
        record={**spec,'config':name,'protocol_hash':protocol['protocol_hash'],'metrics':metrics,'wall_seconds':time.perf_counter()-start,
            'QP_setup_count':env.solver.setup_count,'QP_update_count':env.solver.update_count,'semantic_updates':[],'planner_failed_projections':0,
            'checkpoint_sha256':cp_sha,'parameter_count':sum(p.numel() for p in model.parameters()),
            'training_wall_seconds':saved['training_wall_seconds'],'aas_calibration_sha256':protocol['aas_calibration_sha256']}
        write_json(target,record)
    rows=read_rows(episodes)
    if {r['episode_id'] for r in rows}!={r['episode_id'] for r in expected}:raise ValueError('Unexpected/duplicate evaluation episodes')
    summary=summarize(rows);summary.update(config=name,protocol_hash=protocol['protocol_hash'],expected_episodes=len(expected),complete=len(rows)==len(expected),
        training_wall_seconds=saved['training_wall_seconds'],parameter_count=sum(p.numel() for p in model.parameters()),
        active_parameter_count=sum(p.numel() for p in model.parameters() if p.requires_grad),checkpoint_sha256=cp_sha,
        aas_calibration_sha256=protocol['aas_calibration_sha256'],qp_failures=sum(r['metrics']['qp_failures'] for r in rows),
        tracking_violations=sum(r['metrics']['tracking_violations'] for r in rows),citation=CITATION,
        interpolation_status='Not collected: this incremental protocol is the paired held-out main-table suite, not a sweep.',
        interp_sweep_rho=None,interp_sweep_speed_span=None,interp_sweep_QP_failures=None,interp_sweep_tracking_violations=None,interp_sweep_episodes=[])
    write_json(complete,summary);return name,summary


def pool(function,jobs,workers):
    if workers==1:return [function(*j) for j in jobs]
    with ProcessPoolExecutor(max_workers=workers,mp_context=multiprocessing.get_context('spawn'),initializer=threads) as executor:
        futures=[executor.submit(function,*j) for j in jobs]
        return [f.result() for f in as_completed(futures)]


def self_check(cache):
    """No environment/rollouts: recurrent hold, gradients and save/load identity."""
    torch.manual_seed(71);m=HCLPolicy(cache.input_dim)
    obs={'proprio':torch.randn(5,21),'rays':torch.randn(5,48,4),'neighbors':torch.randn(5,4,6),
         'humans':torch.randn(5,4,6),'context':torch.randn(cache.input_dim)}
    with torch.no_grad():
        held=[]
        for i in range(5):m.act(obs,True);held.append(m.held.clone())
        assert all(torch.equal(held[0],h) for h in held[1:4]) and not torch.equal(held[0],held[4])
        a,lp,_,record=m.act(obs,False)
    now=m.evaluate({k:v[None] for k,v in obs.items()}, {k:v[None] for k,v in record['block'].items()},record['previous'][None],a[None])
    assert torch.equal(now[0],lp[None]);(-now[0].mean()+now[2].square().mean()+.01*now[3]).backward()
    assert any(p.grad is not None and p.grad.abs().sum()>0 for p in m.cognitive.parameters())
    assert any(p.grad is not None and p.grad.abs().sum()>0 for p in m.hyper.parameters())
    n=HCLPolicy(cache.input_dim);n.load_state_dict(copy.deepcopy(m.state_dict()))
    assert all(torch.equal(x,y) for x,y in zip(m.state_dict().values(),n.state_dict().values()))
    return {'K4_memory_hold':True,'cognitive_and_hypernetwork_gradient':True,'state_dict_identity':True,
            'parameter_count':sum(p.numel() for p in m.parameters())}


def main(args):
    threads()
    if torch.__version__.split('+')[0]!='2.5.1':raise RuntimeError('PyTorch 2.5.1 required')
    hashes=protected_hashes()
    if sha(REFERENCE/'shared/aas_calibration.npz')!=sha(CALIBRATION):raise ValueError('Reference/locked calibration mismatch')
    root=Path(args.output).expanduser().resolve()
    forbidden=[REFERENCE,ROOT/'assets',ROOT/'results/m36',ROOT/'results/m333']
    if root in (ROOT,ROOT.parent) or any(root==p or root.is_relative_to(p) or p.is_relative_to(root) for p in forbidden):raise ValueError('Unsafe output: would pollute protected inputs')
    cache=FrozenCache();manifest=json.loads((ROOT/'assets/eval_manifest.json').read_text())['episodes']
    assert len(manifest)==50 and [r['seed'] for r in manifest]==list(range(42000,42050))
    assert [sum(r['domain']==d for r in manifest) for d in DOMAINS]==[17,17,16]
    assert set(r['prompt_id'] for r in manifest)=={12,13,14}
    checks=self_check(cache) if args.smoke else {'parameter_count':sum(p.numel() for p in HCLPolicy(cache.input_dim).parameters())}
    protocol={'schema_version':'m12-hcl-family-v1','smoke':args.smoke,'semantic_weight':16.,'finite_episode':True,'topology_loss':False,'two_stage_freezing':False,'anchor_span_projection':False,'episodes':2 if args.smoke else 320,
        'max_steps':20 if args.smoke else 1400,'checkpoint_every':1 if args.smoke else 5,'seed':7,'eval_seeds':[r['seed'] for r in manifest],
        'ppo':{'actor_lr':3e-4,'critic_lr':9e-4,'epochs':4,'batch_size':256,'gamma':.999,'gae_lambda':1.,'clip':.2,
               'target_kl':.025,'value_coefficient':.5,'entropy_coefficient':.01,'max_grad_norm':.5,'reward_scale':.1,'temporal_intent_kl_coefficient':.01},
        'physics':{'dt':.02,'action_repeat':4,'action_gain':1.1,'a_track_margin':.5,'a_slew_max':.8,'goal_radius':.35,'latent_semantics':False,'train_curriculum':False},
        'architecture':{'intent_dim':32,'K':4,'cognitive_pool':'each agents observed neighbors; no privileged joint observations in actor',
                        'output':'intent-generated residual output layer plus local actor; Gaussian 3D velocity'},
        'protected_hashes':hashes,'script_sha256':sha(__file__),'common_control_sha256':sha(COMMON_CONTROL),'aas_calibration_sha256':sha(CALIBRATION),
        'cache_sha256':cache.manifest['cache_sha256'],'eval_manifest_sha256':sha(ROOT/'assets/eval_manifest.json'),
        'reference_schema':'bench.run_m3 episode/summary keys preserved; additional aliases/provenance; uncollected sweeps explicitly null',
        'source_extract_sha256':sha(ROOT.parent/'ECML_PKDD_2026_selected_extracts.json'),'citation':CITATION,
        'reward':'canonical shared-baseline team navigation reward, style subtracted; AAS evaluation only',
        'recurrent_PPO':'on-policy K-block-start observation + previous memory; one cognitive-event truncated BPTT',
        'runtime_estimate':'13--15 minutes is a user planning target, not a measured guarantee; stdout reports smoke throughput only'}
    payload=json.dumps(protocol,sort_keys=True).encode();protocol['protocol_hash']=hashlib.sha256(payload).hexdigest()
    if root.exists() and any(root.iterdir()):
        if not args.resume:raise FileExistsError('Nonempty output; use --resume or a fresh directory')
        previous=json.loads((root/'plan.json').read_text())
        if previous['protocol_hash']!=protocol['protocol_hash']:raise ValueError('Resume configuration/source/cache mismatch')
    root.mkdir(parents=True,exist_ok=True);write_json(root/'plan.json',protocol)
    train=pool(train_one,[(k,str(root),protocol,args.resume) for k in JOBS],min(args.workers,2))
    evaluations=dict(pool(eval_one,[(c,str(root),protocol,args.resume) for c in EVALUATIONS],min(args.workers,2)))
    # Compare required native keys/types against saved reference output, read-only.
    reference_episode=json.loads(next((REFERENCE/'configs/MAPPO__off/episodes').glob('*.json')).read_text())
    reference_summary=json.loads((REFERENCE/'configs/MAPPO__off/summary.json').read_text())
    for name,_,_ in EVALUATIONS:
        rows=read_rows(root/'configs'/name/'episodes');assert set(reference_episode).issubset(rows[0])
        assert set(reference_episode['metrics']).issubset(rows[0]['metrics'])
        assert set(reference_summary).issubset(evaluations[name])
        assert len(rows)==(2 if args.smoke else 50) and finite_tree(rows) and finite_tree(evaluations[name])
    assert protected_hashes()==hashes
    result={'status':'complete','smoke':args.smoke,'training_jobs':{x['training_key']:x for x in train},'evaluations':evaluations,
        'protocol':protocol,'verification':{'finite_payloads':True,'reference_episode_schema_superset':True,'reference_summary_schema_superset':True,
        'locked_calibration':True,'protected_hashes_matched':8,'self_checks':checks},'versions':{'python':platform.python_version(),'torch':torch.__version__,'numpy':np.__version__,'platform':platform.platform()}}
    write_json(root/'HCL2026_SUMMARY.json',result)
    print(json.dumps({'status':'complete','smoke':args.smoke,'training_jobs':2,'evaluation_configs':3,
        'paired_episodes_per_config':2 if args.smoke else 50,'parameter_count':checks['parameter_count'],'schema_parity':True,
        'calibration_sha256':sha(CALIBRATION),'protected_hashes_matched':8,'output':str(root)}))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',default=str(ROOT/'results/m12_hcl2026'))
    p.add_argument('--workers',type=int,default=2);p.add_argument('--resume',action='store_true');p.add_argument('--smoke',action='store_true');a=p.parse_args()
    if a.workers not in (1,2):p.error('--workers must be 1 or 2')
    main(a)
