"""Standalone frozen-body M331 check. Never invoked by pytest or on import."""
import os
for key in ('HF_HUB_OFFLINE','TRANSFORMERS_OFFLINE','OPENBLAS_NUM_THREADS','OMP_NUM_THREADS'):os.environ[key]='1'
import argparse,hashlib,time
from pathlib import Path
import numpy as np
import torch
from encoders.cache import FrozenCache
from baselines.factory import build_policy
from env.geometry import DOMAINS
from core.metrics import load_aas
from train.train_ppo import (configure_training_stage,make_env,tensors,semantic_exploration_sigma,
    orthogonal_gaussian_directions,completion_style_return,semantic_ppo_record,
    paired_semantic_ppo_update,atomic_json)
from bench.run_m39_pilot import parser as pilot_parser,train_args,extended
ROOT=Path(__file__).resolve().parents[1]


def check_seed(seed,output,resume=False):
    torch.set_num_threads(1)
    if torch.__version__.split('+')[0]!='2.5.1':raise RuntimeError('Torch 2.5.1 required')
    torch.manual_seed(seed);np.random.seed(seed);cache=FrozenCache()
    source=ROOT/'results/m328/pilot/full/episode120.pt'
    policy=build_policy(cache);policy.load_state_dict(torch.load(source,map_location='cpu',weights_only=False)['policy'])
    with torch.no_grad():policy.semantic_head.weight.zero_();policy.semantic_head.bias.fill_(-1.)
    configure_training_stage(policy,True)
    frozen={k:v.clone() for k,v in policy.state_dict().items() if not k.startswith('semantic_head.')}
    optimizer=torch.optim.Adam(policy.semantic_head.parameters(),lr=.018)
    args=train_args(pilot_parser().parse_args(['--output',str(output),'--train-max-steps','1400','--semantic-weight','16','--full-distance']),'full')
    args.seed=seed;W=load_aas(ROOT/'results/m36/calibration/aas_calibration.npz')
    output.mkdir(parents=True,exist_ok=True);checkpoint=output/'state.pt';batch=[];queue=[];pending=None;curve=[];episodes=[];first=0
    source_sha=hashlib.sha256(source.read_bytes()).hexdigest()
    if checkpoint.exists():
        if not resume:raise FileExistsError('Use --resume or a fresh output directory')
        saved=torch.load(checkpoint,map_location='cpu',weights_only=False)
        if saved['source_sha']!=source_sha:raise ValueError('Frozen source changed')
        if saved.get('head_constraint')!='training_anchor_span_v1':raise ValueError('Incompatible pre-constraint run; use a fresh output directory')
        policy.load_state_dict(saved['policy']);optimizer.load_state_dict(saved['optimizer']);batch=saved['batch'];queue=saved['queue'];pending=saved['pending'];curve=saved['curve'];episodes=saved['episodes'];first=saved['next_episode']
        torch.set_rng_state(saved['torch_rng']);np.random.set_state(saved['numpy_rng'])
    start=time.perf_counter()
    for age in range(first,144):
        if pending is None:
            if not queue:queue=list(orthogonal_gaussian_directions().unbind(0))
            epsilon=queue.pop(0);pair=age//2
            # Training-anchor scheduling only. Labels never enter policy/sampler/updater.
            prompt=int(cache.train_ids[:3][pair%3]);scene=f'{DOMAINS[(pair//3)%3]}_{(pair//9)%4}'
            episode_seed=1000+seed+pair;sigma=semantic_exploration_sigma(age);reverse=bool(pair%2)
        else:
            epsilon=-pending['epsilon'];prompt=pending['prompt'];scene=pending['scene'];episode_seed=pending['seed'];sigma=pending['sigma'];reverse=pending['reverse']
        env=make_env(cache,policy,args,scene,prompt,W);obs,_=env.reset(seed=episode_seed,options={'reverse_route':reverse});context=tensors(obs)['context']
        sample,old_lp,_=policy.begin_semantic_episode(context,sigma,epsilon)
        if pending is None:pending={'epsilon':epsilon,'prompt':prompt,'scene':scene,'seed':episode_seed,'sigma':sigma,'reverse':reverse,'action_rng':torch.get_rng_state()};negative=False
        else:torch.set_rng_state(pending['action_rng']);negative=True
        while not env.finished:
            with torch.no_grad():action=policy.act_agents(tensors(obs))[0].numpy()
            for repeat in range(args.action_repeat):
                obs,_,term,trunc,_=env.step(action,observe=repeat==args.action_repeat-1)
                if term or trunc:break
        metrics=env.episode_metrics()
        reward=completion_style_return(env.reward_components,metrics['per_agent_arrival_rate'],env.collision,metrics['mean_speed'],env.reward_weights)
        batch.append(semantic_ppo_record(policy,context,sample,old_lp,sigma,reward));policy.end_semantic_episode()
        if negative:pending=None
        if len(batch)==12:
            paired_semantic_ppo_update(policy.semantic_head,optimizer,batch,age);batch.clear()
        assert all(torch.equal(v,policy.state_dict()[k]) for k,v in frozen.items()),'Frozen body drift'
        episodes.append({'episode':age+1,'return':reward,'metrics':metrics})
        if (age+1)%12==0:print(f'[seed {seed} Stage2 {age+1}/144 | {time.perf_counter()-start:.1f}s]',flush=True)
        if age+1 in (96,120,144):
            path=output/f'episode{age+1:03}.pt';torch.save({'policy':policy.state_dict()},path)
            # Keep evaluation RNG isolated from the training stream.
            rng=torch.get_rng_state();nrng=np.random.get_state()
            ev=extended(cache,path,args);torch.set_rng_state(rng);np.random.set_state(nrng)
            curve.append({'episode':age+1,**ev});print(f'[dev {age+1} SR={ev["SR"]:.3f} AAS={ev["anchor_AAS"]:.4f} Hybrid={ev["hybrid_raw_AAS"]:.4f}]',flush=True)
        torch.save({'head_constraint':'training_anchor_span_v1','source_sha':source_sha,'policy':policy.state_dict(),'optimizer':optimizer.state_dict(),'batch':batch,'queue':queue,'pending':pending,'curve':curve,'episodes':episodes,'next_episode':age+1,'torch_rng':torch.get_rng_state(),'numpy_rng':np.random.get_state()},checkpoint)
    def gates(ev):
        u,s,c=ev['per_anchor']
        return ev['SR']==1 and ev['QP_failures']==0 and ev['tracking_violations']==0 and ev['interp_sweep_QP_failures']==0 and ev['interp_sweep_tracking_violations']==0 and ev['anchor_AAS']>.85 and u['mean_speed']>max(s['mean_speed'],c['mean_speed']) and s['vertical_clearance']>max(u['vertical_clearance'],c['vertical_clearance']) and c['normalized_jerk']<min(u['normalized_jerk'],s['normalized_jerk']) and ev['hybrid_raw_AAS']>0. and ev['interp_sweep_rho'] is not None and ev['interp_sweep_rho']>=.8 and ev['interp_sweep_speed_span']>=.10
    ptp=float(np.ptp([r['anchor_AAS'] for r in curve]));training_safe=all(not e['metrics']['shield_failure'] and e['metrics']['tracking_bound_violations']==0 for e in episodes)
    return {'seed':seed,'snapshots':curve,'plateau_AAS_range':ptp,'training_safe':training_safe,'GO':bool(len(curve)==3 and all(gates(e) for e in curve) and ptp<=.03 and training_safe),'seconds_this_invocation':time.perf_counter()-start}


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--seed',type=int,default=7);parser.add_argument('--seeds');parser.add_argument('--resume',action='store_true');parser.add_argument('--output',type=Path,default=ROOT/'results/m331');args=parser.parse_args()
    seeds=[int(x) for x in args.seeds.split(',')] if args.seeds else [args.seed];report={'scope':'144 real Stage2 episodes per seed; no Stage1 training, no ablations','seeds':[]}
    for seed in seeds:
        row=check_seed(seed,args.output/f'stage2_seed{seed}',args.resume);report['seeds'].append(row);report['GO']=all(r['GO'] for r in report['seeds']);atomic_json(args.output/'STAGE2_CHECK.json',report)
        print(f'Seed {seed}: {"PASS" if row["GO"] else "NO-GO"}; AAS range={row["plateau_AAS_range"]:.5f}',flush=True)
    return 0 if report['GO'] else 2

if __name__=='__main__':raise SystemExit(main())
