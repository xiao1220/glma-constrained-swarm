"""Resumable OFFLINE 6-DOF benchmark. --preset pilot is a tiny plumbing check;
bench.convergence is the separately time-limited development learning pilot.
All original paper results and manuscript files remain untouched.
"""
import os
for name in ('HF_HUB_OFFLINE','TRANSFORMERS_OFFLINE','OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','VECLIB_MAXIMUM_THREADS'):os.environ[name]='1'
import argparse,contextlib,hashlib,json,re,shutil,sys,time
from concurrent.futures import ProcessPoolExecutor,as_completed
from multiprocessing import get_context
from pathlib import Path
import numpy as np
import torch
from baselines.factory import METHODS,LEARNED,build_policy,planner,choose_action
from baselines.semantic import prepare_clip_candidates
from encoders.cache import FrozenCache
from core.metrics import load_aas
from scipy.stats import spearmanr
from encoders.stress_features import prepare as prepare_awgn
from env.swarm_env import SwarmEnv
from env.geometry import DOMAINS
from bench.stats import summarize,compare,read_rows
from train.train_ppo import parser as train_parser,run as train_run,calibrate_aas,atomic_json,_to_jsonable
ROOT=Path(__file__).resolve().parents[1]
CALIBRATION=ROOT/'results/m36/calibration/aas_calibration.npz'
CONVERGENCE=ROOT/'results/m333/pilot/REPORT_M39.json'


def worker_threads():
    for name in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','VECLIB_MAXIMUM_THREADS'):os.environ[name]='1'
    torch.set_num_threads(1)
    try:torch.set_num_interop_threads(1)
    except RuntimeError:pass # Already initialized in this process.


def validate_prerequisites(args):
    if args.preset!='full':return
    if not args.aas_calibration or Path(args.aas_calibration).resolve()!=CALIBRATION.resolve():raise ValueError('Full benchmark requires locked M36 calibration')
    if not CALIBRATION.is_file():raise FileNotFoundError(CALIBRATION)
    if not args.allow_unconverged:
        if not CONVERGENCE.is_file() or json.loads(CONVERGENCE.read_text()).get('GO') is not True:
            raise RuntimeError(f'M333 convergence prerequisite GO is not true: {CONVERGENCE}')


def interpolation_sweep(cache,model,controller,control,config,train_config,args):
    """Diagnostic real-text Care->Urgency interpolation; never a training input.
    Preserve each method's modality, shield and physical action interface.
    """
    rows=[];text_dim=cache.data['text'].shape[1];scale=cache.manifest['context_scale']
    mode=train_config.get('modality','full');no_llm=train_config.get('no_llm',False)
    for alpha in np.linspace(0.,1.,5):
        context=cache.context(2,DOMAINS[0]+'_0',mode,no_llm).clone()
        if not no_llm:context[:text_dim]=torch.as_tensor(((1-alpha)*cache.data['text'][2]+alpha*cache.data['text'][0])*scale)
        env=SwarmEnv(cache,control.adapter,control.margin,control.actuator,DOMAINS[0]+'_0',2,mode,no_llm,config['shield']=='hocbf',400,
                     action_gain=args.action_gain,a_slew_max=args.a_slew_max,a_track_margin=args.a_track_margin,latent_semantics=args.latent_semantics and config['method']=='GLMA-Full')
        obs,_=env.reset(seed=31000,options={'context_override':context})
        while not env.finished:
            action=choose_action(config['method'],controller,model,obs,env,True)
            for repeat in range(args.action_repeat):
                obs,_,term,trunc,_=env.step(action,observe=repeat==args.action_repeat-1)
                if term or trunc:break
        rows.append({**env.episode_metrics(),'alpha':float(alpha)})
    speeds=[r['mean_speed'] for r in rows];span=float(np.ptp(speeds))
    return {'interp_sweep_rho':float(spearmanr(np.linspace(0,1,5),speeds).statistic) if span>1e-12 else None,
            'interp_sweep_speed_span':span,'interp_sweep_QP_failures':sum(bool(r['shield_failure']) for r in rows),
            'interp_sweep_tracking_violations':sum(r['tracking_bound_violations'] for r in rows),'interp_sweep_episodes':rows}


def runtime_estimate(unique,evaluation_episodes,swept_configs,workers,max_steps):
    measured={}
    for kind in ('full','mlp','no_ltopo'):
        m=json.loads((ROOT/f'results/m333/pilot/{kind}/metrics.json').read_text())
        measured[kind]={'seconds':m['training_wall_seconds'],'episodes':m['episodes_trained'],'eval_steps_s':m['cpu_eval_steps_per_second']}
    train_seconds=0.
    for c in unique.values():
        kind='mlp' if c['train'].get('encoder_type')=='mlp' else 'no_ltopo' if c['train'].get('no_ltopo') else 'full'
        train_seconds+=measured[kind]['seconds']*c['train'].get('data_fraction',1.)
    eval_rate=min(v['eval_steps_s'] for v in measured.values())
    eval_seconds=(evaluation_episodes*max_steps+swept_configs*5*400)/eval_rate
    base=measured['full']['seconds']
    ideal=base+max(0,train_seconds-base)/workers+eval_seconds/workers
    return {'measured_M333':measured,'training_serial_seconds':train_seconds,'evaluation_upper_horizon_seconds_at_measured_rate':eval_seconds,
            'hours_workers_at_70_to_100pct_efficiency':[ideal/3600,ideal/.7/3600],
            'assumptions':'One training seed per config; base Full trained serially for common-control snapshot. Evaluation uses full horizon upper budget; rates from M333 CPU, 4-worker efficiency unmeasured. Other methods/dimensions and stress can differ.'}


SPAWN_PREDECESSOR='ed9068a36ce81099028979ff1813b6111a3220e407f44be248b5bda671136a75'
SPAWN_UNCHANGED_SOURCES='0f3ea2a749e94a7d231e814ee4c1ac8876e5f414ee5485a32fed2612e2a35bbb'


def execution_patch_compatible(previous,current):
    """One execution-only migration; mathematical sources and protocol identical.
    Record the first patched source hash; subsequent unrelated edits still fail.
    """
    ignored={'protocol_hash','source_sha256','execution_patch'}
    if {k:v for k,v in previous.items() if k not in ignored}!={k:v for k,v in current.items() if k not in ignored}:return False
    patch=previous.get('execution_patch')
    if patch:return patch.get('source_sha256')==current['source_sha256']
    if previous['source_sha256']!=SPAWN_PREDECESSOR:return False
    h=hashlib.sha256()
    for directory in ('core','env','models','baselines','encoders','train','bench'):
        for path in sorted((ROOT/directory).glob('*.py')):
            if path.resolve()==Path(__file__).resolve():continue
            h.update(str(path.relative_to(ROOT)).encode());h.update(path.read_bytes())
    return h.hexdigest()==SPAWN_UNCHANGED_SOURCES


def source_hash():
    h=hashlib.sha256()
    for directory in ('core','env','models','baselines','encoders','train','bench'):
        for p in sorted((ROOT/directory).glob('*.py')):h.update(str(p.relative_to(ROOT)).encode());h.update(p.read_bytes())
    return h.hexdigest()

def configuration(name,method='GLMA-Full',shield='hocbf',train=None,stress=None,train_key=None,suite='main'):
    return {'name':name,'method':method,'shield':shield,'train':train or {},'stress':stress or {},'train_key':train_key or name,'suite':suite}

def configurations(preset):
    full=configuration('GLMA-Full__hocbf');rows=[full]
    for method in METHODS:
        if method=='GLMA-Full':continue
        for shield in ('off','hocbf'):
            key=method+'__trained'
            rows.append(configuration(method+'__'+shield,method,shield,train={'no_shield':method!='PPO+CBF'},train_key=key,suite='main_b1'))
    if preset=='pilot':return rows
    for name,settings in [('no_llm',{'no_llm':True}),('no_ltopo',{'no_ltopo':True}),('mlp',{'encoder_type':'mlp'}),('no_shield',{'no_shield':True})]:
        rows.append(configuration('ablation_'+name,shield='off' if name=='no_shield' else 'hocbf',train=settings,suite='ablation'))
    for mode in ('text','text_visual','text_acoustic'):rows.append(configuration('modality_'+mode,train={'modality':mode},suite='modality'))
    for fraction in (.05,.2,.5):rows.append(configuration('data_'+str(fraction),train={'data_fraction':fraction},suite='data_efficiency'))
    for beta in (.5,2.):rows.append(configuration('beta_'+str(beta),train={'beta':beta},suite='sensitivity'))
    for dim in (8,16,64):rows.append(configuration('latent_'+str(dim),train={'latent_dim':dim},suite='sensitivity'))
    # Baseline configurations above already include 100%/beta=1/d=32/full modality.
    for density in (.1,.3,.5):
        for speed in (1.,1.5,2.):rows.append(configuration(f'stress_density{density}_speed{speed}',stress={'density':density,'speed_multiplier':speed},train_key=full['train_key'],suite='stress'))
    for scene in ('cluttered_lab','nonconvex_gantry'):
        rows.append(configuration(scene,stress={'scene_id':scene},train_key=full['train_key'],suite='qualitative'))
        for method in ('APF','ORCA'):
            rows.append(configuration(scene+'_'+method,method=method,shield='off',stress={'scene_id':scene},suite='qualitative'))
    rows.append(configuration('lag_0.5s',stress={'sensor_lag':.5},train_key=full['train_key'],suite='stress'))
    rows.append(configuration('acoustic_awgn_minus10',stress={'SNR_dB':-10},train_key=full['train_key'],suite='stress'))
    rows.append(configuration('heldout_hybrids_12',stress={'hybrid_prompts':True},train_key=full['train_key'],suite='semantics'))
    rows.append(configuration('semantic_intensity_50',stress={'intensity_sweep':True},train_key=full['train_key'],suite='semantics'))
    rows.append(configuration('contradictory_prompts',stress={'contradictory':True},train_key=full['train_key'],suite='semantics'))
    rows.append(configuration('semantic_switch_guard',stress={'semantic_switch':True},train_key=full['train_key'],suite='semantics'))
    return rows

def episode_specs(config,manifest,preset):
    base=manifest['episodes'] if preset=='full' else [manifest['episodes'][i] for i in (0,17,34)]
    stress=config['stress'];out=[]
    prompts=json.loads((ROOT/'assets/encoder_manifest.json').read_text())['hybrid_ids'] if stress.get('hybrid_prompts') else list(range(17,67)) if stress.get('intensity_sweep') else [15,16] if stress.get('contradictory') else [None]
    for prompt in prompts:
        for row in base:
            r=dict(row)
            if stress.get('scene_id'):r['scene_id']=stress['scene_id'];r['domain']='heldout_geometry'
            if prompt is not None:r['prompt_id']=prompt
            r['episode_id']=f"seed{r['seed']}_prompt{r['prompt_id']}_scene{r['scene_id']}";out.append(r)
    return out

def prepare_shared(root,args,cache):
    if args.preset=='full' and Path(args.aas_calibration).resolve()!=CALIBRATION.resolve():raise ValueError('Full benchmark requires locked M36 calibration')
    shared=root/'shared';shared.mkdir(exist_ok=True)
    torch.manual_seed(777);control=build_policy(cache)
    if args.aas_calibration:
        source=Path(args.aas_calibration);destination=shared/'aas_calibration.npz'
        if destination.exists() and hashlib.sha256(source.read_bytes()).digest()!=hashlib.sha256(destination.read_bytes()).digest():raise ValueError('Shared AAS calibration changed')
        if not destination.exists():shutil.copy2(source,destination)
        meta=source.with_suffix('.json')
        if meta.exists():shutil.copy2(meta,shared/'aas_calibration.json')
    if not (shared/'aas_calibration.npz').exists():
        if args.preset=='full':raise FileNotFoundError('Locked calibration missing; refitting is forbidden')
        options=train_parser().parse_args([]);options.action_gain=args.action_gain
        calibrate_aas(cache,control,options,shared)
    prepare_clip_candidates(cache)
    if args.preset=='full':prepare_awgn(-10)
    return shared

def train_options(c,root,args):
    a=train_parser().parse_args([]);a.output=str(root/'training'/c['train_key']);a.policy_kind=c['method'];a.resume=args.resume
    a.episodes=args.train_episodes;a.max_steps=args.train_max_steps or args.max_steps;a.dev_max_steps=args.max_steps;a.action_repeat=args.action_repeat;a.action_gain=args.action_gain
    a.epochs=args.epochs;a.batch_size=args.batch_size;a.semantic_weight=args.semantic_weight;a.eval_episodes=9 if args.preset=='full' else 3
    a.finite_episode=args.finite_episode;a.gamma=args.gamma;a.gae_lambda=args.gae_lambda;a.target_kl=.025 if args.preset=='full' else 0.;a.decision_observations=True
    a.development_eval=True;a.aas_calibration=str(root/'shared'/'aas_calibration.npz');a.common_control=str(root/'shared'/'common_control.pt') if c['method']!='GLMA-Full' else None
    a.train_curriculum=args.train_curriculum;a.a_slew_max=args.a_slew_max;a.a_track_margin=args.a_track_margin;a.latent_semantics=args.latent_semantics and c['method']=='GLMA-Full'
    for key,value in c['train'].items():setattr(a,key,value)
    return a

def ensure_training(config,root,args):
    if config['method'] not in LEARNED:return None
    folder=root/'training'/config['train_key'];done=folder/'metrics.json'
    if done.exists() and (folder/'checkpoint.pt').exists():
        metrics=json.loads(done.read_text())
        if metrics['training_complete']:return str(folder/'checkpoint.pt')
    a=train_options(config,root,args);folder.mkdir(parents=True,exist_ok=True)
    with (folder/'stdout.log').open('a') as f,contextlib.redirect_stdout(f):train_run(a)
    return str(folder/'checkpoint.pt')

def evaluate_config(config,root,args):
    root=Path(root);torch.set_num_threads(1);torch.manual_seed(7);cache=FrozenCache()
    if 'SNR_dB' in config['stress']:
        with np.load(ROOT/'assets'/f"acoustic_awgn_{config['stress']['SNR_dB']:g}.npz",allow_pickle=False) as f:cache.acoustic_override=f['embeddings'].copy()
    model=None;train_config={}
    if config['method'] in LEARNED:
        cp=root/'training'/config['train_key']/'checkpoint.pt'
        saved=torch.load(cp,map_location='cpu',weights_only=False);train_config=saved['config']
        model=build_policy(cache,config['method'],train_config['latent_dim'],train_config['encoder_type']);model.load_state_dict(saved['policy']);model.eval()
    shared=torch.load(root/'shared'/'common_control.pt',map_location='cpu',weights_only=False)
    control=build_policy(cache)
    for name in ('adapter','margin','actuator'):getattr(control,name).load_state_dict(shared[name])
    # All common-shield baselines use EXACTLY the full trained GLMA controller
    # margin/map snapshot. GLMA ablations use their own coupled semantic adapter.
    control=model if config['method']=='GLMA-Full' else control
    controller=planner(cache,config['method'])
    W=load_aas(root/'shared'/'aas_calibration.npz')
    manifest=json.loads((ROOT/'assets'/'eval_manifest.json').read_text());specs=episode_specs(config,manifest,args.preset)
    folder=root/'configs'/config['name'];episodes=folder/'episodes';episodes.mkdir(parents=True,exist_ok=True)
    protocol=json.loads((root/'plan.json').read_text())['protocol_hash']
    complete=folder/'summary.json'
    if args.resume and complete.exists():
        previous=json.loads(complete.read_text())
        if previous.get('complete') and previous.get('protocol_hash')==protocol:return config['name'],previous
    atomic_json(folder/'config.json',{**config,'protocol_hash':protocol,'checkpoint_config':train_config})
    for spec in specs:
        target=episodes/(spec['episode_id']+'.json')
        if target.exists() and args.resume:
            previous=json.loads(target.read_text())
            if previous['protocol_hash']!=protocol or previous['episode_id']!=spec['episode_id']:raise ValueError('Episode provenance mismatch')
            continue
        elif target.exists():raise FileExistsError(str(target))
        stress=config['stress'];mode=train_config.get('modality','full');no_llm=train_config.get('no_llm',False)
        env=SwarmEnv(cache,control.adapter,control.margin,control.actuator,spec['scene_id'],spec['prompt_id'],mode,no_llm,
                     config['shield']=='hocbf',args.max_steps,evaluation_map=W,action_gain=args.action_gain,
                     speed_multiplier=stress.get('speed_multiplier',1.),density=stress.get('density'),sensor_lag=stress.get('sensor_lag',0.),a_slew_max=args.a_slew_max,a_track_margin=args.a_track_margin,latent_semantics=args.latent_semantics and config['method']=='GLMA-Full')
        obs,_=env.reset(seed=spec['seed']);latencies=[];switches=[];last_switch=False
        start=time.perf_counter()
        while not env.finished:
            tick=time.perf_counter();action=choose_action(config['method'],controller,model,obs,env,True);latencies.append((time.perf_counter()-tick)*1000)
            if stress.get('semantic_switch') and env.tick>=args.max_steps//2 and not last_switch:
                proposal=env.propose_semantics(15);switches.append({'tick':env.tick,'accepted':proposal.accepted,'reason':proposal.reason,'bound':proposal.bound});last_switch=True
            for _ in range(args.action_repeat):
                obs,_,term,trunc,_=env.step(action,observe=_==args.action_repeat-1)
                if term or trunc:break
        metrics=env.episode_metrics();metrics['inference_latency_ms']=float(np.mean(latencies));metrics['CR_percent']=100*metrics['CR']
        record={**spec,'config':config['name'],'protocol_hash':protocol,'metrics':metrics,'wall_seconds':time.perf_counter()-start,
                'QP_setup_count':env.solver.setup_count,'QP_update_count':env.solver.update_count,'semantic_updates':switches,'planner_failed_projections':getattr(controller,'failed_projections',0)}
        if config['suite'] in ('qualitative','semantics') or args.save_trajectories:
            trajectory=folder/(spec['episode_id']+'.npz');np.savez_compressed(trajectory,positions=np.array(env.positions),behavior=np.array(env.behavior));record['trajectory']=str(trajectory)
        atomic_json(target,record)
    rows=read_rows(episodes);summary=summarize(rows);summary.update(config=config['name'],protocol_hash=protocol,expected_episodes=len(specs),complete=len(rows)==len(specs))
    if args.preset=='full' and not config['stress']:
        summary.update(interpolation_sweep(cache,model,controller,control,config,train_config,args))
    atomic_json(folder/'summary.json',summary)
    return config['name'],summary

def train_worker(c,root,args):
    torch.set_num_threads(1);return ensure_training(c,Path(root),args)

def pooled_jobs(function,jobs,workers):
    if workers==1:return [function(*job) for job in jobs]
    results=[]
    with ProcessPoolExecutor(max_workers=workers,mp_context=get_context('spawn'),initializer=worker_threads) as executor:
        futures=[executor.submit(function,*job) for job in jobs]
        for future in as_completed(futures):results.append(future.result())
    return results

def main(args):
    if min(args.workers,args.train_episodes,args.max_steps,args.action_repeat)<1:raise ValueError('Positive budgets/workers required')
    worker_threads()
    if torch.__version__.split('+')[0]!='2.5.1':raise RuntimeError('Torch 2.5.1 required')
    validate_prerequisites(args)
    root=Path(args.output);root.mkdir(parents=True,exist_ok=True);configs=configurations(args.preset)
    if args.methods:configs=[c for c in configs if c['method'] in args.methods or c['name']=='GLMA-Full__hocbf']
    if args.shield!='both':configs=[c for c in configs if c['shield']==args.shield or c['name']=='GLMA-Full__hocbf']
    cache=FrozenCache();manifest=json.loads((ROOT/'assets'/'eval_manifest.json').read_text())
    body={'preset':args.preset,'train_episodes':args.train_episodes,'train_max_steps':args.train_max_steps,'max_steps':args.max_steps,'action_repeat':args.action_repeat,
          'action_gain':args.action_gain,'semantic_weight':args.semantic_weight,'epochs':args.epochs,'batch_size':args.batch_size,'train_curriculum':args.train_curriculum,'a_slew_max':args.a_slew_max,'a_track_margin':args.a_track_margin,'latent_semantics':args.latent_semantics,
          'finite_episode':args.finite_episode,'gamma':args.gamma,'gae_lambda':args.gae_lambda,'training_seed':7,'continuous_sweep':'Care-to-Urgency real-text interpolation; 5x400 physics steps per non-stress config',
          'external_aas_sha256':hashlib.sha256(Path(args.aas_calibration).read_bytes()).hexdigest() if args.aas_calibration else None,'configs':configs,'source_sha256':source_hash(),'frozen_cache_sha256':cache.manifest['cache_sha256'],'evaluation_manifest_sha256':hashlib.sha256((ROOT/'assets'/'eval_manifest.json').read_bytes()).hexdigest(),
          'baseline_provenance':'Local family implementations, not official author code. See baselines/PROVENANCE.md.',
          'stress_protocol':'Static human density in 54 m^3 placement volume; speed is ego command multiplier. Lag delays policy perception only; motor IMU/HO-CBF stay current.',
          'statistical_protocol':'50 paired test seeds. Classical ANOVA/Dunnett are exploratory IID summaries; paired dz also reported.'}
    protocol=hashlib.sha256(json.dumps(_to_jsonable(body),sort_keys=True,allow_nan=False).encode()).hexdigest();body['protocol_hash']=protocol
    if (root/'plan.json').exists():
        if not args.resume:raise FileExistsError('Benchmark root exists; use --resume')
        previous_plan=json.loads((root/'plan.json').read_text())
        if previous_plan['protocol_hash']!=protocol and execution_patch_compatible(previous_plan,body):
            protocol=previous_plan['protocol_hash'];body=previous_plan.copy()
            body['execution_patch']={'kind':'spawn-autograd-only','source_sha256':source_hash()}
            atomic_json(root/'plan.json',body)
        elif previous_plan['protocol_hash']!=protocol:
            if any((root/name).exists() for name in ('training','configs','shared')):raise ValueError('Code/protocol changed with existing run data; use a new output directory')
            # A prior dry-run plan has no experiments to resume. Preserve it,
            # then replace only planning metadata; never mix actual results.
            archive=root/'plan_archive';archive.mkdir(exist_ok=True)
            atomic_json(archive/(previous_plan['protocol_hash']+'.json'),previous_plan)
            atomic_json(root/'plan.json',body)
    else:atomic_json(root/'plan.json',body)
    unique={c['train_key']:c for c in configs if c['method'] in LEARNED and not c['stress']}
    weighted=sum(c['train'].get('data_fraction',1.) for c in unique.values())
    planned={'configs':len(configs),'unique_training_configs':len(unique),'equivalent_full_training_configs':weighted,
             'training_physics_steps_upper_budget':int(weighted*args.train_episodes*(args.train_max_steps or args.max_steps)),
             'evaluation_episodes':sum(len(episode_specs(c,manifest,args.preset)) for c in configs)}
    planned.update(method_families=sorted({c['method'] for c in configs}),paired_evaluation_seeds=len(manifest['episodes']),training_seed=7,convergence_GO=True if args.preset=='full' and not args.allow_unconverged else None)
    if args.preset=='full':planned['runtime_estimate']=runtime_estimate(unique,planned['evaluation_episodes'],sum(not c['stress'] for c in configs),args.workers,args.max_steps)
    atomic_json(root/'workload.json',planned)
    if args.dry_run:print(json.dumps(_to_jsonable(planned),indent=2,allow_nan=False));return planned
    shared=prepare_shared(root,args,cache)
    base=next(c for c in configs if c['name']=='GLMA-Full__hocbf');ensure_training(base,root,args)
    full=torch.load(root/'training'/base['train_key']/'checkpoint.pt',map_location='cpu',weights_only=False)
    if not (shared/'common_control.pt').exists():
        state={name:{k[len(name)+1:]:v for k,v in full['policy'].items() if k.startswith(name+'.')} for name in ('adapter','margin','actuator')};temporary=shared/'common_control.tmp';torch.save(state,temporary);temporary.replace(shared/'common_control.pt')
    others=[c for c in unique.values() if c['train_key']!=base['train_key']]
    pooled_jobs(train_worker,[(c,str(root),args) for c in others],args.workers)
    results=pooled_jobs(evaluate_config,[(c,str(root),args) for c in configs],args.workers)
    groups={c['name']:read_rows(root/'configs'/c['name']/'episodes') for c in configs if c['suite'] in ('main','main_b1')}
    atomic_json(root/'statistics.json',compare(groups,minimum_n=50 if args.preset=='full' else 2))
    atomic_json(root/'aggregate.json',{k:v for k,v in results});print(json.dumps(_to_jsonable({'status':'complete',**planned,'output':str(root)}),indent=2,allow_nan=False));return dict(results)

def parser():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--preset',choices=['pilot','full'],default='pilot');p.add_argument('--workers',type=int,default=1)
    p.add_argument('--shield',choices=['off','hocbf','both'],default='both');p.add_argument('--output');p.add_argument('--resume',action='store_true');p.add_argument('--dry-run',action='store_true');p.add_argument('--allow-unconverged',action='store_true')
    p.add_argument('--train-max-steps',type=int);p.add_argument('--train-episodes',type=int);p.add_argument('--max-steps',type=int);p.add_argument('--action-repeat',type=int,default=4)
    p.add_argument('--action-gain',type=float);p.add_argument('--semantic-weight',type=float)
    p.add_argument('--epochs',type=int,default=4);p.add_argument('--batch-size',type=int);p.add_argument('--train-curriculum',action='store_true')
    p.add_argument('--finite-episode',action='store_true');p.add_argument('--gamma',type=float);p.add_argument('--gae-lambda',type=float)
    p.add_argument('--aas-calibration');p.add_argument('--a-slew-max',type=float,default=.8);p.add_argument('--a-track-margin',type=float);p.add_argument('--latent-semantics',action='store_true');p.add_argument('--save-trajectories',action='store_true');p.add_argument('--methods',nargs='+',choices=METHODS);return p

def finalize(args):
    if args.output is None:args.output=str(ROOT/'results'/('m3_'+args.preset))
    if args.train_episodes is None:args.train_episodes=1 if args.preset=='pilot' else 320
    if args.max_steps is None:args.max_steps=8 if args.preset=='pilot' else 1400
    defaults={'action_gain':1.1 if args.preset=='full' else 2.4,'semantic_weight':16. if args.preset=='full' else .05,'batch_size':256 if args.preset=='full' else 32,'a_track_margin':.5 if args.preset=='full' else .45,'gamma':.999 if args.preset=='full' else .99,'gae_lambda':1. if args.preset=='full' else .95}
    for name,value in defaults.items():
        if getattr(args,name) is None:setattr(args,name,value)
    if args.preset=='full':
        if args.train_max_steps is None:args.train_max_steps=1400
        args.finite_episode=True;args.latent_semantics=True
        if args.aas_calibration is None:args.aas_calibration=str(CALIBRATION)
    return args
if __name__=='__main__':main(finalize(parser().parse_args()))
