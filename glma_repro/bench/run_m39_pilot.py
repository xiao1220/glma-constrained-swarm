"""Offline, resumable M39 Full-first diagnostic. No benchmark launch or model downloads.
--wall-seconds limits Full training; canonical/extended evaluation and matched
ablations are separate work. --smoke is a tiny integration test, never a GO test.
"""
import os
for _key in ('HF_HUB_OFFLINE','TRANSFORMERS_OFFLINE','OPENBLAS_NUM_THREADS','OMP_NUM_THREADS'):
    os.environ[_key]='1'
import sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
import argparse,contextlib,hashlib,json,tempfile,time
import numpy as np
import torch
from scipy.stats import spearmanr
from train.train_ppo import parser as train_parser,run as train_run,evaluate,tensors,atomic_json
from encoders.cache import FrozenCache
from baselines.factory import build_policy
from core.metrics import load_aas,aas_projection_ceiling
from env.swarm_env import SwarmEnv
from env.geometry import DOMAINS

CALIBRATION=ROOT/'results/m36/calibration/aas_calibration.npz'
LOCKED=(ROOT/'core/dynamics.py',ROOT/'core/hocbf_qp.py',ROOT.parent/'GLMA_ECML_PKDD_2027.tex',ROOT.parent/'GLMA_ECML_PKDD_2027_supp.tex')

def hashes():return {str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in (*LOCKED,CALIBRATION)}

def train_args(cli,kind,episodes=None,smoke=False):
    a=train_parser().parse_args([])
    a.output=str(Path(cli.output)/kind);a.episodes=episodes if episodes is not None else cli.episodes
    a.max_steps=8 if smoke else cli.train_max_steps;a.dev_max_steps=8 if smoke else cli.dev_max_steps
    a.finite_episode=True;a.gae_lambda=1.;a.gamma=.999;a.target_kl=.025;a.decision_observations=True
    a.eval_episodes=1 if smoke else 9;a.action_repeat=4;a.epochs=1 if smoke else cli.epochs;a.batch_size=cli.batch_size
    a.seed=cli.seed;a.action_gain=1.1;a.semantic_weight=cli.semantic_weight;a.latent_semantics=True
    a.a_track_margin=.5;a.a_slew_max=.8;a.train_curriculum=not cli.full_distance
    a.no_ltopo=kind=='no_ltopo';a.encoder_type='mlp' if kind=='mlp' else 'attention'
    a.development_eval=True;a.evaluate_initial=True;a.aas_calibration=str(CALIBRATION)
    a.dev_snapshot_every=0 if smoke else 40;a.checkpoint_every=5
    a.wall_seconds=0 if smoke or kind!='full' else cli.wall_seconds
    a.resume=cli.resume and (Path(a.output)/'last.pt').exists()
    return a

def summarize(evaluation):
    rows=evaluation['episodes'];metrics=evaluation['metrics']
    return {'SR':metrics['SR'],'CR':metrics['CR'],'QP_failures':sum(bool(r['shield_failure']) for r in rows),
            'tracking_violations':sum(r['tracking_bound_violations'] for r in rows),
            'anchor_AAS':metrics['AAS'],'mean_speed':metrics['mean_speed'],'goal_dist':metrics['goal_distance_mean'],
            'hybrid_raw_AAS':None,'hybrid_AAS_sub':None,'physical_sweep_rho':None,
            'episodes':rows}

def plateau(curve):
    """Conservative observed plateau, never extrapolated from a single endpoint."""
    rows=[r for r in curve if r['episode']>0][-3:]
    return len(rows)==3 and min(r['SR'] for r in rows)>=.8 and np.ptp([r['SR'] for r in rows])<=.1 and np.ptp([r['anchor_AAS'] for r in rows])<=.03

def interpolation_sweep_passes(row):
    """Canonical physical-controllability gate; missing/nonfinite data fails."""
    rho=row.get('interp_sweep_rho');span=row.get('interp_sweep_speed_span')
    return bool(rho is not None and span is not None and np.isfinite(rho) and np.isfinite(span)
        and rho>=.80 and span>=.10 and row.get('interp_sweep_QP_failures')==0
        and row.get('interp_sweep_tracking_violations')==0)


def strict_go(initial,full,no,mlp,stable):
    if not stable or initial['SR']!=0:return False
    if not interpolation_sweep_passes(full):return False
    if any(r['QP_failures'] or r['tracking_violations'] or r['CR']>0 for r in (full,no,mlp)):return False
    if full['SR']<.8 or full['SR']<mlp['SR']:return False
    if full['anchor_AAS']<=no['anchor_AAS'] or full['hybrid_raw_AAS']<=no['hybrid_raw_AAS']:return False
    anchors=full['per_anchor'];u,s,c=anchors
    return bool(min(r['AAS'] for r in anchors)>0 and full['hybrid_raw_AAS']>0 and
        u['mean_speed']>max(s['mean_speed'],c['mean_speed']) and
        s['vertical_clearance']>max(u['vertical_clearance'],c['vertical_clearance']) and
        c['normalized_jerk']<min(u['normalized_jerk'],s['normalized_jerk']))

def continuous_text_sweep(cache,p,horizon=400):
    """Canonical controllability sweep: interpolate real training text vectors C->U.
    Care acoustic/visual context is fixed. No AAS target is assigned to these
    interpolated inputs. This tests physical controllability, not numeral-language ordering.
    """
    rows=[];text_dim=cache.data['text'].shape[1];scale=cache.manifest['context_scale']
    for alpha in np.linspace(0.,1.,5):
        context=cache.context(2,DOMAINS[0]+'_0').clone()
        context[:text_dim]=torch.as_tensor(((1-alpha)*cache.data['text'][2]+alpha*cache.data['text'][0])*scale)
        e=SwarmEnv(cache,p.adapter,p.margin,p.actuator,DOMAINS[0]+'_0',2,max_steps=horizon,evaluation_map=None,latent_semantics=True,action_gain=1.1,a_track_margin=.5,a_slew_max=.8)
        obs,_=e.reset(seed=31000,options={'context_override':context})
        with torch.no_grad():
            while not e.finished:
                action=p.act(tensors(obs),True)[0].numpy()
                for repeat in range(4):
                    obs,_,term,trunc,_=e.step(action,observe=repeat==3)
                    if term or trunc:break
        row=e.episode_metrics();row.update(alpha=float(alpha));rows.append(row)
    speeds=[r['mean_speed'] for r in rows]
    return {'interp_sweep_rho':float(spearmanr(np.linspace(0,1,5),speeds).statistic) if np.ptp(speeds)>1e-12 else None,
            'interp_sweep_speed_span':float(np.ptp(speeds)),'interp_sweep_episodes':rows,
            'interp_sweep_QP_failures':sum(r['shield_failure'] for r in rows),'interp_sweep_tracking_violations':sum(r['tracking_bound_violations'] for r in rows),
            'interp_sweep_scope':'Canonical physical-controllability GO sweep; 400-step real rollouts; linear unnormalized cached text interpolation; non-text Care context fixed. Numeral sweep remains diagnostic.'}


def extended(cache,path,args,anchor_rows=None):
    """Actual 9-anchor +12-hybrid +5 physical-rollout evaluations, no fitted scores."""
    p=build_policy(cache,encoder_type=args.encoder_type)
    saved=torch.load(path,map_location='cpu',weights_only=False);p.load_state_dict(saved['policy']);p.eval()
    W=load_aas(CALIBRATION);rows=[];sweep=[];start=time.perf_counter()
    def rollout(domain,prompt,seed,horizon):
        e=SwarmEnv(cache,p.adapter,p.margin,p.actuator,domain+'_0',int(prompt),max_steps=horizon,
                   evaluation_map=W,latent_semantics=True,action_gain=1.1,a_track_margin=.5,a_slew_max=.8)
        obs,_=e.reset(seed=seed)
        with torch.no_grad():
            while not e.finished:
                a=p.act(tensors(obs),True)[0].numpy()
                for repeat in range(4):
                    obs,_,term,trunc,_=e.step(a,observe=repeat==3)
                    if term or trunc:break
        return e.episode_metrics()
    if anchor_rows is None:
        for j,domain in enumerate(DOMAINS):
            for prompt in range(3):rows.append(rollout(domain,prompt,31000+j,args.dev_max_steps))
    else:
        if len(anchor_rows)!=9:raise ValueError('Expected nine complete saved anchor episodes')
        rows.extend(anchor_rows)
    hybrid_ids=cache.manifest['hybrid_ids']
    if len(hybrid_ids)!=12:raise ValueError('Expected 12 verified unseen hybrid prompts')
    for prompt in hybrid_ids:rows.append(rollout(DOMAINS[0],prompt,31000,args.dev_max_steps))
    ids=np.flatnonzero(cache.data['splits']=='intensity')[np.linspace(0,49,5,dtype=int)]
    for prompt in ids:sweep.append(rollout(DOMAINS[0],prompt,31000,400))
    anchors=rows[:9];hybrids=rows[9:];allrows=rows+sweep
    def mean(key,rr):return float(np.mean([r[key] for r in rr]))
    speed=[r['mean_speed'] for r in sweep]
    return {'SR':mean('SR',anchors),'CR':mean('CR',allrows),'QP_failures':sum(bool(r['shield_failure']) for r in allrows),
        'tracking_violations':sum(r['tracking_bound_violations'] for r in allrows),'anchor_AAS':mean('AAS',anchors),
        'hybrid_raw_AAS':mean('AAS',hybrids),
        'hybrid_AAS_sub':float(np.mean([r['AAS']/aas_projection_ceiling(cache.data['eval_text'][r['prompt_id']],cache.data['eval_text'][:3]) for r in hybrids])),
        'physical_sweep_speed_span':float(np.ptp(speed)),'physical_sweep_rho':float(spearmanr(ids,speed).statistic) if np.ptp(speed)>1e-12 else None,
        'per_anchor':[{k:mean(k,[r for r in anchors if r['prompt_id']==i]) for k in ('SR','AAS','mean_speed','vertical_clearance','normalized_jerk')} for i in range(3)],
        'episodes':rows,'physical_sweep_episodes':sweep,'evaluation_seconds':time.perf_counter()-start,
        'sweep_scope':'5 real 400-step trajectories; Spearman of measured speed. Hybrids share hospital geometry.',
        **continuous_text_sweep(cache,p)}

def diagnostics(result):
    history=result['training_episodes'];rows=[]
    for end in sorted(set(range(20,len(history)+1,20))|({len(history)} if history else set())):
        chunk=history[max(0,end-20):end]
        rows.append({'episode':end,'curriculum_scale':chunk[-1]['curriculum'],
            **{out:float(np.mean([r[key] for r in chunk])) for out,key in [('mean_speed','mean_speed'),('goal_dist','goal_distance_mean'),('return','return'),('train_SR','SR'),('approx_kl','approx_kl'),('clip_frac','clip_frac')]},
            'log_std':chunk[-1]['log_std'],'L_topo':chunk[-1]['topology_probe']})
    return rows

def runtime_projection(episodes,train_rate,eval_rate):
    from bench.run_m3 import configurations
    configs=configurations('full');keys={r['train_key'] for r in configs if r['method'] in ('GLMA-Full','MAPPO','PPO+CBF','HEIGHT')}
    # Conservative explicit upper bound; actual stress set may have more than 50 prompts.
    from bench.run_m3 import episode_specs
    manifest=json.loads((ROOT/'assets/eval_manifest.json').read_text())
    eval_episodes=sum(len(episode_specs(c,manifest,'full')) for c in configs)
    training=len(keys)*episodes*1000/max(train_rate,1e-9)
    evaluation=eval_episodes*1400/max(eval_rate,1e-9)
    return {'episodes_per_config':episodes,'training_configs':len(keys),'evaluation_episodes':eval_episodes,
        'hours_workers4_70_to_100pct_efficiency':[(training+evaluation)/4/3600,(training+evaluation)/(4*.7)/3600],
        'assumptions':'Serial measured rates; 1000 training and 1400 evaluation physics steps/episode. Shared-machine 4-worker efficiency assumed 70–100%; not measured.'}

def progress_logger(stream,label):
    def emit(event):
        if event['kind']=='dev':
            m=event['metrics'];rows=event.get('episodes',[])
            arr=np.mean([r.get('per_agent_arrival_rate',0) for r in rows]) if rows else 0.
            qp=sum(r['shield_failure'] for r in rows);track=sum(r['tracking_bound_violations'] for r in rows)
            detail=[]
            for prompt in range(3):
                rr=[r for r in rows if r['prompt_id']==prompt]
                if rr:
                    avg=lambda k:float(np.mean([r[k] for r in rr]));w=np.mean([r['semantic_weights'] for r in rr],0)
                    detail.append(f"p{prompt}:v={avg('mean_speed'):.3f},h={avg('vertical_clearance'):.3f},j={avg('normalized_jerk'):.4f},w={np.round(w,3).tolist()}")
            print(f"[{label} dev ep {event['episode']} | SR={m['SR']:.3f} arr%={100*arr:.1f} QP={qp} Track={track} AAS={m['AAS']:.4f} | {'; '.join(detail)}]",file=stream,flush=True)
        else:
            h=event['history'];n=event['episode'];elapsed=event['elapsed']
            mean=lambda key:float(np.mean([r[key] for r in h]))
            print(f"[{label} ep {n}/{event['target']} | {elapsed:.0f}s | {elapsed/n:.2f}s/ep | train_SR={mean('SR'):.3f} | goal_dist={mean('goal_distance_mean'):.3f} | speed={mean('mean_speed'):.3f} | L_topo={h[-1]['topology_probe']:.5f}]",file=stream,flush=True)
    return emit

def completed_report_inputs(root,episodes):
    try:
        report=json.loads((root/'REPORT_M39.json').read_text());matched=report['matched_episodes']
        for kind,want in (('full',episodes),('no_ltopo',matched),('mlp',matched)):
            m=json.loads((root/kind/'metrics.json').read_text())
            if m['episodes_trained']!=want or not (root/kind/'checkpoint.pt').exists():return False
        return True
    except (OSError,KeyError,ValueError):return False


def recover_report(cli,root,cache):
    """Read-only checkpoints; NEVER calls train_run or rewrites training outputs."""
    before=hashes();report=json.loads((root/'REPORT_M39.json').read_text())
    protocol=json.loads((root/'protocol.json').read_text())
    for name in ('seed','train_max_steps','dev_max_steps','epochs','batch_size','semantic_weight','full_distance'):
        if protocol[name]!=getattr(cli,name):raise ValueError('Report recovery protocol mismatch: '+name)
    if protocol['cache_sha256']!=cache.manifest['cache_sha256']:raise ValueError('Frozen cache changed')
    # Serialization/report code changed intentionally; executable policy/dynamics
    # must still match the saved run. No changed-code checkpoint is resumed.
    for name in ('models/glma_policy.py','env/swarm_env.py'):
        if hashlib.sha256((ROOT/name).read_bytes()).hexdigest()!=protocol['sources'][name]:raise ValueError('Model/environment source changed: '+name)
    result=json.loads((root/'full/metrics.json').read_text());matched=report['matched_episodes']
    training_hashes={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for kind in ('full','no_ltopo','mlp')
                     for p in (list((root/kind).glob('*.pt'))+[root/kind/'metrics.json',root/kind/'train_config.json'])}
    report.setdefault('extended_snapshots',{})
    def save():
        if hashes()!=before:raise RuntimeError('Protected file changed')
        for path,digest in training_hashes.items():
            if hashlib.sha256(Path(path).read_bytes()).hexdigest()!=digest:raise RuntimeError('Training artifact modified')
        report['zero_retraining_verified']=True;report['locked_hashes_unchanged']=True
        report['remaining_gaps']=report_gaps(report)
        atomic_json(root/'REPORT_M39.json',report)
    save()
    for kind in ('full','no_ltopo','mlp'):
        if kind not in report.setdefault('extended',{}):
            a=train_args(cli,kind,matched);path=root/kind/(f'episode{matched:03d}.pt' if kind=='full' else 'checkpoint.pt')
            row=extended(cache,path,a);m=json.loads((root/kind/'metrics.json').read_text())
            row.update(model=kind,episode=matched,L_topo=m['topology_probe_history'][matched]);report['extended'][kind]=row;save()
    for episode in (matched,result['episodes_trained']):
        key=str(episode)
        if key in report['extended_snapshots']:continue
        if episode==matched:row=dict(report['extended']['full'])
        else:
            print(f'[Report recovery: evaluating Full ep {episode}; NO training]',flush=True)
            row=extended(cache,root/'full'/f'episode{episode:03d}.pt',train_args(cli,'full'),anchor_rows=result['evaluation_episodes'])
        row.update(model='Full',episode=episode,L_topo=result['topology_probe_history'][episode])
        report['extended_snapshots'][key]=row;save()
    def enrich(row):
        sweep=row.get('physical_sweep_episodes',[])
        if sweep:row['physical_sweep_speed_span']=float(np.ptp([r['mean_speed'] for r in sweep]))
        anchors=[e for e in row['episodes'] if e['prompt_id']<3]
        row['per_anchor']=[{'prompt':i,**{k:float(np.mean([e[k] for e in anchors if e['prompt_id']==i])) for k in ('AAS','mean_speed','vertical_clearance','normalized_jerk')},
                           'omega':np.mean([e['semantic_weights'] for e in anchors if e['prompt_id']==i],0).tolist()} for i in range(3)]
    for row in list(report['extended'].values())+list(report['extended_snapshots'].values()):enrich(row)
    stable=bool(plateau(report['curve']));full=report['extended']['full'];no=report['extended']['no_ltopo'];mlp=report['extended']['mlp'];initial=report['curve'][0]
    report['plateau_verified']=stable;report['GO']=bool(strict_go(initial,full,no,mlp,stable));report['status']='complete'
    gaps=[]
    if not stable:gaps.append('No observed plateau under existing three-snapshot criterion')
    if not interpolation_sweep_passes(full):gaps.append('Canonical interpolation sweep gate failed')
    if full['QP_failures'] or full['tracking_violations'] or full['CR']:gaps.append('Matched Full safety gate failed')
    if full['anchor_AAS']<=no['anchor_AAS']:gaps.append('Full does not beat no-topology on anchor AAS')
    if full['hybrid_raw_AAS']<=no['hybrid_raw_AAS']:gaps.append('Full does not beat no-topology on hybrid AAS')
    if min(r['AAS'] for r in full['per_anchor'])<=0:gaps.append('At least one matched Full anchor AAS is non-positive')
    u,s,c=full['per_anchor']
    if not(u['mean_speed']>max(s['mean_speed'],c['mean_speed']) and s['vertical_clearance']>max(u['vertical_clearance'],c['vertical_clearance']) and c['normalized_jerk']<min(u['normalized_jerk'],s['normalized_jerk'])):gaps.append('Physical mode ordering is incomplete')
    if no['QP_failures'] or no['tracking_violations'] or mlp['QP_failures'] or mlp['tracking_violations']:gaps.append('An ablation safety gate failed')
    report['remaining_gaps']=gaps;report['reason']='All existing strict gates passed.' if report['GO'] else '; '.join(gaps) or 'Existing strict GO criteria failed'
    report['runtime_estimate']=runtime_projection(matched,result['cpu_training_steps_per_second'],result['cpu_eval_steps_per_second']) if report['GO'] else None
    report['recovery']='Reused cached evaluations; evaluated missing snapshots only. Checkpoints and training JSONs byte-identical.'
    report.pop('error',None);save();print_summary(report);return report


def report_gaps(report):
    if bool(report.get('GO',False)):return []
    if report.get('error'):return [str(report['error'])]
    ext=report.get('extended',{})
    if report.get('status')=='complete' and all(k in ext for k in ('full','no_ltopo','mlp')):
        f,n,m=ext['full'],ext['no_ltopo'],ext['mlp'];g=[]
        if not report.get('plateau_verified'):g.append('Observed learning plateau not established')
        if report['curve'][0]['SR']!=0:g.append('Initial policy is not weak')
        for name,row in ext.items():
            if row['QP_failures'] or row['tracking_violations'] or row['CR']:g.append(name+': safety gate failed')
        if f['SR']<.8 or f['SR']<m['SR']:g.append('Full navigation/MLP comparison gate failed')
        if f['anchor_AAS']<=n['anchor_AAS']:g.append('Full does not beat no-topology anchor AAS')
        if f['hybrid_raw_AAS']<=n['hybrid_raw_AAS'] or f['hybrid_raw_AAS']<=0:g.append('Hybrid AAS gate failed')
        if not interpolation_sweep_passes(f):g.append('Canonical interpolation sweep gate failed (rho>=0.80, span>=0.10, QP=Track=0 required)')
        u,s,c=f['per_anchor']
        if min(x['AAS'] for x in (u,s,c))<=0:g.append('At least one anchor AAS is non-positive')
        if not(u['mean_speed']>max(s['mean_speed'],c['mean_speed']) and s['vertical_clearance']>max(u['vertical_clearance'],c['vertical_clearance']) and c['normalized_jerk']<min(u['normalized_jerk'],s['normalized_jerk'])):g.append('Physical mode ordering is incomplete')
        return g or ['Strict verification did not pass']
    return [report.get('reason') or ('Verification pending: '+report.get('status','unknown'))]


def execute(cli):
    torch.set_num_threads(1)
    if torch.__version__.split('+')[0]!='2.5.1':raise RuntimeError('Torch 2.5.1 is required')
    root=Path(cli.output)/'_smoke' if cli.smoke else Path(cli.output)
    root.mkdir(parents=True,exist_ok=True);before=hashes();cache=FrozenCache()
    if cli.resume and not cli.smoke and completed_report_inputs(root,cli.episodes):return recover_report(cli,root,cache)
    if not cli.smoke:
        signature={'seed':cli.seed,'train_max_steps':cli.train_max_steps,'dev_max_steps':cli.dev_max_steps,
                   'epochs':cli.epochs,'batch_size':cli.batch_size,'semantic_weight':cli.semantic_weight,
                   'full_distance':cli.full_distance,'cache_sha256':cache.manifest['cache_sha256'],
                   'sources':{str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in
                              (ROOT/'train/train_ppo.py',ROOT/'env/swarm_env.py',ROOT/'models/glma_policy.py',Path(__file__).resolve())}}
        protocol=root/'protocol.json'
        if protocol.exists() and json.loads(protocol.read_text())!=signature:raise ValueError('Run protocol/source changed; use a clean output folder')
        if not protocol.exists():atomic_json(protocol,signature)
    report={'GO':False,'status':'started','smoke':cli.smoke,'locked_hashes':before,'calibration_scope':'Fixed independent training-anchor map; never refitted','curve':[]}
    def save():
        if hashes()!=before:raise RuntimeError('Protected file or calibration hash changed')
        report['locked_hashes_unchanged']=True;report['remaining_gaps']=report_gaps(report)
        atomic_json(root/'REPORT_M39.json',report)
    save()
    try:
        if cli.smoke:
            with tempfile.TemporaryDirectory(prefix='tiny_',dir=root) as tmp:
                a=train_args(cli,'full',2,True);a.output=tmp
                with (root/'smoke.log').open('w') as log,contextlib.redirect_stdout(log):r=train_run(a)
                if r['episodes_trained']!=2 or not np.isfinite(r['final_topology_loss']):raise RuntimeError('Tiny smoke incomplete')
                report.update(status='smoke_passed',episodes=2,training_steps=r['training_steps'],GO=False,reason='Smoke verifies execution only; no convergence claim.')
            save();print('SMOKE PASS: 2 tiny training episodes; NO-GO (not a convergence test)');return report
        a=train_args(cli,'full');a.progress_callback=progress_logger(sys.stdout,'Full');full_dir=Path(a.output)
        full_dir.mkdir(exist_ok=True)
        initial_path=root/'initial.json'
        if initial_path.exists():initial=json.loads(initial_path.read_text())
        else:
            print('[Initial canonical evaluation: 9 full-map cases]',flush=True)
            torch.manual_seed(cli.seed);p=build_policy(cache)
            initial=summarize(evaluate(cache,p,a,load_aas(CALIBRATION),json.loads((ROOT/'assets/eval_manifest.json').read_text())))
            atomic_json(initial_path,initial)
        report['curve']=[{'model':'Initial','episode':0,**initial}]
        if initial['SR']!=0:
            report.update(status='initial_gate_failed',reason='Initial canonical SR must be zero.');save();print('NO-GO: episode-0 shortcut check failed');return report
        # Canonical episode-0 was already measured above; avoid a duplicate 9-case pass.
        a.evaluate_initial=False
        print(f'[Full training: up to {a.episodes} episodes / {a.wall_seconds:g}s]',flush=True)
        with (root/'full.log').open('a') as log,contextlib.redirect_stdout(log):result=train_run(a)
        final_episode=result['episodes_trained'];candidates=[]
        for file in sorted(full_dir.glob('dev*.json')):
            episode=int(file.stem[3:]);row={'model':'Full','episode':episode,**summarize(json.loads(file.read_text())),'L_topo':result['topology_probe_history'][episode]}
            report['curve'].append(row);candidates.append((row,full_dir/f'episode{episode:03d}.pt'))
        final={'model':'Full','episode':final_episode,**summarize({'episodes':result['evaluation_episodes'],'metrics':result['evaluation_metrics']}),'L_topo':result['final_topology_loss']}
        if not candidates or candidates[-1][0]['episode']!=final_episode:report['curve'].append(final)
        candidates.append((final,full_dir/'checkpoint.pt'))
        report['diagnostics_per20']=diagnostics(result)
        for row in report['diagnostics_per20']:
            nearby=[r for r in report['curve'] if r['episode']<=row['episode']];row['dev_SR']=nearby[-1]['SR'];row['dev_SR_measured_at_episode']=nearby[-1]['episode']
        best,path=max(candidates,key=lambda pair:(pair[0]['SR'],pair[0]['anchor_AAS'],pair[0]['episode']))
        report.update(training_episodes=final_episode,best_episode=best['episode'],training_steps=result['training_steps'],training_steps_per_second=result['cpu_training_steps_per_second'])
        if best['SR']<.8:
            report.update(status='navigation_gate_failed',reason='Canonical Full SR below 80%; ablations and extended evaluation skipped.');save();print_summary(report);return report
        matched=best['episode'];report['matched_episodes']=matched
        full=extended(cache,path,a);full.update(model='Full matched',episode=matched,L_topo=result['topology_probe_history'][matched]);report['extended']={'full':full};save()
        for kind in ('no_ltopo','mlp'):
            ab=train_args(cli,kind,matched);ab.progress_callback=progress_logger(sys.stdout,kind)
            with (root/(kind+'.log')).open('a') as log,contextlib.redirect_stdout(log):r=train_run(ab)
            if r['episodes_trained']!=matched:raise RuntimeError('Ablation budget mismatch')
            row=extended(cache,Path(ab.output)/'checkpoint.pt',ab)
            row.update(model=kind,episode=matched,L_topo=r['final_topology_loss']);report['extended'][kind]=row;save()
        stable=plateau(report['curve']);report['plateau_verified']=stable
        report['GO']=strict_go(initial,full,report['extended']['no_ltopo'],report['extended']['mlp'],stable)
        report.pop('remaining_gaps',None)
        report.update(status='complete',reason='All strict gates passed.' if report['GO'] else 'At least one safety, learning, ordering, matched-ablation, or plateau gate failed.')
        if stable:report['runtime_estimate']=runtime_projection(matched,result['cpu_training_steps_per_second'],result['cpu_eval_steps_per_second'])
        else:report['runtime_estimate']=None
        save();print_summary(report);return report
    except Exception as exc:
        report.update(status='execution_failed',error=type(exc).__name__+': '+str(exc),GO=False);save();raise

def print_summary(report):
    print('Model Ep SR CR QP Track AnchorAAS HybridAAS AASsub interp_rho interp_span num_rho num_span Ltopo')
    for r in report.get('curve',[])+list(report.get('extended',{}).values()):
        print(r['model'],r['episode'],*[str(r.get(k,'n/a')) for k in ('SR','CR','QP_failures','tracking_violations','anchor_AAS','hybrid_raw_AAS','hybrid_AAS_sub','interp_sweep_rho','interp_sweep_speed_span','physical_sweep_rho','physical_sweep_speed_span','L_topo')])
    print('GO' if report['GO'] else 'NO-GO',report.get('reason',''))

def parser():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',default=str(ROOT/'results/m310/pilot'));p.add_argument('--episodes',type=int,default=160)
    p.add_argument('--wall-seconds',type=float,default=240);p.add_argument('--resume',action='store_true');p.add_argument('--smoke',action='store_true')
    p.add_argument('--train-max-steps',type=int,default=1400);p.add_argument('--dev-max-steps',type=int,default=1400)
    p.add_argument('--epochs',type=int,default=4);p.add_argument('--batch-size',type=int,default=256);p.add_argument('--seed',type=int,default=7)
    p.add_argument('--semantic-weight',type=float,default=16.);p.add_argument('--full-distance',action='store_true')
    return p

if __name__=='__main__':
    cli=parser().parse_args()
    if min(cli.episodes,cli.train_max_steps,cli.dev_max_steps,cli.epochs,cli.batch_size)<1 or cli.wall_seconds<0:raise ValueError('Invalid budget')
    execute(cli)
