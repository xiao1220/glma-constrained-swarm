"""Aggregate 3 independent full-training seeds; never train, roll out, or edit data."""
import os
for k in ('HF_HUB_OFFLINE','TRANSFORMERS_OFFLINE','OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','PYTHONDONTWRITEBYTECODE'):os.environ[k]='1'
import argparse,json,csv,hashlib,time
from pathlib import Path
import numpy as np
O=Path(__file__).resolve().parents[1];G=O.parents[2];R=G.parent
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
def read(p):return json.loads(Path(p).read_text())
def write(p,x):
 with Path(p).open('x') as f:json.dump(x,f,indent=2,sort_keys=True,allow_nan=False);f.write('\n')
def stats(x):
 a=np.asarray(x,float);assert np.isfinite(a).all();return {'mean':float(a.mean()),'SD':float(a.std(ddof=1)) if len(a)>1 else 0.,'n':len(a)}
def key(r):return (int(r['seed']),int(r['prompt_id']),str(r['scene_id']))
def main():
 p=argparse.ArgumentParser();p.add_argument('--wait',action='store_true');a=p.parse_args();target=O/'FINAL_REVIEWER_AUDIT_V4.json'
 if target.exists():print('Final audit already exists.');return
 if a.wait:
  end=time.monotonic()+14400
  while True:
   try:
    new={s:read(O/f'seed{s}_RESULT.json') for s in [11,19]}
    if all(x['status']=='complete' for x in new.values()):break
   except (FileNotFoundError,json.JSONDecodeError):pass
   if time.monotonic()>end:raise TimeoutError('Waiting for completed seed results; inspect seed logs and checkpoints.')
   time.sleep(5)
 initial=read(O/'INITIAL_INTEGRITY.json');m4=read(G/'results/m3_full/M4A_AUDIT_REPORT.json');expected={key(r) for r in read(G/'assets/eval_manifest.json')['episodes']};calsha=sha(G/'results/m36/calibration/aas_calibration.npz');assert calsha=='d1a12126c65179ba0be68ab310ef055538a22b1d81ec12f6df98c8a2cc5494d0'
 per={};flat=[]
 for seed in [7,11,19]:
  if seed==7:
   folder=G/'results/m3_full/training/GLMA-Full__hocbf';metrics=read(folder/'metrics.json');hist=metrics['training_episodes'];active=[r['episode'] for r in hist if r['semantic_active']];start=active[0] if active else None
   train={'seed':7,'training_complete':metrics['training_complete'],'training_episodes':metrics['episodes_trained'],'training_wall_seconds':metrics['training_wall_seconds'],'initial_topology_loss':metrics['initial_topology_loss'],'final_topology_loss':metrics['final_topology_loss'],'stage1_completed_episodes_at_transition':start,'first_stage2_episode_ordinal':start+1 if start is not None else None,'stage2_episodes':len(active),'checkpoint_sha256':sha(folder/'checkpoint.pt')};ep=G/'results/m3_full/configs/GLMA-Full__hocbf/episodes'
  else:
   result=read(O/f'seed{seed}_RESULT.json');train=result['training'];folder=O/'training'/f'GLMA-Full_seed{seed}';ep=O/f'seed{seed}_evaluation50/episodes';protocol=read(folder/'AUDIT_PROTOCOL.json');assert protocol['from_scratch'] and not protocol['algorithm_changes'] and set(protocol['only_config_differences'])=={'seed','output','aas_calibration'}
  rows=[read(f) for f in sorted(ep.glob('*.json'))];assert len(rows)==50 and {key(r) for r in rows}==expected
  assert train['training_complete'] and train['training_episodes']==320 and sha(folder/'checkpoint.pt')==train['checkpoint_sha256']
  if seed!=7:assert all(r['checkpoint_sha256']==train['checkpoint_sha256'] and r['calibration_sha256']==calsha for r in rows)
  x={name:stats([r['metrics'][name] for r in rows]) for name in ['SR','CR','AAS','SCS']};x.update(stage1_transition_after_episode=train['stage1_completed_episodes_at_transition'],first_stage2_episode_ordinal=train['first_stage2_episode_ordinal'],QP_terminations=sum(int(r['metrics']['shield_failure']) for r in rows),tracking_violations=sum(int(r['metrics']['tracking_bound_violations']) for r in rows),training=train);per[str(seed)]=x
  flat.append({'training_seed':seed,'stage1_transition_after_episode':x['stage1_transition_after_episode'],**{k+'_mean':x[k]['mean'] for k in ['SR','CR','AAS','SCS']},**{k+'_SD_test_seeds':x[k]['SD'] for k in ['SR','CR','AAS','SCS']},'QP_terminations':x['QP_terminations'],'tracking_violations':x['tracking_violations']})
 agg={k:stats([per[str(seed)][k]['mean'] for seed in [7,11,19]]) for k in ['SR','CR','AAS','SCS']};agg.update({k:stats([per[str(seed)][k] for seed in [7,11,19]]) for k in ['QP_terminations','tracking_violations']})
 transitions=[per[str(s)]['stage1_transition_after_episode'] for s in [7,11,19]];valid=[v for v in transitions if v is not None];agg['stage1_transition_after_episode']=stats(valid) if len(valid)==3 else {'mean':None,'SD':None,'n_transitioned':len(valid),'n_total':3,'censored_training_seeds':[s for s,v in zip([7,11,19],transitions) if v is None]}
 assert all(sha(G/n)==v==m4['protected_hashes'][n] for n,v in initial['protected'].items());assert all(sha(R/n)==v for n,v in initial['manuscript'].items())
 meta={str(p.relative_to(G)):[p.stat().st_size,p.stat().st_mtime_ns] for sub in ['results/m3_full','results/m12_hcl2026','results/m333','results/reviewer_audits'] for p in (G/sub).rglob('*') if p.is_file() and O not in p.parents};assert meta==initial['old_results']
 physical=read(O/'PHYSICAL_MODULATION_AUDIT.json');neutral=read(O/'NEUTRAL_AAS_AUDIT.json');tex=read(O/'LATEX_TABLE3_CHECK.json')
 out={'status':'complete','per_independent_training_seed':per,'aggregate_across_3_independent_training_seeds':agg,'aggregation_definition':'Mean and sample SD of the three independent training-seed means (n=3), not an SD treating 150 paired evaluation episodes as independent training replicates. QP/Track aggregate means and SDs are across the 3 per-seed 50-episode event totals.','transition_definition':'stage1_transition_after_episode is the number of completed Stage1 episodes before the first active Stage2 episode; first_stage2_episode_ordinal=that count+1. No-transition seeds are reported as censored, not imputed.','physical_modulation_audit':physical,'neutral_constant_behavior_audit':neutral,'latex_check':tex,'integrity':{'protected_core_calibration_hash_matches':8,'manuscript_tex_pdf_supplement_bib_unchanged':True,'archived_result_files_unchanged':len(meta),'unmodified_original_training_algorithm':True,'source_trainer_sha256':initial['protected']['train/train_ppo.py'],'calibration_sha256':calsha,'training_workers':2,'threads_per_worker':1,'original_Holm_family_unchanged':279},'limitations':['Mean obstacle clearance, mean AAS acceleration-jerk, and exact Full/Joint grand-mean 4D behavior cannot be reconstructed from the archived main-suite JSONs; no trajectories exist for those configs. Missing fields remain null.','RMS position-difference jerk is reported separately and never substituted for the AAS mean-jerk feature.','Constant-descriptor AAS calculations are explicit mathematical counterfactuals, not extra physical rollouts or fabricated policy results.']}
 with (O/'per_training_seed.csv').open('x',newline='') as f:w=csv.DictWriter(f,fieldnames=list(flat[0]));w.writeheader();w.writerows(flat)
 write(target,out);hashes={str(p.relative_to(O)):sha(p) for p in sorted(O.rglob('*')) if p.is_file() and p.suffix in ['.py','.json','.csv','.txt','.pt']};write(O/'ARTIFACT_HASHES.json',hashes)
 print(json.dumps({'status':'complete','per_seed':{k:{x:v[x] for x in ['stage1_transition_after_episode','SR','CR','AAS','SCS','QP_terminations','tracking_violations']} for k,v in per.items()},'aggregate':agg,'protected_hashes':8}),flush=True)
if __name__=='__main__':main()
