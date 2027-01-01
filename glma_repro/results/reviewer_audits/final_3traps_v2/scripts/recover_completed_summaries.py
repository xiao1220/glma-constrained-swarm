"""Recover only missing post-rollout summaries after a path-formatting error.
No simulation, optimization, checkpoint rewriting or metric alteration occurs.
"""
from pathlib import Path
import json,hashlib
from bench.run_m13_early_switch import ROOT,BASE,CALIBRATION,read,write,sha,summarize
OUT=Path(__file__).resolve().parents[1]
plan=read(BASE/'plan.json');manifest=read(ROOT/'assets/eval_manifest.json')['episodes'];expected={(s['seed'],s['prompt_id'],s['scene_id']) for s in manifest};recoveries=[]
source=OUT/'scripts/run_stage2_seed.py';executed=source.read_text();snap=OUT/'source_snapshots';snap.mkdir(exist_ok=False);(snap/'run_stage2_seed_executed.py').write_text(executed)
for seed in [11,19]:
 for arm in ['projected','without_projection']:
  folder=OUT/f'B_{arm}_seed{seed}';logs=(OUT/f'stage2_{seed}_{arm}.log').read_text();assert 'ValueError:' in logs and 'is not in the subpath of' in logs
  assert not (folder/'RESULT.json').exists() and not (folder/'evaluation50/SUMMARY.json').exists()
  records=[read(p) for p in sorted((folder/'evaluation50/episodes').glob('*.json'))];assert len(records)==50 and {(r['seed'],r['prompt_id'],r['scene_id']) for r in records}==expected
  cp=folder/'checkpoint.pt';training=read(folder/'TRAINING_AUDIT.json');ch=sha(cp);cal=sha(CALIBRATION);assert ch==training['checkpoint_sha256'] and all(r['checkpoint_sha256']==ch and r['calibration_sha256']==cal for r in records)
  assert training['new_training_episodes']==190 and len(training['semantic_updates'])==15 and training['frozen_nonhead_tensors_verified']==49
  summary={**summarize(records),'status':'complete_recovered_from_saved_episodes','checkpoint':str(cp.relative_to(ROOT)),'checkpoint_sha256':ch,'calibration_sha256':cal,'trigger_step':None,'action_repeat':plan['action_repeat'],'max_physics_steps':plan['max_steps'],'dt':.02,'wall_seconds':None,'timing_note':'Evaluation wall time was not persisted before the post-rollout path exception; not reconstructed or invented.','AAS_definition':'Canonical complete-episode AAS with locked M36 calibration.','recovery':'All 50 episode JSONs and CSV were complete; only relative-path formatting of the summary failed. No training or evaluation was rerun.'}
  write(folder/'evaluation50/SUMMARY.json',summary);write(folder/'RESULT.json',{'training':training,'evaluation':summary})
  recoveries.append({'Stage2_seed':seed,'arm':arm,'verified_episodes':50,'checkpoint_sha256':ch,'simulation_rerun':False})
a='def run_arm(root,arm,seed):\n';assert executed.count(a)==1;fixed=executed.replace(a,a+'    root=Path(root).resolve()\n',1);source.write_text(fixed)
write(OUT/'POSTPROCESSING_RECOVERY.json',{'scope':'Summary path serialization only; model training and all 200 evaluation rollouts had completed before failure.','recoveries':recoveries,'executed_worker_sha256':hashlib.sha256(executed.encode()).hexdigest(),'fixed_worker_sha256':sha(source),'released_fix':'Resolve output root at entry, preventing future relative-path summary errors.','missing_timing':'Per-evaluation wall time remains null rather than fabricated.'})
print('Recovered four summaries from complete, verified episode records; no reruns.')
