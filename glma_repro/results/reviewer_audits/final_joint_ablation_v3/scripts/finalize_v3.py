"""Read saved completed results; pair by seed/prompt/scene; finalize V3 audit.
No training, simulation, source grep, or solver-history re-audit occurs here.
"""
import os
for k in ('HF_HUB_OFFLINE','TRANSFORMERS_OFFLINE','OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','PYTHONDONTWRITEBYTECODE'):os.environ[k]='1'
import argparse,csv,hashlib,json,time,math
from pathlib import Path
import numpy as np
from scipy.stats import wilcoxon
O=Path(__file__).resolve().parents[1];G=O.parents[2];R=G.parent
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
def read(p):return json.loads(Path(p).read_text())
def write(p,x):
 with Path(p).open('x') as f:json.dump(x,f,indent=2,sort_keys=True,allow_nan=False);f.write('\n')
def stats(x):
 a=np.asarray(x,dtype=float);assert len(a)==50 and np.isfinite(a).all();return {'mean':float(a.mean()),'SD':float(a.std(ddof=1)),'n':len(a)}
def key(r):return (int(r['seed']),int(r['prompt_id']),str(r['scene_id']))
def paired(a,b):
 a=np.asarray(a,float);b=np.asarray(b,float);diff=a-b
 if np.all(diff==0):p=1.;stat=0.
 else:
  r=wilcoxon(a,b,alternative='two-sided',zero_method='wilcox',method='auto');p=float(r.pvalue);stat=float(r.statistic)
 return {'n_pairs':len(a),'raw_two_sided_p':p,'statistic':stat,'mean_joint_minus_archived':float(diff.mean()),'zero_difference_pairs':int((diff==0).sum())}
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--wait',action='store_true');ap.add_argument('--pid',type=int);a=ap.parse_args()
 target=O/'FINAL_REVIEWER_AUDIT_V3.json'
 if target.exists():print(json.dumps({'already_complete':str(target)}));return
 if a.wait:
  limit=time.monotonic()+7200
  while True:
   try:
    done=read(O/'RESULT.json')
    if (O/'evaluation50/SUMMARY.json').exists() and len(list((O/'evaluation50/episodes').glob('*.json')))==50:break
   except (FileNotFoundError,json.JSONDecodeError):pass
   if time.monotonic()>limit:raise TimeoutError('Completed training/evaluation result not available')
   if a.pid:
    try:os.kill(a.pid,0)
    except PermissionError:pass # Sandbox cannot signal an otherwise live detached process.
    except ProcessLookupError:
     time.sleep(2)
     if not (O/'RESULT.json').exists():raise RuntimeError('Training process ended before writing RESULT.json; inspect resume.log')
   time.sleep(5)
 result=read(O/'RESULT.json');train=result['training'];assert train['training_episodes']==320 and train['all_parameters_finite']
 initial=read(O/'INITIAL_INTEGRITY.json');resume=read(O/'RESUME_PROVENANCE.json');protocol=read(O/'JOINT_PROTOCOL.json')
 assert protocol['training_seed']==7 and not protocol['heldout_feedback_into_training']
 new=[read(p) for p in sorted((O/'evaluation50/episodes').glob('*.json'))]
 old=[read(p) for p in sorted((G/'results/m3_full/configs/GLMA-Full__hocbf/episodes').glob('*.json'))]
 assert len(new)==len(old)==50
 ni={key(r):r for r in new};oi={key(r):r for r in old};manifest={key(r) for r in read(G/'assets/eval_manifest.json')['episodes']}
 assert len(ni)==len(oi)==50 and set(ni)==set(oi)==manifest and {k[0] for k in ni}==set(range(42000,42050))
 keys=sorted(ni);cal=G/'results/m36/calibration/aas_calibration.npz';calsha=sha(cal)
 assert calsha=='d1a12126c65179ba0be68ab310ef055538a22b1d81ec12f6df98c8a2cc5494d0'
 assert all(r['checkpoint_sha256']==train['checkpoint_sha256'] and r['calibration_sha256']==calsha for r in new)
 assert sha(O/'training/GLMA_joint__hocbf/checkpoint.pt')==train['checkpoint_sha256']
 summary={m:stats([ni[k]['metrics'][m] for k in keys]) for m in ['SR','CR','AAS','SCS']}
 reference={m:stats([oi[k]['metrics'][m] for k in keys]) for m in ['SR','CR','AAS','SCS']}
 tests={m:paired([ni[k]['metrics'][m] for k in keys],[oi[k]['metrics'][m] for k in keys]) for m in ['SR','CR','AAS','SCS']}
 for label,field in [('QP_terminations','shield_failure'),('tracking_violations','tracking_bound_violations')]:
  summary[label]=sum(int(ni[k]['metrics'][field]) for k in keys);reference[label]=sum(int(oi[k]['metrics'][field]) for k in keys)
  tests[label]=paired([ni[k]['metrics'][field] for k in keys],[oi[k]['metrics'][field] for k in keys])
 m4=read(G/'results/m3_full/M4A_AUDIT_REPORT.json')['protected_hashes']
 assert all(sha(G/n)==v==m4[n] for n,v in initial['protected'].items())
 assert all(sha(R/n)==v for n,v in initial['manuscript'].items())
 metadata={str(p.relative_to(G)):[p.stat().st_size,p.stat().st_mtime_ns] for sub in ['results/m3_full','results/m12_hcl2026','results/m333','results/reviewer_audits'] for p in (G/sub).rglob('*') if p.is_file() and O not in p.parents}
 assert metadata==initial['old_results']
 assert sha(O/'SOLVER_HISTORY_AUDIT.json')==resume['saved_solver_audit_sha256'] and sha(O/'LATEX_SOURCE_GREP.json')==resume['saved_latex_grep_sha256']
 assert sha(O/'scripts/run_joint.py')==resume['joint_run_script_sha256'] and sha(O/'scripts/joint_run_generated.py')==resume['generated_run_sha256']
 assert len(train['semantic_updates'])==26 and train['navigation_pair_updates']==160
 flat=[]
 for k in keys:
  row={'seed':k[0],'prompt_id':k[1],'scene_id':k[2]}
  for m in ['SR','CR','AAS','SCS','shield_failure','tracking_bound_violations']:
   row['joint_'+m]=ni[k]['metrics'][m];row['archived_'+m]=oi[k]['metrics'][m]
  flat.append(row)
 with (O/'paired_comparison50.csv').open('x',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(flat[0]));w.writeheader();w.writerows(flat)
 output={'status':'complete','experiment':'Matched-budget joint one-phase GLMA ablation; seed7, 320 episodes, original detached navigation/topology and episodic-head PPO objectives.','joint_1stage':summary,'archived_GLMA_Full':reference,'paired_Wilcoxon_raw':tests,'test_method':{'alternative':'two-sided','zero_method':'wilcox','method':'auto','pairing':['seed','prompt_id','scene_id'],'all_zero_difference_convention':'p=1','original_global_Holm_family_unchanged':279,'no_adjustment_applied_to_new_tests':True},'protocol':protocol,'training_audit':train,'resume_provenance':resume,'solver_history_audit_saved_not_rerun':read(O/'SOLVER_HISTORY_AUDIT.json'),'latex_source_grep_saved_not_rerun':read(O/'LATEX_SOURCE_GREP.json'),'integrity':{'protected_core_calibration_SHA256_matches':8,'manuscript_tex_pdf_supplement_bibliography_unchanged':True,'archived_result_files_unchanged':len(metadata),'saved_solver_history_and_grep_byte_identical':True,'original_executed_algorithm_and_trainer_byte_identical':True,'calibration_sha256':calsha,'source_archived_Full_checkpoint_sha256':initial['source_full_checkpoint_sha256'],'new_checkpoint_sha256':train['checkpoint_sha256']},'scope':'One training seed and one specified one-phase schedule; not proof that every tuned joint optimizer fails. Navigation batches update after each stationary antithetic pair, head every12 rollouts; no maturity gate or permanent trunk freeze. No held-out outcomes used in training.'}
 write(target,output)
 hashes={str(p.relative_to(O)):sha(p) for p in sorted(O.rglob('*')) if p.is_file() and p.suffix in ['.py','.json','.csv','.pt','.patch']}
 write(O/'ARTIFACT_HASHES.json',hashes)
 print(json.dumps({'status':'complete','joint':summary,'paired_raw_p':{k:v['raw_two_sided_p'] for k,v in tests.items()},'protected_hashes':8,'report':str(target)}),flush=True)
if __name__=='__main__':main()
