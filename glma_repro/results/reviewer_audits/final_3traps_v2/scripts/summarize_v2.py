"""Three Stage2 seed summaries, guard diagnostics and modality audit; no paper edits."""
import os
for k in ('HF_HUB_OFFLINE','TRANSFORMERS_OFFLINE','OPENBLAS_NUM_THREADS','OMP_NUM_THREADS'):os.environ[k]='1'
import csv,json,warnings
from pathlib import Path
import numpy as np
from scipy.stats import wilcoxon
from bench.run_m13_early_switch import ROOT,read,write,sha
OUT=Path(__file__).resolve().parents[1];OLD=ROOT/'results/reviewer_audits/interface_switch_projection_20261229_104424'

def stats(a):
    x=np.asarray(a,float);assert np.isfinite(x).all();return {'n':len(x),'mean':float(x.mean()),'SD':float(x.std(ddof=1))}
def pvalue(a,b):
    a=np.asarray(a,float);b=np.asarray(b,float)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore');return 1. if np.all(a==b) else float(wilcoxon(a,b,alternative='two-sided',zero_method='wilcox',method='auto').pvalue)
def records(folder):return [read(p) for p in sorted((folder/'evaluation50/episodes').glob('*.json'))]
def identity(r):return (r['seed'],r['prompt_id'],r['scene_id'])

def main():
    required=[OUT/f'B_{arm}_seed{seed}'/'RESULT.json' for seed in [11,19] for arm in ['projected','without_projection']]+[OUT/'TRAP2A_replay/proposals.csv',OUT/'TRAP2B_low_perturbation/proposals.csv',OUT/'TRAP3_MODALITY_AUDIT.json']
    assert all(p.exists() for p in required),'Experiments are not all complete.'
    per={};flat=[];all_rows={};paired_diffs=[]
    for seed in [7,11,19]:
        location=OLD if seed==7 else OUT;per[str(seed)]={};all_rows[seed]={}
        for label,arm in [('with_projection','projected'),('without_projection','without_projection')]:
            folder=location/f'B_{arm}_seed{seed}';d=read(folder/'RESULT.json');rows=records(folder);assert len(rows)==50 and {r['seed'] for r in rows}==set(range(42000,42050));all_rows[seed][label]=rows
            per[str(seed)][label]={'SR':stats([r['metrics']['SR'] for r in rows]),'CR':stats([r['metrics']['CR'] for r in rows]),'AAS':stats([r['metrics']['AAS'] for r in rows]),'null_space_Frobenius_norm':d['training']['head_null_space_Frobenius_norm'],'QP_terminations':sum(r['metrics']['shield_failure'] for r in rows),'tracking_violations':sum(r['metrics']['tracking_bound_violations'] for r in rows),'checkpoint_sha256':d['training']['checkpoint_sha256'],'frozen_nonhead_tensors_verified':d['training']['frozen_nonhead_tensors_verified'],'new_Stage2_episodes':d['training']['new_training_episodes'],'source_result_sha256':sha(folder/'RESULT.json')}
            flat.append({'Stage2_seed':seed,'arm':label,**{m+'_mean':per[str(seed)][label][m]['mean'] for m in ['SR','CR','AAS']},**{m+'_SD50':per[str(seed)][label][m]['SD'] for m in ['SR','CR','AAS']},'null_space_Frobenius_norm':per[str(seed)][label]['null_space_Frobenius_norm']})
        a={identity(r):r for r in all_rows[seed]['with_projection']};b={identity(r):r for r in all_rows[seed]['without_projection']};assert set(a)==set(b)
        tests={}
        for m in ['SR','CR','AAS','SCS']:
            x=[a[k]['metrics'][m] for k in sorted(a)];y=[b[k]['metrics'][m] for k in sorted(a)];tests[m]={'n_pairs':50,'p_two_sided_paired_Wilcoxon_raw':pvalue(x,y),'mean_projected_minus_without':float(np.mean(np.asarray(x)-y))}
        per[str(seed)]['paired_tests']=tests;paired_diffs.append(tests['AAS']['mean_projected_minus_without'])
    aggregate={}
    for label in ['with_projection','without_projection']:
        a={m:stats([per[str(seed)][label][m]['mean'] for seed in [7,11,19]]) for m in ['SR','CR','AAS']};a['null_space_Frobenius_norm']=stats([per[str(seed)][label]['null_space_Frobenius_norm'] for seed in [7,11,19]]);a['pooled_150_AAS_descriptive_only']=stats([r['metrics']['AAS'] for seed in [7,11,19] for r in all_rows[seed][label]]);a['aggregation_unit']='Three Stage2 training-seed means; SD across those three means, not 150 independent training observations.';aggregate[label]=a
    seed_effect={'AAS_projected_minus_without':stats(paired_diffs),'p_two_sided_paired_Wilcoxon_training_seed_level':pvalue([per[str(seed)]['with_projection']['AAS']['mean'] for seed in [7,11,19]],[per[str(seed)]['without_projection']['AAS']['mean'] for seed in [7,11,19]]),'n_training_seed_pairs':3,'scope':'Exploratory n=3 seed-level test; do not pool repeated evaluation seeds as independent training replicates.'}
    with (OUT/'trap1_per_seed.csv').open('x',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(flat[0]));w.writeheader();w.writerows(flat)
    a=read(OUT/'TRAP2A_replay/SUMMARY.json');b=read(OUT/'TRAP2B_low_perturbation/SUMMARY.json');m=read(OUT/'TRAP3_MODALITY_AUDIT.json')
    ar={read(p)['seed']:read(p) for p in (OUT/'TRAP2A_replay/episodes').glob('*.json')};br={read(p)['seed']:read(p) for p in (OUT/'TRAP2B_low_perturbation/episodes').glob('*.json')};assert set(ar)==set(br)==set(range(42000,42050));assert all(abs(ar[s]['proposal']['min_h_obs']-br[s]['proposal']['min_h_obs'])<1e-12 for s in ar)
    before=read(OUT/'INITIAL_INTEGRITY.json');assert all(sha(ROOT.parent/n)==v for n,v in before['manuscript'].items());assert all(sha(ROOT/n)==v for n,v in before['protected'].items())
    meta={str(p.relative_to(ROOT)):[p.stat().st_size,p.stat().st_mtime_ns] for d in ['results/m3_full','results/m333','results/m12_hcl2026','results/reviewer_audits/interface_switch_projection_20261229_104424'] for p in (ROOT/d).rglob('*') if p.is_file()};assert meta==before['archived_metadata']
    output={'status':'complete','Trap1':{'per_Stage2_seed':per,'aggregate_across_three_Stage2_seeds':aggregate,'training_seed_level_comparison':seed_effect,'source_trunk':'results/m3_full/training/GLMA-Full__hocbf/checkpoint.pt','protocol':'Same initial frozen state as prior seed7; neutral semantic head; original 190 Stage2 episodes and PPO objective/schedules. Stage1 seed7 reused. New Stage2 seeds11/19 govern Torch/NumPy and training environment RNG. Original production source unchanged.','seed7_reference':'Matched projected control from FINAL_REVIEWER_AUDIT.json, not archived Full AAS0.234. No seed7 retraining.','comparison_method':'Two-sided scipy Wilcoxon signed-rank, auto, zero_method=wilcox; all-zero differences p=1. Per-seed tests pair seed/prompt/scene. No modification to the original 279-test family.'},'Trap2':{'PartA':a,'PartB':b,'same_pretrigger_obstacle_h_verified_all50':True,'non_vacuous_acceptance_demonstrated':bool(b['accepted']>0 and b['nonzero_perturbations']>0),'acceptance_scope':'Guard safety equations unchanged. Default continuation certificate is None, so no accepted learned-flight continuation is certified or fabricated. Rejected candidate-QP calls can mutate solver history; the measured count is reported.'},'Trap3':m,'integrity':{'manuscript_tex_pdf_bibliography_supplement_unchanged':True,'protected_code_calibration_hash_matches':8,'old_result_files_unchanged':len(meta),'old_audit_sha256':before['source_audit_sha256'],'all_new_outputs_under':str(OUT.relative_to(ROOT))}}
    write(OUT/'FINAL_REVIEWER_AUDIT_V2.json',output)
    files={str(p.relative_to(OUT)):sha(p) for p in OUT.rglob('*') if p.is_file() and p.suffix in ['.py','.pt','.csv','.json']};write(OUT/'ARTIFACT_HASHES.json',files)
    print(json.dumps({'status':'complete','per_seed':per,'aggregate':aggregate,'training_level':seed_effect,'guard_partB':b,'integrity':output['integrity']},sort_keys=True))
if __name__=='__main__':main()
