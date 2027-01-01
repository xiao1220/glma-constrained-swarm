"""Summarize the predeclared reviewer audits; never updates original results."""
import os
for k in ('HF_HUB_OFFLINE','TRANSFORMERS_OFFLINE','OPENBLAS_NUM_THREADS','OMP_NUM_THREADS'):os.environ[k]='1'
import argparse,csv,hashlib,json,warnings
from pathlib import Path
import numpy as np
from scipy.stats import wilcoxon
from bench.run_m13_early_switch import ROOT,BASE,read,write,summarize,sha
METRICS=('SR','CR','AAS','SCS')
def rows(folder):return [read(p) for p in sorted((folder/'episodes').glob('*.json'))]
def identity(r):return (r['seed'],r['prompt_id'],r['scene_id'])
def compare(left,right):
    a={identity(r):r for r in left};b={identity(r):r for r in right};assert set(a)==set(b) and len(a)==50
    results={};paired=[]
    for metric in METRICS:
        x=np.array([a[k]['metrics'][metric] for k in sorted(a)],float);y=np.array([b[k]['metrics'][metric] for k in sorted(a)],float)
        assert np.isfinite(x).all() and np.isfinite(y).all()
        with warnings.catch_warnings():
            warnings.simplefilter('ignore');p=1. if np.all(x==y) else float(wilcoxon(x,y,alternative='two-sided',zero_method='wilcox',method='auto').pvalue)
        results[metric]={'n':50,'p_two_sided_raw':p,'mean_left_minus_right':float(np.mean(x-y)),'method':'paired Wilcoxon signed-rank, scipy auto, zero_method wilcox; all-zero p=1'}
        for k,v,w in zip(sorted(a),x,y):paired.append({'seed':k[0],'prompt_id':k[1],'scene_id':k[2],'metric':metric,'left':float(v),'right':float(w),'difference':float(v-w)})
    last=0.
    for rank,key in enumerate(sorted(METRICS,key=lambda k:results[k]['p_two_sided_raw'])):
        last=max(last,min(1.,(len(METRICS)-rank)*results[key]['p_two_sided_raw']));results[key]['p_Holm_four_endpoints']=last
    return results,paired

def main(out):
    full=rows(BASE/'configs/GLMA-Full__hocbf');projected=rows(out/'B_projected_seed7/evaluation50');without=rows(out/'B_without_projection_seed7/evaluation50');assert len(full)==len(projected)==len(without)==50
    comparisons={}
    for name,l,r in [('without_vs_archived_Full',without,full),('without_vs_matched_projected',without,projected),('matched_projected_vs_archived_Full',projected,full)]:
        comparisons[name],paired=compare(l,r)
        with (out/(name+'.csv')).open('x',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(paired[0]));w.writeheader();w.writerows(paired)
    initial=read(out/'INITIAL_INTEGRITY.json');repository=ROOT.parent
    assert all(sha(repository/n)==h for n,h in initial['manuscript'].items())
    assert all(sha(ROOT/n)==h for n,h in initial['protected'].items())
    now={str(p.relative_to(ROOT)):[p.stat().st_size,p.stat().st_mtime_ns] for d in ['results/m3_full','results/m333','results/m12_hcl2026'] for p in (ROOT/d).rglob('*') if p.is_file()}
    assert now==initial['old_results_metadata']
    scales=read(out/'LATENT_SCALE_AUDIT.json');default=scales['default_beta1_d32']['mean_raw_norm']
    for d in scales.values():
        if d.get('available'):d['mean_raw_norm_ratio_to_default']=d['mean_raw_norm']/default
    interface=read(out/'INTERFACE_AUDIT.json');switch=read(out/'A_RESULT.json');switchrows=rows(out/'A_early_switch');switchcompare,_=compare(switchrows,full)
    result={'status':'complete','artifact_root':str(out.relative_to(ROOT)),'margin_interface':{'input':interface['margin_input'],'initial_code_file_line':'core/hocbf_qp.py:241-242','proposal_code_file_line':'core/hocbf_qp.py:256-257','policy_normalization_file_line':'models/glma_policy.py:42-47','LayerNorm_in_margin_path':False,'std_diagnostic':interface['empirical_std_diagnostic']},'early_switch':switch,'projection_ablation':{'projection_code_file_line':'train/train_ppo.py:287-291; callback at 299','archived_Full':summarize(full),'matched_projected':read(out/'B_projected_seed7/RESULT.json'),'without_projection':read(out/'B_without_projection_seed7/RESULT.json'),'paired_tests':comparisons,'design':'Both new arms share the actual frozen Stage1 trunk, neutral head, seed-7 Stage2 initialization, original 190-active-episode schedule and original PPO updater. Only the head projection callback differs. Original boundary RNG was unavailable, so comparisons to the archived Full additionally include a new matched projected control.','inference_scope':'One frozen trunk and one new Stage2 seed. Fifty paired evaluation seeds do not represent fifty training seeds. Raw p-values requested; separate four-endpoint Holm corrections also saved, without modifying the original 279-test family.'},'latent_scale':scales,'switch_vs_archived':switchcompare,'integrity':{'manuscript_tex_pdf_and_supplement_unchanged':True,'protected_files_unchanged':8,'old_result_files_unchanged':len(now),'calibration_sha256':initial['protected']['results/m36/calibration/aas_calibration.npz']},'important_boundaries':['Early-switch safety is rejection-only: no accepted online switch was demonstrated.','The default API also requires an explicit continuation-feasibility certificate if earlier guard checks pass; none was fabricated for this experiment.','Latent-scale measurements are descriptive and do not isolate a causal scale effect.']}
    write(out/'FINAL_REVIEWER_AUDIT.json',result)
    files={str(p.relative_to(out)):sha(p) for p in out.rglob('*') if p.is_file() and p.suffix in ['.json','.csv','.py','.pt']};write(out/'ARTIFACT_HASHES.json',files)
    compact={'status':'complete','projection':{a:result['projection_ablation'][a]['evaluation'] for a in ['matched_projected','without_projection']},'p':comparisons,'integrity':result['integrity']};print(json.dumps(compact,sort_keys=True))
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,required=True);main(p.parse_args().output)
