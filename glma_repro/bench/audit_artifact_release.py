from pathlib import Path
import json,re,hashlib,zipfile
R=Path(__file__).resolve().parents[2];G=R/'glma_repro';D=json.loads((G/'results/m12_hcl2026/M12B_MERGED_STATS.json').read_text());S=D['statistics'];T={(t['comparison'],t['metric']):t for t in D['tests']};s=(R/'GLMA_ECML_PKDD_2027.tex').read_text();sup=(R/'GLMA_ECML_PKDD_2027_supp.tex').read_text()
assert D['M_new']==279 and D['existing_marker_changes']==[]
errors=[];checked=0

def check(key,metric,cell,sd=True,marker=True):
 global checked
 d=S[key][metric];m=re.search(r'(-?[\d.]+)\\pm([\d.]+)',cell)
 if sd:
  if not m or m.group(1)!=f"{d['mean']:.3f}" or m.group(2)!=f"{d['std']:.3f}":errors.append((key,metric,'numeric',cell))
 if marker:
  t=T.get((key,metric));expected='' if t is None or t['p_holm']>=.05 else ('dagger' if t['direction']*t['mean_GLMA_minus_other']>0 else 'ddagger')
  m=re.search(r'\\(ddagger|dagger)',cell);actual=m.group(1) if m else ''
  if actual!=expected:errors.append((key,metric,'marker',actual,expected))
 checked+=1
blocks=re.findall(r'\\begin\{table\}.*?\\end\{table\}',s,re.S)
order=['GLMA-Full__hocbf','MAPPO__off','PPO+CBF__hocbf','VLM-Social-Nav__off','HCL__off','HCL+CBF__hocbf','HEIGHT__off','ORCA__off','SFM__off','APF__off']
rows=[l for l in blocks[0].splitlines() if '&' in l and '\\pm' in l];assert len(rows)==10
for key,line in zip(order,rows):
 for metric,cell in zip(['SR','CR','AAS','SCS'],line.split('&')[1:5]):check(key,metric,cell)
abl=['ablation_no_llm','ablation_no_ltopo','ablation_mlp','ablation_no_shield','modality_text','modality_text_visual','modality_text_acoustic','data_0.05','data_0.2','data_0.5']
rows=[l for l in blocks[1].splitlines() if '&' in l and '\\pm' in l];assert len(rows)==10
for key,line in zip(abl,rows):
 for metric,cell in zip(['SR','CR','AAS','SCS'],line.split('&')[1:5]):check(key,metric,cell)
core=checked
for key,label in [('beta_0.5',r'$\beta=0.5$'),('beta_2.0',r'$\beta=2.0$'),('latent_8',r'$d=8$'),('latent_16',r'$d=16$'),('latent_64',r'$d=64$')]:
 line=next(l for l in blocks[2].splitlines() if l.startswith(label+' &'));cells=line.split('&')
 check(key,'SR',cells[1]);check(key,'AAS',cells[2]);i=S[key]['interpolation'];assert f"{i['interp_sweep_rho']:.3f}/{i['interp_sweep_speed_span']:.4f}" in cells[3]
sens_count=checked-core
stress=[('stress_density0.1_speed1.0','Density 0.1'),('stress_density0.3_speed1.0','Density 0.3'),('stress_density0.5_speed1.0','Density 0.5'),('cluttered_lab','Cluttered lab'),('nonconvex_gantry','Gantry'),('acoustic_awgn_minus10',r'Acoustic $-10$\,dB'),('lag_0.5s',r'Perception lag 0.5\,s'),('heldout_hybrids_12','Twelve hybrids'),('contradictory_prompts','Contradictory prompts')]
for key,label in stress:
 cells=next(l for l in blocks[2].splitlines() if l.startswith(label+' &')).split('&');check(key,'SR',cells[1]);check(key,'AAS',cells[3]);assert cells[2].strip()=='0' and S[key]['CR']['mean']==0
# Every efficiency and latency cell comes directly from the packaged audits.
E=json.loads((G/'results/m3_full/M5_EFFICIENCY_AUDIT.json').read_text())
for key,line in zip(order,[l for l in blocks[0].splitlines() if '&' in l and '\\pm' in l]):
 cell=line.split('&')[5]
 step=S[key]['step_latency_ms']['mean'];qp=S[key]['qp_latency_ms']['mean']
 assert f'{step:.3f}/'+('--' if qp is None else f'{qp:.3f}') in cell,(key,cell)
for label,key,method in [('GLMA-Full','GLMA-Full__hocbf','GLMA-Full'),('MLP','ablation_mlp','MLP'),('w/o $\\mathcal{L}_{\\mathrm{topo}}$','ablation_no_ltopo','w/o L_topo')]:
 line=next(l for l in blocks[2].splitlines() if l.startswith(label+' &'));cells=line.split('&')
 # Topology ablation has an equivalent entry under its stored display name.
 m=E['methods'].get(method)
 if m is None:m=next(v for v in E['methods'].values() if v.get('config')==key)
 a=m['parameters'];assert f"{a['stage1_trainable_parameters']:,}/{a['stage2_trainable_head_parameters']}" in cells[1]
 assert f"{m['training_wall_seconds']:.3f}" in cells[2]
 assert f"{m['step_latency_ms']['mean']:.3f}/{m['qp_latency_ms']['mean']:.3f}" in cells[3]
for key,label in stress[:3]:
 line=next(l for l in blocks[2].splitlines() if l.startswith(label+' &'))
 assert str(S[key]['QP_total'])+' QP stops' in line
main_checked=checked
# Supplement's path-labelled metric rows use the same config identifiers.
for block in re.findall(r'\\begin\{table\}.*?\\end\{table\}',sup,re.S):
 for line in block.splitlines():
  name=re.match(r'\\path\{([^}]+)\}\s*&',line)
  if not name:continue
  key=name.group(1);cells=line.split('&')
  if key not in S:continue
  if len(cells)>=5 and all('\\pm' in x for x in cells[1:5]):
   for metric,cell in zip(['SR','CR','AAS','SCS'],cells[1:5]):check(key,metric,cell)
  elif 'Actor inference ms' in block:check(key,'inference_latency_ms',cells[1],marker=False)
assert not errors,errors
for n in ['54 configurations','21 training jobs','5,750 episodes','279 available'] :assert n in s,n
for stale in ['51 configurations','5,600','253 available','0.5239','7.03\\times','4.49\\times','7.02\\times','398 collision','96 QP-failure','1,301 tracking']:
 assert stale not in s and stale not in sup,stale
assert '448 collision episodes, 180 QP-failure episodes and 2,038 tracking violations' in s
assert '164,522' in s and '164,522' in sup and '320-episode' in s
for k in ['HCL__off','HCL__hocbf','HCL+CBF__hocbf']:assert r'\path{'+k+'}' in sup

# Re-check every saved episode hash; metadata redaction never changes episode bytes.
import numpy as np
from scipy.stats import wilcoxon
import warnings,math
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
for path,value in D['input_episode_sha256'].items():assert sha(G/path)==value,path
assert len(D['input_episode_sha256'])==D['integrity']['evaluation_episodes']
A=json.loads((G/'results/m3_full/M4A_AUDIT_REPORT.json').read_text())
names=['train/train_ppo.py','models/glma_policy.py','env/swarm_env.py','bench/run_m39_pilot.py','bench/run_m3.py','core/dynamics.py','core/hocbf_qp.py','results/m36/calibration/aas_calibration.npz']
assert all(sha(G/n)==A['protected_hashes'][n] for n in names)
assert sha(G/'bench/run_m12_hcl2026.py')==D['hcl_source']['script_sha256']
plan=json.loads((G/'results/m3_full/plan.json').read_text());rows={}
for key in S:
 folder=G/('results/m12_hcl2026' if key in ['HCL__off','HCL__hocbf','HCL+CBF__hocbf'] else 'results/m3_full')/'configs'/key/'episodes'
 rows[key]=[json.loads(p.read_text()) for p in sorted(folder.glob('*.json'))]
 assert len(rows[key])==S[key]['episode_count']
 for metric in ['SR','CR','AAS','SCS','step_latency_ms','qp_latency_ms','inference_latency_ms']:
  z={}
  for row in rows[key]:
   v=row['metrics'].get(metric)
   if v is not None:z.setdefault(row['seed'],[]).append(v)
  means=np.array([np.mean(z[k]) for k in sorted(z)])
  if len(means):
   assert np.isclose(means.mean(),S[key][metric]['mean'],rtol=1e-13,atol=1e-14),(key,metric)
   assert np.isclose(means.std(ddof=1),S[key][metric]['std'],rtol=1e-13,atol=1e-14),(key,metric)
identity=lambda r:(r['seed'],r['prompt_id'],r['scene_id'])
base={identity(r):r for r in rows['GLMA-Full__hocbf']};retests=[]
for t in D['tests']:
 other={identity(r):r for r in rows[t['comparison']]};assert set(other)==set(base)
 pairs=[(base[k]['metrics'].get(t['metric']),other[k]['metrics'].get(t['metric'])) for k in sorted(base)]
 pairs=[(a,b) for a,b in pairs if a is not None and b is not None]
 a,b=np.array(pairs).T
 with warnings.catch_warnings():
  warnings.simplefilter('ignore');v=1. if np.all(a==b) else float(wilcoxon(a,b,alternative='two-sided',zero_method='wilcox',method='auto').pvalue)
 assert np.isclose(v,t['p_raw'],rtol=1e-12,atol=0)
 retests.append(v)
last=0.
for rank,i in enumerate(sorted(range(len(retests)),key=lambda i:retests[i])):
 last=max(last,min(1.,(len(retests)-rank)*retests[i]));assert np.isclose(last,D['tests'][i]['p_holm'],rtol=1e-12,atol=0)
agg={'configs_with_events':sum(bool(S[k]['collisions_total'] or S[k]['QP_total'] or S[k]['Track_total']) for k in S),'collision_episodes':sum(S[k]['collisions_total'] for k in S),'qp_failure_episodes':sum(S[k]['QP_total'] for k in S),'tracking_violations':sum(S[k]['Track_total'] for k in S)}
assert agg==D['aggregate_safety']
assert f"{D['integrity']['configs']} configurations" in s and f"{D['integrity']['training_jobs']} training jobs" in s and f"{D['integrity']['evaluation_episodes']:,} episodes" in s and f"{D['M_new']} available" in s
result={'table_1_2_mean_SD_and_marker_cells':core,'table_3_sensitivity_cells':sens_count,'table_3_stress_mean_SD_cells':18,'table_3_efficiency_cells':9,'table_1_latency_cells':len(order),'supplement_checked_cells':checked-main_checked,'episode_hashes_verified':len(D['input_episode_sha256']),'statistics_and_global_Holm_tests_verified':len(retests),'all_marker_or_number_mismatches':errors,'protected_hash_matches':len(names),'hcl_runner_hash_match':True,'scope':'Displayed Tables 1-3 audited numerically; no claim of independently proving every scientific interpretation.'}
print(json.dumps(result,sort_keys=True))
