"""Zero-training, zero-rollout audit of saved logs and locked AAS geometry.
Missing descriptors stay missing; position-RMS jerk is not the AAS mean jerk.
"""
import os
for k in ('HF_HUB_OFFLINE','TRANSFORMERS_OFFLINE','OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','PYTHONDONTWRITEBYTECODE'):os.environ[k]='1'
import json,csv,re,hashlib
from pathlib import Path
from collections import Counter
import numpy as np
from core.metrics import load_aas,cosine_aas
O=Path(__file__).resolve().parents[1];G=O.parents[2];R=G.parent
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
def read(p):return json.loads(Path(p).read_text())
def write(p,x):
 with Path(p).open('x') as f:json.dump(x,f,indent=2,sort_keys=True,allow_nan=False);f.write('\n')
def stat(x):
 a=np.asarray(x,float);assert np.isfinite(a).all();return {'mean':float(a.mean()),'SD':float(a.std(ddof=1)) if len(a)>1 else 0.,'n':len(a)}
roots={'GLMA-Full_seed7':G/'results/m3_full/configs/GLMA-Full__hocbf','SFM':G/'results/m3_full/configs/SFM__off','VLM-Social-Nav':G/'results/m3_full/configs/VLM-Social-Nav__off','w/o L_topo':G/'results/m3_full/configs/ablation_no_ltopo','Joint_1stage':G/'results/reviewer_audits/final_joint_ablation_v3/evaluation50'}
manifest=read(G/'assets/eval_manifest.json')['episodes'];expected={(r['seed'],r['prompt_id'],r['scene_id']) for r in manifest};models={};flat=[];hashes={}
for name,folder in roots.items():
 rows=[read(p) for p in sorted((folder/'episodes').glob('*.json'))];assert len(rows)==50 and {(r['seed'],r['prompt_id'],r['scene_id']) for r in rows}==expected
 hashes[name]={str(p.relative_to(G)):sha(p) for p in sorted((folder/'episodes').glob('*.json'))}
 assert not list(folder.rglob('*.npz')) # Main-suite raw trajectories were not archived.
 per={};scene_per={}
 for prompt in [12,13,14]:
  rr=[r for r in rows if r['prompt_id']==prompt];values={'speed_m_s':stat([r['metrics']['mean_speed'] for r in rr]),'height_m':stat([r['metrics']['vertical_clearance'] for r in rr]),'jerk_RMS_m_s3':stat([10*r['metrics']['normalized_jerk'] for r in rr]),'obstacle_clearance_m':None,'AAS_descriptor_mean_jerk_m_s3':None,'AAS':stat([r['metrics']['AAS'] for r in rr])};per[str(prompt)]=values
  for r in rr:flat.append({'method':name,'seed':r['seed'],'prompt_id':prompt,'scene_id':r['scene_id'],'speed_m_s':r['metrics']['mean_speed'],'height_m':r['metrics']['vertical_clearance'],'jerk_RMS_m_s3':10*r['metrics']['normalized_jerk'],'obstacle_clearance_m':'','AAS_descriptor_mean_jerk_m_s3':'','AAS':r['metrics']['AAS']})
 scenes=set.intersection(*[{r['scene_id'] for r in rows if r['prompt_id']==p} for p in [12,13,14]])
 for prompt in [12,13,14]:
  scene_per[str(prompt)]={}
  for field,key,scale in [('speed_m_s','mean_speed',1.),('height_m','vertical_clearance',1.),('jerk_RMS_m_s3','normalized_jerk',10.)]:
   means=[float(np.mean([scale*r['metrics'][key] for r in rows if r['scene_id']==scene and r['prompt_id']==prompt])) for scene in sorted(scenes)]
   scene_per[str(prompt)][field]=float(np.mean(means))
 ranges={f:float(max(per[str(p)][f]['mean'] for p in [12,13,14])-min(per[str(p)][f]['mean'] for p in [12,13,14])) for f in ['speed_m_s','height_m','jerk_RMS_m_s3']};ranges['obstacle_clearance_m']=None
 scene_ranges={f:float(max(scene_per[str(p)][f] for p in [12,13,14])-min(scene_per[str(p)][f] for p in [12,13,14])) for f in ['speed_m_s','height_m','jerk_RMS_m_s3']}
 models[name]={'per_prompt':per,'max_minus_min_of_prompt_means':ranges,'equal_scene_weighted_prompt_means':scene_per,'equal_scene_weighted_ranges':scene_ranges,'common_scenes_all3_prompts':len(scenes),'overall_AAS':stat([r['metrics']['AAS'] for r in rows]),'raw_descriptor_availability':'No behavior array or per-episode mean AAS descriptor in these 50 JSONs; zero NPZ files for this config. Speed and height are present; mean obstacle clearance and AAS mean acceleration-jerk are unavailable.'}
with (O/'physical_descriptors_by_episode.csv').open('x',newline='') as f:w=csv.DictWriter(f,fieldnames=list(flat[0]));w.writeheader();w.writerows(flat)
physical={'status':'partial_missing_archived_fields','models':models,'definition':{'speed_m_s':'Recorded mean_speed, episode mean agent speed.','height_m':'Recorded vertical_clearance, mean ground height; NOT mean obstacle clearance.','jerk_RMS_m_s3':'10 * recorded normalized_jerk: mean across agents of RMS third-position-difference jerk; not the mean acceleration-difference jerk used in the AAS behavior descriptor.','range':'max minus min of the three per-prompt means.','equal_scene':'Each common scene contributes equally, then prompt means compared.'},'limitation':'These are descriptive prompt-conditioned measurements with different evaluation seeds; not identical-state causal language interventions. Missing obstacle clearance/mean AAS jerk are not inferred from h_min or inverted from AAS.','prompt_counts':dict(Counter(r['prompt_id'] for r in manifest)),'source_hashes':hashes}
write(O/'PHYSICAL_MODULATION_AUDIT.json',physical)
cal=G/'results/m36/calibration/aas_calibration.npz';W=load_aas(cal)
with np.load(G/'assets/frozen_embeddings.npz',allow_pickle=False) as f:refs=f['eval_text'][[12,13,14]].copy()
# Normalize exactly the reference vectors used by canonical cosine_aas: preserve
# the native centering/norm computation, then promote for the geometric proof.
centered=refs-W.reference_mean;normalizers=np.linalg.norm(centered,axis=1);assert np.all(normalizers>0);U=centered.astype(np.float64)/normalizers.astype(np.float64)[:,None];ids=np.array([r['prompt_id']-12 for r in manifest]);weighted_ref=U[ids].mean(0);balanced_ref=U.mean(0)
left,sv,right=np.linalg.svd(W.weights.astype(np.float64),full_matrices=False);rank=int((sv>sv[0]*1e-10).sum());basis=left[:,:rank]
bound=lambda x:float(np.linalg.norm(basis@(basis.T@x)))
zero_scores=[cosine_aas(W.behavior_mean[None,:],W,r,zero_norm='zero') for r in refs];assert zero_scores==[0.,0.,0.]
with np.load(cal,allow_pickle=False) as f:B=f['behavior'].copy();labels=f['training_labels'].copy()
constants=[]
for i,b in enumerate(B):
 scores=[cosine_aas(b[None,:],W,r,zero_norm='zero') for r in refs]
 constants.append({'saved_calibration_row':i,'training_label':int(labels[i]),'constant_descriptor_B':b.tolist(),'per_prompt_AAS':dict(zip(['12','13','14'],scores)),'mean_AAS_50_seed_weights':float(np.asarray(scores)[ids].mean()),'mean_AAS_equal_prompt_weights':float(np.mean(scores))})
neutral={'status':'complete_analytical_check_with_archived_descriptor_limit','calibration_sha256':sha(cal),'definition':'AAS(B,p) = cosine(W_eval ((B-behavior_mean)/behavior_scale), eval_text[p]-reference_mean). Constant B still gives prompt-dependent cosine.','descriptor_order':['mean speed m/s','mean height / 3','mean nonnegative obstacle clearance / 5','mean acceleration-difference jerk / 10'],'calibration_center_neutral':{'B':W.behavior_mean.tolist(),'per_prompt_AAS':dict(zip(['12','13','14'],zero_scores)),'mean_AAS':0.,'scope':'Explicit analytical neutral reference equal to the locked calibration center, using the canonical zero-vector convention; not a measured GLMA or Joint mean.'},'constant_behavior_geometry':{'W_rank':rank,'W_column_norms':np.linalg.norm(W.weights,axis=0).tolist(),'weighted_50_seed_mean_score_bounds':[-bound(weighted_ref),bound(weighted_ref)],'equal_3_prompt_mean_score_bounds':[-bound(balanced_ref),bound(balanced_ref)],'proof':'For constant B with nonzero y=W_eval standardized(B), q=y/||y|| lies in col(W). mean AAS=q^T rbar. Extremes are +/-||Proj_col(W) rbar||; B=calibration center yields zero.','scope':'Algebraic bounds over all standardized descriptor vectors, not a physical-policy feasibility guarantee.'},'constant_saved_calibration_descriptors':constants,'empirical_Full_or_Joint_mean_B_available':False,'conclusion':'-0.256 is not a universal neutral baseline. A constant descriptor can score positive or negative; the near -0.256 cluster lies near the rank-2 probe negative envelope for these held-out references. Positive mean AAS alone does not establish physical prompt modulation.','missing_fields':'The requested exact Full/Joint grand-mean B cannot be reconstructed from these JSONs: mean obstacle clearance and mean AAS jerk were not saved. RMS normalized jerk is not substituted.'}
write(O/'NEUTRAL_AAS_AUDIT.json',neutral)
tex=(R/'GLMA_ECML_PKDD_2027.tex').read_text().splitlines();wanted=set()
for i,line in enumerate(tex):
 if any(x in line for x in ['Stress/generalization','Cluttered lab &','Gantry &','Early switch (']):wanted.update(range(max(0,i-1),min(len(tex),i+2)))
 if r'bench/run\_m3.py' in line:wanted.add(i)
source=[{'line':i+1,'text':tex[i]} for i in sorted(wanted)];rows={}
for name in ['Cluttered lab','Gantry','Early switch']:
 line=next(line for line in tex if line.startswith(name));cells=[v.strip() for v in line.split('&')];assert len(cells)==5 and cells[2]=='0';rows[name]={'columns':len(cells),'CR_cell':cells[2]}
cmd=next(line for line in tex if r'bench/run\_m3.py' in line);assert r'{-}{-}workers 4 {-}{-}resume' in cmd
log=(R/'GLMA_ECML_PKDD_2027.log').read_text();hboxes=re.findall(r'Overfull \\hbox \(([\d.]+)pt',log);check={'status':'pass','source_lines':source,'checked_rows':rows,'run_m3_literal_source_spacing':True,'latest_compilation_overfull_hbox_count':len(hboxes),'latest_compilation_overfull_hbox_above_5pt':sum(float(x)>5 for x in hboxes),'tex_modified':False};write(O/'LATEX_TABLE3_CHECK.json',check)
with (O/'LATEX_TABLE3_SOURCE.txt').open('x') as f:
 for row in source:f.write(f"{row['line']}: {row['text']}\n")
print(json.dumps({'physical_ranges':{k:v['max_minus_min_of_prompt_means'] for k,v in models.items()},'neutral_AAS':0.,'constant_score_bounds':neutral['constant_behavior_geometry']['weighted_50_seed_mean_score_bounds'],'constant_calibration_row0_AAS':constants[0]['mean_AAS_50_seed_weights'],'source_check':'pass','missing_fields':['mean obstacle clearance','mean AAS jerk','Full/Joint mean 4D B']}),flush=True)
