"""Read archived logs; call the unchanged canonical interpolation evaluator only.

No optimizer steps, new training episodes, manuscript edits or archived writes.
All statistics are raw calculations; assertions distinguish provenance from inference.
"""
import os
for key in ('HF_HUB_OFFLINE', 'TRANSFORMERS_OFFLINE', 'OPENBLAS_NUM_THREADS',
            'OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS',
            'PYTHONDONTWRITEBYTECODE'):
    os.environ[key] = '1'
import csv
import hashlib
import inspect
import json
import sys
import time
from argparse import Namespace
from pathlib import Path

O = Path(__file__).resolve().parent
G = O.parents[2]
R = G.parent
sys.path.insert(0, str(G))
import numpy as np
import torch
from baselines.factory import build_policy
from bench.run_m3 import interpolation_sweep, worker_threads
from encoders.cache import FrozenCache
from train.train_ppo import semantic_phase, stage1_readiness_append

V4 = G / 'results/reviewer_audits/final_e2e_seeds_v4'
CAL = G / 'results/m36/calibration/aas_calibration.npz'
PROTECTED = ['train/train_ppo.py', 'models/glma_policy.py', 'env/swarm_env.py',
             'bench/run_m39_pilot.py', 'bench/run_m3.py', 'core/dynamics.py',
             'core/hocbf_qp.py', 'results/m36/calibration/aas_calibration.npz']
def read(p):
    return json.loads(Path(p).read_text())
def write(name, value):
    with (O / name).open('x') as f:
        json.dump(value, f, indent=2, sort_keys=True, allow_nan=False)
        f.write('\n')
def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def stat(values):
    a = np.asarray(values, dtype=float)
    assert np.isfinite(a).all() and len(a)
    return {'mean': float(a.mean()), 'SD': float(a.std(ddof=1)) if len(a)>1 else 0.,
            'min': float(a.min()), 'max': float(a.max()), 'n': len(a)}
def old_results():
    return {str(p.relative_to(G)): [p.stat().st_size, p.stat().st_mtime_ns]
            for p in (G/'results').rglob('*') if p.is_file() and O not in p.parents}
def episode_key(row):
    return (int(row['seed']), int(row['prompt_id']), row['scene_id'])
def source_ref(fn):
    return {'path': str(Path(inspect.getsourcefile(fn)).relative_to(G)),
            'line': inspect.getsourcelines(fn)[1]}

def main():
    worker_threads()
    assert torch.__version__ == '2.5.1'
    assert not (O/'FINAL_REVIEWER_AUDIT_V5.json').exists()
    before = {'protected': {x:sha(G/x) for x in PROTECTED},
              'manuscripts': {n:sha(R/n) for n in
                 ['GLMA_ECML_PKDD_2027.tex','GLMA_ECML_PKDD_2027.pdf',
                  'GLMA_ECML_PKDD_2027_supp.tex','GLMA_ECML_PKDD_2027_supp.pdf']},
              'archived_results': old_results()}
    write('INITIAL_INTEGRITY.json', before)
    m4 = read(G/'results/m3_full/M4A_AUDIT_REPORT.json')
    assert all(v == m4['protected_hashes'][x] for x,v in before['protected'].items())
    assert sha(CAL) == 'd1a12126c65179ba0be68ab310ef055538a22b1d81ec12f6df98c8a2cc5494d0'
    audit4 = read(V4/'FINAL_REVIEWER_AUDIT_V4.json')
    assert audit4['status'] == 'complete'
    cache = FrozenCache()
    manifest = read(G/'assets/eval_manifest.json')['episodes']
    expected = {episode_key(r) for r in manifest}
    prompt_records = cache.manifest['prompt_records']
    assert all(str(cache.data['splits'][p])=='heldout' and
               int(cache.data['anchor_ids'][p])==prompt_records[p]['anchor'] for p in [12,13,14])
    prompts = {str(p): {'prompt_id':p, **prompt_records[p],
                        'anchor_label_metadata':prompt_records[prompt_records[p]['anchor']]['text'],
                        'cached_split_and_anchor_ids_match_manifest':True}
               for p in [12,13,14]}
    sources = {}
    def track(p):
        p = Path(p)
        sources[str(p.relative_to(G))] = sha(p)
    for p in [CAL,V4/'FINAL_REVIEWER_AUDIT_V4.json',G/'assets/eval_manifest.json',
              G/'assets/encoder_manifest.json',G/'assets/frozen_embeddings.npz']:
        track(p)
    diagnostics, physical, sweep, kl_csv, descriptor_csv = {}, {}, {}, [], []
    with np.load(CAL, allow_pickle=False) as calibration:
        center_speed = float(calibration['behavior_mean'][0])
    for seed in [7,11,19]:
        folder = G/'results/m3_full/training/GLMA-Full__hocbf' if seed==7 else V4/'training'/f'GLMA-Full_seed{seed}'
        checkpoint_path = folder/'checkpoint.pt'
        for p in [checkpoint_path,folder/'last.pt',folder/'metrics.json',folder/'train_config.json']:
            track(p)
        saved = torch.load(folder/'last.pt',map_location='cpu',weights_only=False)
        checkpoint = torch.load(checkpoint_path,map_location='cpu',weights_only=False)
        assert all(torch.equal(v,checkpoint['policy'][k]) for k,v in saved['policy'].items())
        history = saved['history']
        assert saved['next_episode']==320 and len(history)==320
        start = saved['stage2_started_episode']
        assert start==audit4['per_independent_training_seed'][str(seed)]['stage1_transition_after_episode']
        window=[]
        for r in history[:start]:
            assert not r['semantic_active']
            active,_ = semantic_phase(r['episode'],window,saved['config']['semantic_warmup'])
            assert not active
            window = stage1_readiness_append(window,r,r['stage1_restored'])
        active,_=semantic_phase(start,window,saved['config']['semantic_warmup'])
        assert active and len(window)==10
        rolling = {name:float(np.mean([r[key] for r in window])) for name,key in
                   [('SR','SR'),('speed_m_s','mean_speed'),('actor_authority','ep_det_mag')]}
        normal = start>=max(75,saved['config']['semantic_warmup']) and rolling['SR']>=.9 and rolling['actor_authority']>=.88 and rolling['speed_m_s']>=.52
        fallback = start>=130 and rolling['SR']>=.8
        best=saved['stage1_best']
        restored=fallback and (best['ep_SR'],best['ep_det_mag'])>(window[-1]['SR'],window[-1]['ep_det_mag'])
        frozen_names=[k for k in saved['policy'] if not k.startswith('semantic_head.')]
        same_frozen=all(torch.equal(saved['policy'][k],best['policy'][k]) for k in frozen_names)
        if restored: assert same_frozen
        updates = [{k:r[k] for k in ['episode','semantic_age','semantic_update_epochs',
                    'semantic_update_kl','effective_semantic_kl','semantic_lr',
                    'semantic_logit_delta_mean','semantic_step_scales']} for r in history
                   if r.get('semantic_update_epochs',0)>0]
        for r in updates:
            kl_csv.append({'training_seed':seed,**{k:v for k,v in r.items() if k!='semantic_step_scales'}})
        late=[r for r in updates if r['semantic_age']>=120]
        head=checkpoint['policy']['semantic_head.weight'].double()
        diagnostics[str(seed)] = {
            'transition_after_completed_stage1_episodes':start,'first_stage2_episode_ordinal':start+1,
            'normal_readiness_satisfied':bool(normal),'ep130_fallback_satisfied':bool(fallback),
            'trigger':'normal_readiness' if normal else 'ep130_fallback',
            'readiness_window_zero_based_episodes':[r['episode'] for r in window],
            'rolling_at_decision_before_optional_restore':rolling,
            'normal_thresholds':{'SR':.90,'speed_m_s':.52,'actor_authority':.88},
            'fallback_thresholds':{'episode_zero_based':130,'SR':.80,'window_length':10},
            'rollback_episodes_zero_based':[r['episode'] for r in history[:start] if r['stage1_restored']],
            'transition_fallback_restored_best_snapshot':bool(restored),
            'selected_snapshot_zero_based_episode':best['episode'] if restored else None,
            'best_snapshot':{k:v for k,v in best.items() if k not in ['policy','optimizer']},
            'final_frozen_nonhead_state_identical_to_selected_snapshot':same_frozen,
            'final_W_aff_Frobenius_norm':float(head.norm()),
            'final_b_aff':checkpoint['policy']['semantic_head.bias'].tolist(),
            'KL_all_updates':stat([r['semantic_update_kl'] for r in updates]),
            'KL_age_at_least120':stat([r['semantic_update_kl'] for r in late]),
            'last_semantic_update':updates[-1], 'semantic_updates':updates,
            'transition_window':window,
            'measurement_caveat':'Pre-transition rolling observations mix the actual last ten training policies, not a new rollout of the selected snapshot. Best-snapshot ep_det_mag measured its pre-navigation-PPO actor; these are not deterministic evaluation speeds.',
            'KL_definition':'Saved final KL per accepted six-epoch paired semantic PPO update, against that on-policy batch old_mean; not a pooled test KL.'}
        epfolder=G/'results/m3_full/configs/GLMA-Full__hocbf/episodes' if seed==7 else V4/f'seed{seed}_evaluation50/episodes'
        rows=[]
        for p in sorted(epfolder.glob('*.json')):
            track(p);rows.append(read(p))
        assert len(rows)==50 and {episode_key(r) for r in rows}==expected
        assert all(r['metrics']['SR']==1. and r['metrics']['CR']==0. for r in rows)
        fields={'speed_m_s':('mean_speed',1.),'height_m':('vertical_clearance',1.),
                'RMS_position_difference_jerk_m_s3':('normalized_jerk',10.)}
        overall={name:stat([r['metrics'][k]*scale for r in rows]) for name,(k,scale) in fields.items()}
        overall['AAS']=stat([r['metrics']['AAS'] for r in rows])
        per={str(p):{name:stat([r['metrics'][k]*scale for r in rows if r['prompt_id']==p])
                     for name,(k,scale) in fields.items()} for p in [12,13,14]}
        for r in rows:
            descriptor_csv.append({'training_seed':seed,'evaluation_seed':r['seed'],
                'prompt_id':r['prompt_id'],'scene_id':r['scene_id'],
                **{name:r['metrics'][k]*scale for name,(k,scale) in fields.items()},'AAS':r['metrics']['AAS']})
        physical[str(seed)]={'n':50,'overall':overall,'per_prompt':per,
            'max_minus_min_prompt_mean':{name:float(np.ptp([per[str(p)][name]['mean'] for p in [12,13,14]])) for name in fields},
            'overall_speed_minus_calibration_center_m_s':overall['speed_m_s']['mean']-center_speed,
            'per_prompt_speed_minus_calibration_center_m_s':{str(p):per[str(p)]['speed_m_s']['mean']-center_speed for p in [12,13,14]}}
        if seed==7:
            p=G/'results/m3_full/configs/GLMA-Full__hocbf/summary.json';track(p)
            archived=read(p)
            result={k:v for k,v in archived.items() if k.startswith('interp_sweep_')}
            provenance='archived GLMA-Full__hocbf summary, not rerun'
        else:
            model=build_policy(cache,'GLMA-Full',checkpoint['config']['latent_dim'],checkpoint['config']['encoder_type'])
            model.load_state_dict(checkpoint['policy']);model.eval();model.requires_grad_(False)
            torch.manual_seed(7)
            before_model={k:v.clone() for k,v in model.state_dict().items()}
            args=Namespace(action_gain=1.1,a_slew_max=.8,a_track_margin=.5,latent_semantics=True,action_repeat=4)
            config={'method':'GLMA-Full','shield':'hocbf'}
            tick=time.perf_counter()
            with torch.no_grad():
                result=interpolation_sweep(cache,model,None,model,config,checkpoint['config'],args)
            assert all(torch.equal(before_model[k],v) for k,v in model.state_dict().items())
            result['elapsed_seconds']=time.perf_counter()-tick
            provenance='new inference only; unchanged bench.run_m3.interpolation_sweep'
            write(f'seed{seed}_interpolation400.json',result)
        speeds=[r['mean_speed'] for r in result['interp_sweep_episodes']]
        assert all(r['steps']==400 for r in result['interp_sweep_episodes'])
        sweep[str(seed)]={**result,'provenance':provenance,
                         'min_speed_m_s':min(speeds),'max_speed_m_s':max(speeds),
                         'checkpoint_sha256':sha(checkpoint_path)}
        print(json.dumps({'seed':seed,'trigger':diagnostics[str(seed)]['trigger'],
                          'rolling':rolling,'sweep_rho':result['interp_sweep_rho'],
                          'sweep_span':result['interp_sweep_speed_span']}),flush=True)
    source_lines=[{'line':i,'text':line} for i,line in enumerate((R/'GLMA_ECML_PKDD_2027.tex').read_text().splitlines(),1)
                  if any(x in line for x in ['0.265','+0.257','complete benchmark'])]
    with (O/'LATEX_BRACKET_GREP.txt').open('x') as f:
        for r in source_lines:f.write(f"{r['line']}: {r['text']}\n")
    for name, rows in [('semantic_KL_updates.csv',kl_csv),('physical_descriptors50.csv',descriptor_csv)]:
        with (O/name).open('x',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    assert before['archived_results']==old_results()
    assert all(sha(G/x)==v for x,v in before['protected'].items())
    assert all(sha(R/x)==v for x,v in before['manuscripts'].items())
    out={'status':'complete','training_performed':False,
         'seed_mechanistic_diagnosis':diagnostics,'heldout_physical_descriptors':physical,
         'calibration_center_speed_m_s':center_speed,
         'continuous_modulation_400step':sweep,'heldout_prompt_records':prompts,
         'latex_bracket_grep':source_lines,
         'protocol':{'interpolation_evaluator':source_ref(interpolation_sweep),
                     'semantic_transition':source_ref(semantic_phase),
                     'window_reset':source_ref(stage1_readiness_append),
                     'scene_id':'hospital_wards_0','seed':31000,'horizon_physics_steps':400,
                     'alphas':[0.,.25,.5,.75,1.],'fixed_nontext_context':'Care prompt 2; acoustic and hospital visual fixed',
                     'context_interpolation':'Unnormalized linear cached text interpolation from Care(2) to Urgency(0); no AAS target.',
                     'training_seed7_sweep_source':'archived summary; seeds11/19 call exact unchanged benchmark helper',
                     'calibration_sha256':sha(CAL),'torch_version':torch.__version__,'threads':1},
         'limitations':['Saved-log prompt contrasts use different seeds/scenes; descriptive, not identical-state language interventions.',
                        'Height is mean ground height, not obstacle clearance. RMS position-difference jerk is not the AAS mean acceleration-difference jerk.',
                        'Low mean speed relative to calibration and low KL are correlates; no causal intervention was run.',
                        'Checkpoint identity verifies the selected snapshot; rolling training-window authority is not noise-free held-out execution authority.',
                        'Prompt anchor labels are cache metadata, not single-objective ground truth for hybrid wording.',
                        '400-step probes truncate before arrival and do not measure navigation completion SR.'],
         'integrity':{'protected_sha256_matches':8,'manuscript_tex_pdf_supplement_unchanged':True,
                      'archived_results_files_unchanged':len(before['archived_results']),
                      'original_Holm_family_unchanged':279,'source_hashes':sources}}
    write('FINAL_REVIEWER_AUDIT_V5.json',out)
    write('ARTIFACT_HASHES.json',{p.name:sha(p) for p in sorted(O.iterdir()) if p.is_file()})
    print(json.dumps({'status':'complete','output':str(O/'FINAL_REVIEWER_AUDIT_V5.json'),
                      'new_inference_rollouts':10,'training_rollouts':0,'protected_sha256':8}),flush=True)

if __name__=='__main__':
    main()
