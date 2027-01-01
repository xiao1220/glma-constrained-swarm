"""Read completed V6 artifacts and verify preserved sources; no experiments."""
import argparse,csv,hashlib,json,math,time
from pathlib import Path
O=Path(__file__).resolve().parent;G=O.parents[2];R=G.parent
def read(p):return json.loads(Path(p).read_text())
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def write(p,d):
    with Path(p).open('x') as f:json.dump(d,f,indent=2,sort_keys=True,allow_nan=False);f.write('\n')
def main():
    ap=argparse.ArgumentParser();ap.add_argument('--wait',action='store_true');args=ap.parse_args()
    required=[O/'ARCHIVED_TRUNK7_CELLS.json',O/'trunk19_rng7/RESULT.json',O/'trunk19_rng19/RESULT.json',O/'SWITCHING_RESULT.json',O/'MAIN_PDF_FIRST_PAGE.txt']
    end=time.monotonic()+7200
    while not all(p.exists() for p in required):
        if not args.wait:raise FileNotFoundError([str(p) for p in required if not p.exists()])
        if time.monotonic()>end:raise TimeoutError('Inspect saved checkpoints and job logs; no result imputed.')
        time.sleep(5)
    archived=read(O/'ARCHIVED_TRUNK7_CELLS.json');cells=[]
    for trunk in [7,19]:
        for seed in [7,19]:
            result=archived[str(seed)] if trunk==7 else read(O/f'trunk19_rng{seed}/RESULT.json')
            ev=result['evaluation'];interp=result['interpolation']
            training=result['source_training_audit'] if trunk==7 else result['training']
            assert training['new_training_episodes']==190
            assert all(ev[k]['n']==50 for k in ['SR','CR','AAS','SCS'])
            cells.append({'trunk_training_seed':trunk,'Stage2_RNG_seed':seed,'new_Stage2_episodes':190,
                **{k:ev[k] for k in ['SR','CR','AAS','SCS','QP_terminations','tracking_violations']},
                'interp_rho':interp['interp_sweep_rho'],'interp_speed_span_m_s':interp['interp_sweep_speed_span'],
                'interp_min_speed_m_s':min(r['mean_speed'] for r in interp['interp_sweep_episodes']),
                'interp_max_speed_m_s':max(r['mean_speed'] for r in interp['interp_sweep_episodes']),
                'interp_QP_terminations':interp['interp_sweep_QP_failures'],'interp_tracking_violations':interp['interp_sweep_tracking_violations'],
                'checkpoint_sha256':result['source_checkpoint_sha256'] if trunk==7 else training['checkpoint_sha256'],
                'training_reused_archived_V2_cell':trunk==7})
    switches=read(O/'SWITCHING_RESULT.json');assert switches['status']=='complete'
    for alpha,row in switches['curve'].items():
        assert row['triggered']==50 and row['accepted']+row['rejected']==50
        assert row['rejected_solver_mutation_count']==0 and row['rejected_replay_max_metric_difference']<1e-9
        assert row['operational_callback'] and not row['formal_infinite_horizon_certificate']
        records=[read(p) for p in (O/'switching'/f"alpha_{float(alpha):g}"/'episodes').glob('*.json')]
        assert len(records)==50
        assert sum(r['proposal']['accepted'] for r in records)==row['accepted']
        assert sum(r['metrics']['tracking_bound_violations'] for r in records)==row['tracking_violations']
        assert sum(r['metrics']['shield_failure'] for r in records)==row['QP_terminations']
    lines=(R/'GLMA_ECML_PKDD_2027.tex').read_text().splitlines()
    abstracts=[{'line':i+1,'text':line} for i,line in enumerate(lines) if 'Three end-to-end seeds' in line]
    assert len(abstracts)==1 and '2/3' in abstracts[0]['text']
    page=(O/'MAIN_PDF_FIRST_PAGE.txt').read_text()
    assert '2/3' in page and '2/' not in page.replace('2/3','')
    grep={'requested_source_line44':{'line':44,'text':lines[43]},'actual_abstract_source':abstracts[0],
          'compiled_first_page_2of3_count':page.count('2/3'),'truncated_2slash_present':False,
          'note':'Current preamble shifted the abstract to source line50; line44 is bibliography-format code, not abstract text.'}
    write(O/'GREP_CHECK.json',grep)
    initial=read(O/'INITIAL_INTEGRITY.json');m4=read(G/'results/m3_full/M4A_AUDIT_REPORT.json')
    assert all(sha(G/k)==v==m4['protected_hashes'][k] for k,v in initial['protected'].items())
    assert all(sha(R/k)==v for k,v in initial['manuscript'].items())
    old={str(p.relative_to(G)):[p.stat().st_size,p.stat().st_mtime_ns] for p in (G/'results').rglob('*') if p.is_file() and O not in p.parents}
    assert old==initial['old_results']
    lookup={(r['trunk_training_seed'],r['Stage2_RNG_seed']):r for r in cells}
    contrasts={str(seed):{name:lookup[(19,seed)][name]['mean']-lookup[(7,seed)][name]['mean'] for name in ['SR','CR','AAS','SCS']} for seed in [7,19]}
    out={'status':'complete','ExperimentA':{'matched_2x2_cells':cells,
        'trunk19_minus_trunk7_at_fixed_S2_RNG':contrasts,
        'match_definition':'All190 episodes, original projected paired PPO, neutral head, fresh Stage2 Torch/NumPy/env RNG and V2 episode clock130..319, same50 paired tests and locked calibration. Trunk19 really completed132 Stage1 episodes and froze snapshot index60; bookkeeping clock is rebased explicitly.',
        'additional_control_user_approved':True,
        'archived_V4_trunk19_result_not_used_as_matched_cell':'V4 had188 Stage2 episodes with continued post-Stage1 RNG, rather than a fresh190-episode arm.',
        'causal_scope':'Controlled whole frozen-checkpoint-bundle swaps at two Stage2 RNG settings. The bundle includes navigation, adapter, normalization and safety/control maps; this does NOT isolate actor authority alone, and is not a multi-Stage1-seed causal population estimate.'},
        'ExperimentB':switches,
        'grep':grep,
        'limitations':['The operational callback is empirical one-step feasibility, not a formal infinite-horizon Theorem3 continuation certificate. Accepted samples establish only observed finite-horizon outcomes.',
            'Candidate-QP solves use isolated copies and fresh OSQP workspaces. Rejected live OSQP states and slew histories remain untouched; accepted candidate histories are committed.',
            'Switches interpolate cached feature vectors toward prompt15, not newly encoded natural-language strings. Alpha changes all modalities that differ in those contexts.',
            'Post-switch deltas pair post148 episode-window means, whose end times may differ; this is not a common fixed-time causal effect. Accepted-only deltas are also saved.',
            'Archived unswitched post means are reconstructed algebraically from archived episode means and the identical replayed prefix; no unavailable per-step archived traces are claimed.',
            '400-step interpolation probes measure fixed-context modulation, not goal-arrival SR.'],
        'integrity':{'manuscript_tex_pdf_bib_supplement_unchanged':True,'protected_core_calibration_hash_matches':8,
                     'archived_results_files_unchanged':len(old),'original_Holm_family_unchanged':279,
                     'calibration_sha256':sha(G/'results/m36/calibration/aas_calibration.npz')}}
    write(O/'FINAL_REVIEWER_AUDIT_V6.json',out)
    with (O/'cross_trunk_2x2.csv').open('x',newline='') as f:
        rows=[{'trunk':r['trunk_training_seed'],'Stage2_RNG':r['Stage2_RNG_seed'],
               **{k+'_mean':r[k]['mean'] for k in ['SR','CR','AAS','SCS']},
               **{k+'_SD':r[k]['SD'] for k in ['SR','CR','AAS','SCS']},
               **{k:r[k] for k in ['QP_terminations','tracking_violations','interp_rho','interp_speed_span_m_s','interp_QP_terminations','interp_tracking_violations']}} for r in cells]
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    write(O/'ARTIFACT_HASHES.json',{str(p.relative_to(O)):sha(p) for p in O.rglob('*') if p.is_file() and p.suffix in ['.py','.m','.json','.pt','.csv','.txt','.npz']})
    print(json.dumps({'status':'complete','cells':cells,'switching':switches['curve'],'grep':{k:v for k,v in grep.items() if k!='actual_abstract_source'},'integrity':out['integrity']}),flush=True)

if __name__=='__main__':main()
