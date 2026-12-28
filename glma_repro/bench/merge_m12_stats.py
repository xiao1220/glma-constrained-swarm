"""Deterministic read-only merge of M3's 51 configs and M12's three HCL configs.
Only writes M12B_MERGED_STATS.json in the incremental result directory.
Preserves the original nine-endpoint, matched non-stress global Holm family;
inference latency is additionally described, not post-hoc added to this family.
"""
import os
for k in ('HF_HUB_OFFLINE','TRANSFORMERS_OFFLINE','OPENBLAS_NUM_THREADS','OMP_NUM_THREADS'):os.environ[k]='1'
import hashlib,json,math,warnings
from pathlib import Path
import numpy as np
from scipy.stats import wilcoxon
ROOT=Path(__file__).resolve().parents[1];BASE=ROOT/'results/m3_full';NEW=ROOT/'results/m12_hcl2026'
METRICS={'SR':1,'CR':-1,'AAS':1,'SCS':1,'normalized_jerk':-1,'shield_failure':-1,'tracking_bound_violations':-1,'step_latency_ms':-1,'qp_latency_ms':-1}
NAMES=('HCL__off','HCL__hocbf','HCL+CBF__hocbf')
def read(p):return json.loads(p.read_text())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def nonfinite(x):
    if isinstance(x,float):return int(not math.isfinite(x))
    if isinstance(x,dict):return sum(nonfinite(v) for v in x.values())
    if isinstance(x,list):return sum(map(nonfinite,x))
    return 0

def stat(values):
    a=np.array([v for v in values if v is not None and np.isfinite(v)],float)
    if not len(a):return {'n':0,'mean':None,'std':None,'bootstrap_CI95':None}
    rng=np.random.default_rng(2027);m=a[rng.integers(0,len(a),(2000,len(a)))].mean(1)
    return {'n':len(a),'mean':float(a.mean()),'std':float(a.std(ddof=1)) if len(a)>1 else None,'bootstrap_CI95':np.quantile(m,[.025,.975]).tolist()}

def seed_means(rows,key):
    d={}
    for r in rows:
        x=r['metrics'].get(key)
        if x is not None and np.isfinite(x):d.setdefault(r['seed'],[]).append(float(x))
    return [float(np.mean(d[k])) for k in sorted(d)]
def identity(r):return (r['seed'],r['prompt_id'],r['scene_id'])
def mark(t):
    return '' if t is None or t['p_holm']>=.05 else ('dagger' if t['direction']*t['mean_GLMA_minus_other']>0 else 'ddagger')

def main():
    old=read(BASE/'tables/statistics_complete.json');plan=read(BASE/'plan.json');incremental=read(NEW/'HCL2026_SUMMARY.json')
    assert incremental['status']=='complete' and incremental['smoke'] is False
    calibration=sha(ROOT/'results/m36/calibration/aas_calibration.npz')
    assert calibration==incremental['protocol']['aas_calibration_sha256']==sha(BASE/'shared/aas_calibration.npz')
    rows={};statistics={};inputs={};nan=0
    configs=plan['configs']+[{'name':n,'stress':{},'suite':'main_b1','incremental':True} for n in NAMES]
    for c in configs:
        n=c['name'];folder=(NEW if c.get('incremental') else BASE)/'configs'/n
        summary=read(folder/'summary.json');rr=[]
        for p in sorted((folder/'episodes').glob('*.json')):
            r=read(p);nan+=nonfinite(r);rr.append(r);inputs[str(p.relative_to(ROOT))]=sha(p)
        assert summary['complete'] and len(rr)==summary['expected_episodes']
        assert len({identity(r) for r in rr})==len(rr) and len({r['seed'] for r in rr})==50
        expected_protocol=incremental['protocol']['protocol_hash'] if c.get('incremental') else plan['protocol_hash']
        assert all(r['protocol_hash']==expected_protocol for r in rr)
        if c.get('incremental'):
            job='HCL_cbf' if n.startswith('HCL+CBF') else 'HCL_unshielded'
            cp=NEW/'training'/job/'checkpoint.pt';cp_hash=sha(cp);training=incremental['training_jobs'][job]
            assert training['training_complete'] and training['episodes_trained']==training['target_episodes']==320
            assert cp_hash==training['checkpoint_sha256']==summary['checkpoint_sha256']
            assert all(r['checkpoint_sha256']==cp_hash and r['aas_calibration_sha256']==calibration for r in rr)
            assert all(r['metrics']['qp_failures']==int(bool(r['metrics']['shield_failure'])) and r['metrics']['tracking_violations']==r['metrics']['tracking_bound_violations'] for r in rr)
        st=dict(old['statistics'].get(n,{}))
        for metric in list(METRICS)+['inference_latency_ms']:st[metric]=stat(seed_means(rr,metric))
        st.update(QP_total=sum(bool(r['metrics']['shield_failure']) for r in rr),
            Track_total=sum(r['metrics']['tracking_bound_violations'] for r in rr),collisions_total=sum(bool(r['metrics']['CR']) for r in rr),episode_count=len(rr),prompts=sorted({r['prompt_id'] for r in rr}))
        st['qp_failures']=st['QP_total'];st['tracking_violations']=st['Track_total']
        if c.get('incremental'):
            st.update(parameter_count=training['parameter_count'],active_parameter_count=training['active_parameter_count'],training_wall_seconds=training['training_wall_seconds'],checkpoint_sha256=cp_hash,training_key=job,
                interpolation={k:summary.get(k) for k in ('interp_sweep_rho','interp_sweep_speed_span','interp_sweep_QP_failures','interp_sweep_tracking_violations')})
        rows[n]=rr;statistics[n]=st
    assert len(rows)==54 and sum(map(len,rows.values()))==5750 and nan==0
    base={identity(r):r for r in rows['GLMA-Full__hocbf']};tests=[]
    for c in configs:
        n=c['name']
        if c['stress'] or n=='GLMA-Full__hocbf':continue
        other={identity(r):r for r in rows[n]};assert set(other)==set(base)
        for metric,direction in METRICS.items():
            pairs=[(base[k]['metrics'].get(metric),other[k]['metrics'].get(metric)) for k in sorted(base)]
            pairs=[(float(a),float(b)) for a,b in pairs if a is not None and b is not None and np.isfinite(a) and np.isfinite(b)]
            if not pairs:continue
            a,b=np.array(pairs).T;diff=a-b
            with warnings.catch_warnings():
                warnings.simplefilter('ignore');p=1. if np.all(diff==0) else float(wilcoxon(a,b,alternative='two-sided',zero_method='wilcox',method='auto').pvalue)
            tests.append({'comparison':n,'metric':metric,'paired_n':len(pairs),'p_raw':p,'direction':direction,'mean_GLMA_minus_other':float(diff.mean()),'method':'two-sided scipy Wilcoxon auto; all-zero differences p=1 by convention'})
    order=sorted(range(len(tests)),key=lambda i:tests[i]['p_raw']);last=0.
    for rank,i in enumerate(order):
        last=max(last,min(1.,(len(order)-rank)*tests[i]['p_raw']));tests[i]['p_holm']=last
    lookup={(t['comparison'],t['metric']):t for t in tests};changes=[]
    for t in old['tests']:
        updated=lookup[(t['comparison'],t['metric'])]
        assert np.isclose(updated['p_raw'],t['p_raw'],rtol=1e-12,atol=0)
        if mark(t)!=mark(updated):changes.append({'comparison':t['comparison'],'metric':t['metric'],'old':mark(t),'new':mark(updated),'old_p':t['p_holm'],'new_p':updated['p_holm']})
    safety=[{'config':n,'collision_episodes':s['collisions_total'],'qp_failure_episodes':s['QP_total'],'tracking_violations':s['Track_total']} for n,s in statistics.items() if any(s[k] for k in ('collisions_total','QP_total','Track_total'))]
    aggregate={'configs_with_events':len(safety),'collision_episodes':sum(s['collision_episodes'] for s in safety),'qp_failure_episodes':sum(s['qp_failure_episodes'] for s in safety),'tracking_violations':sum(s['tracking_violations'] for s in safety)}
    jobs={k for k in (BASE/'training').iterdir() if k.is_dir() and (k/'metrics.json').is_file() and (k/'checkpoint.pt').is_file()}
    assert len(jobs)==19
    for folder in jobs:assert read(folder/'metrics.json')['training_complete']
    protected=read(BASE/'M4A_AUDIT_REPORT.json')['protected_hashes'];names=['train/train_ppo.py','models/glma_policy.py','env/swarm_env.py','bench/run_m39_pilot.py','bench/run_m3.py','core/dynamics.py','core/hocbf_qp.py','results/m36/calibration/aas_calibration.npz']
    assert all(sha(ROOT/n)==protected[n] for n in names)
    result={'integrity':{'configs':54,'training_jobs':21,'method_families':9,'evaluation_episodes':5750,'NaN_Inf_count':nan,'calibration_sha256':calibration,'protected_matches':8},
        'statistics':statistics,'tests':tests,'M_old':len(old['tests']),'M_new':len(tests),'existing_marker_changes':changes,'aggregate_safety':aggregate,'safety_by_config':safety,
        'hcl_training':incremental['training_jobs'],'hcl_source':incremental['protocol'],'input_episode_sha256':inputs,
        'statistical_scope':['Same nine endpoints and matched non-stress scope as M4A; only the three HCL comparisons expand the pre-existing family.',
            'Two-sided Wilcoxon paired by (seed,prompt_id,scene_id); all-zero differences p=1; missing QP latencies are not imputed.',
            '2000 seed bootstrap replicates, RNG 2027; repeated-prompt suites averaged within seed first.',
            'Inference latency is additionally descriptive; single-sequence interpolation and single-run topology are not paired-replicate tests.',
            'Incremental HCL timing was measured in a separate run; cross-run CPU latency is not a controlled hardware speedup.',
            'One training seed; local continuous-control HCL-family adaptation, not an official AVC/SMAC reproduction.']}
    target=NEW/'M12B_MERGED_STATS.json';target.write_text(json.dumps(result,indent=2,sort_keys=True,allow_nan=False)+'\n')
    print(json.dumps({'integrity':result['integrity'],'M_new':len(tests),'marker_changes':changes,'aggregate_safety':aggregate}))
if __name__=='__main__':main()
