"""Observed episode summaries and explicitly exploratory ANOVA/Dunnett tests.
Paired seeds violate IID ANOVA independence: report this limitation and paired
Cohen dz alongside requested pooled d. Degenerate tests are null, not fake p's.
"""
import argparse,json,warnings,inspect
from pathlib import Path
import numpy as np
from scipy import stats
METRICS=('SR','CR','AAS','SCS','normalized_jerk','inference_latency_ms','step_latency_ms','qp_latency_ms','goal_distance_mean')

def finite(x):return float(x) if x is not None and np.isfinite(x) else None

def cohen_d(a,b):
    a=np.asarray(a,float);b=np.asarray(b,float)
    if min(len(a),len(b))<2:return None
    pooled=np.sqrt(((len(a)-1)*np.var(a,ddof=1)+(len(b)-1)*np.var(b,ddof=1))/(len(a)+len(b)-2))
    return float((a.mean()-b.mean())/pooled) if pooled>0 else None

def summarize(rows):
    out={'episodes':len(rows),'metrics':{},'domain_breakdown':{},'shield_failures':sum(bool(r['metrics']['shield_failure']) for r in rows)}
    for key in METRICS:
        values=[r['metrics'].get(key) for r in rows];x=np.array([v for v in values if v is not None and np.isfinite(v)],float)
        out['metrics'][key]={'n':len(x),'mean':float(x.mean()) if len(x) else None,'std':float(x.std(ddof=1)) if len(x)>1 else None}
    cr=out['metrics']['CR'];out['metrics']['CR_percent']={k:(v*100 if k in ('mean','std') and v is not None else v) for k,v in cr.items()}
    for domain in sorted({r['domain'] for r in rows}):
        sub=[r for r in rows if r['domain']==domain]
        out['domain_breakdown'][domain]={'n':len(sub),**{k:float(np.mean([r['metrics'][k] for r in sub if r['metrics'].get(k) is not None])) if any(r['metrics'].get(k) is not None for r in sub) else None for k in ('SR','CR','AAS','SCS')}}
    return out

def compare(groups,control='GLMA-Full__hocbf',minimum_n=2):
    out={'control':control,'scope':'Exploratory one-way IID ANOVA/Dunnett; seeds are paired. Pooled d and paired dz are descriptive; no independence claim.','metrics':{}}
    if control not in groups:return {**out,'status':'control group absent'}
    for metric in ('SR','CR','AAS','SCS','normalized_jerk'):
        arrays={name:np.array([r['metrics'][metric] for r in rows if r['metrics'].get(metric) is not None],float) for name,rows in groups.items()}
        arrays={k:v for k,v in arrays.items() if len(v)>=minimum_n and np.isfinite(v).all()}
        if control not in arrays or len(arrays)<2:out['metrics'][metric]={'status':'insufficient observations'};continue
        c=arrays[control];others=[k for k in sorted(arrays) if k!=control]
        if all(np.ptp(x)==0 for x in arrays.values()):
            out['metrics'][metric]={'status':'degenerate constant groups; F and p undefined','anova':{'F':None,'p':None},'dunnett':None};continue
        with warnings.catch_warnings():
            warnings.simplefilter('ignore');f,p=stats.f_oneway(*arrays.values())
            kwargs={'rng':np.random.default_rng(0)} if 'rng' in inspect.signature(stats.dunnett).parameters else {'random_state':0}
            d=stats.dunnett(*(arrays[k] for k in others),control=c,**kwargs)
        posts={}
        ctrl_by_seed={r['seed']:r['metrics'].get(metric) for r in groups[control]}
        for i,name in enumerate(others):
            diffs=[r['metrics'][metric]-ctrl_by_seed[r['seed']] for r in groups[name] if r['seed'] in ctrl_by_seed and r['metrics'].get(metric) is not None and ctrl_by_seed[r['seed']] is not None]
            sd=np.std(diffs,ddof=1) if len(diffs)>1 else 0.
            posts[name]={'statistic':finite(d.statistic[i]),'adjusted_p':finite(d.pvalue[i]),'cohen_d':cohen_d(arrays[name],c),'paired_cohen_dz':finite(np.mean(diffs)/sd) if sd>0 else None,'paired_n':len(diffs)}
        out['metrics'][metric]={'status':'computed','anova':{'F':finite(f),'p':finite(p)},'dunnett':posts}
    return out

def read_rows(folder):
    return [json.loads(p.read_text()) for p in sorted(Path(folder).glob('*.json')) if not p.name.endswith('.tmp')]

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root');p.add_argument('--control',default='GLMA-Full__hocbf');a=p.parse_args()
    root=Path(a.root);groups={}
    for d in sorted((root/'configs').glob('*')):
        if (d/'episodes').is_dir():groups[d.name]=read_rows(d/'episodes')
    result=compare(groups,a.control);(root/'statistics.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n');print('statistics saved',root/'statistics.json')
