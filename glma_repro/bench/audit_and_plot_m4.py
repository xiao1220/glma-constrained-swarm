"""Offline, deterministic audit/plots from saved M3+M333 observations only.
No simulator, policy, checkpoint, calibration fitter or encoder is executed.
"""
import os
for key in ('HF_HUB_OFFLINE','TRANSFORMERS_OFFLINE','OPENBLAS_NUM_THREADS','OMP_NUM_THREADS'):os.environ[key]='1'
import json,hashlib,math,re,time,warnings
from pathlib import Path
import numpy as np
from scipy.stats import wilcoxon,spearmanr
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'results/m3_full';PILOT=ROOT/'results/m333/pilot'
LOCKED=['train/train_ppo.py','models/glma_policy.py','env/swarm_env.py','bench/run_m39_pilot.py','bench/run_m3.py','core/dynamics.py','core/hocbf_qp.py','results/m36/calibration/aas_calibration.npz','../GLMA_ECML_PKDD_2027.tex','../GLMA_ECML_PKDD_2027_supp.tex']
PALETTE=['#0072B2','#D55E00','#009E73','#CC79A7','#E69F00','#56B4E9','#000000']
METRICS={'SR':1,'CR':-1,'AAS':1,'SCS':1,'normalized_jerk':-1,'shield_failure':-1,'tracking_bound_violations':-1,'step_latency_ms':-1,'qp_latency_ms':-1}

def read(p):return json.loads(p.read_text())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def save(p,x):
    p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(x,indent=2,sort_keys=True,allow_nan=False)+'\n')
def nonfinite(x):
    if isinstance(x,float):return int(not math.isfinite(x))
    if isinstance(x,dict):return sum(nonfinite(v) for v in x.values())
    if isinstance(x,list):return sum(map(nonfinite,x))
    return 0

def stat(values):
    a=np.array([x for x in values if x is not None and np.isfinite(x)],float)
    if not len(a):return {'n':0,'mean':None,'std':None,'bootstrap_CI95':None}
    rng=np.random.default_rng(2027);means=a[rng.integers(0,len(a),(2000,len(a)))].mean(1)
    return {'n':len(a),'mean':float(a.mean()),'std':float(a.std(ddof=1)) if len(a)>1 else None,'bootstrap_CI95':np.quantile(means,[.025,.975]).tolist()}

def aggregate_seed(rows,key):
    groups={}
    for r in rows:
        v=r['metrics'].get(key)
        if v is not None and np.isfinite(v):groups.setdefault(r['seed'],[]).append(float(v))
    return {s:float(np.mean(v)) for s,v in groups.items()}

def holm(tests):
    order=sorted(range(len(tests)),key=lambda i:tests[i]['p_raw']);last=0.
    for rank,i in enumerate(order):
        last=max(last,min(1.,(len(order)-rank)*tests[i]['p_raw']));tests[i]['p_holm']=last

def latex_escape(s):return s.replace('_',r'\_').replace('%',r'\%')
def fmt(x,d=3):return '--' if x is None else f'{x:.{d}f}'

def main():
    start=time.perf_counter();before={n:sha(ROOT/n) for n in LOCKED};plan=read(OUT/'plan.json');work=read(OUT/'workload.json');pilot=read(PILOT/'REPORT_M39.json')
    configs=plan['configs'];rows={};summaries={};stats={};issues=[];nan=0;provenance=[];trajectories={};input_hashes={}
    for c in configs:
        name=c['name'];folder=OUT/'configs'/name;summaries[name]=read(folder/'summary.json');nan+=nonfinite(summaries[name]);rr=[]
        for f in sorted((folder/'episodes').glob('*.json')):
            r=read(f);nan+=nonfinite(r);rr.append(r);input_hashes[str(f.relative_to(ROOT))]=sha(f)
            if r['protocol_hash']!=plan['protocol_hash']:provenance.append(str(f))
        rows[name]=rr;expected=summaries[name]['expected_episodes']
        prompts=list(range(17,67)) if c['stress'].get('intensity_sweep') else [15,16] if c['stress'].get('contradictory') else list(range(12,15))+list(range(67,76)) if c['stress'].get('hybrid_prompts') else [None]
        expected_keys={(e['seed'],p if p is not None else e['prompt_id'],c['stress'].get('scene_id',e['scene_id'])) for e in manifest_episodes(plan) for p in prompts}
        actual_keys={(e['seed'],e['prompt_id'],e['scene_id']) for e in rr}
        if len({e['seed'] for e in rr})!=50:issues.append(name+': expected 50 unique paired seeds')
        if not summaries[name]['complete'] or len(rr)!=expected or actual_keys!=expected_keys or len(actual_keys)!=len(rr):issues.append(name+': completeness/episode identity mismatch')
        st={k:stat(list(aggregate_seed(rr,k).values())) for k in METRICS}
        st['QP_total']=sum(bool(r['metrics'].get('shield_failure')) for r in rr);st['Track_total']=sum(r['metrics'].get('tracking_bound_violations',0) for r in rr);st['collisions_total']=sum(bool(r['metrics']['CR']) for r in rr)
        st['episode_count']=len(rr);st['prompts']=sorted({r['prompt_id'] for r in rr})
        st['interpolation']={k:summaries[name].get(k) for k in ('interp_sweep_rho','interp_sweep_speed_span','interp_sweep_QP_failures','interp_sweep_tracking_violations')}
        if c['stress'].get('intensity_sweep'):
            levels=sorted({r['prompt_id'] for r in rr});speeds=[float(np.mean([r['metrics']['mean_speed'] for r in rr if r['prompt_id']==i])) for i in levels]
            st['numeral_sweep']={'rho_50':float(spearmanr(levels,speeds).statistic),'speed_span':float(np.ptp(speeds)),'prompt_ids':levels,'mean_speeds':speeds}
        stats[name]=st
        # Time series are read only for requested figures, not reconstructed.
        if c['suite']=='qualitative' or c['stress'].get('intensity_sweep') or c['stress'].get('contradictory'):
            fs=sorted(folder.glob('*.npz'));trajectories[name]=[str(f.relative_to(ROOT)) for f in fs]
    unique={c['train_key']:c for c in configs if c['method'] in ('GLMA-Full','MAPPO','PPO+CBF','HEIGHT') and not c['stress']};training={}
    shared_hash=sha(OUT/'shared/aas_calibration.npz');locked_hash=before['results/m36/calibration/aas_calibration.npz'];calibration_ok=shared_hash==locked_hash==plan['external_aas_sha256']
    for key,c in unique.items():
        folder=OUT/'training'/key;m=read(folder/'metrics.json');conf=read(folder/'train_config.json');nan+=nonfinite(m)+nonfinite(conf)
        path=Path(conf['aas_calibration']);path=path if path.is_absolute() else ROOT/path
        ch=sha(path) if path.is_file() else None
        training[key]={'complete':m['training_complete'] and (folder/'checkpoint.pt').is_file(),'episodes':m['episodes_trained'],'target':m['target_episodes'],'L_topo':m['final_topology_loss'],'calibration_path':str(path),'calibration_hash':ch,'seed':conf['seed'],'train_config_sha256':sha(folder/'train_config.json')}
        calibration_ok=calibration_ok and ch==locked_hash
        if not training[key]['complete']:issues.append(key+': training incomplete')
    tests=[];nonwins=[];base=rows['GLMA-Full__hocbf']
    for c in configs:
        name=c['name']
        if c['stress'] or name=='GLMA-Full__hocbf':continue
        bmap={(r['seed'],r['prompt_id'],r['scene_id']):r for r in base};cmap={(r['seed'],r['prompt_id'],r['scene_id']):r for r in rows[name]}
        if set(bmap)!=set(cmap):issues.append(name+': pair keys differ');continue
        for metric,direction in METRICS.items():
            pairs=[(bmap[k]['metrics'].get(metric),cmap[k]['metrics'].get(metric)) for k in sorted(bmap)]
            pairs=[(float(a),float(b)) for a,b in pairs if a is not None and b is not None and np.isfinite(a) and np.isfinite(b)]
            if not pairs:continue
            a,b=np.array(pairs).T;diff=a-b
            with warnings.catch_warnings():
                warnings.simplefilter('ignore');p=1. if np.all(diff==0) else float(wilcoxon(a,b,alternative='two-sided',zero_method='wilcox',method='auto').pvalue)
            tests.append({'comparison':name,'metric':metric,'paired_n':len(a),'p_raw':p,'mean_GLMA_minus_other':float(diff.mean()),'direction':direction,'method':'two-sided scipy Wilcoxon auto; all-zero differences p=1 by convention'})
            if direction*float(diff.mean())<=0:nonwins.append({'comparison':name,'metric':metric,'GLMA':float(a.mean()),'other':float(b.mean()),'status':'tie' if diff.mean()==0 else 'GLMA worse'})
    holm(tests)
    violations=[{'config':n,'CR_events':s['collisions_total'],'QP_events':s['QP_total'],'Track_events':s['Track_total']} for n,s in stats.items() if s['collisions_total'] or s['QP_total'] or s['Track_total']]
    figure_gaps=[
      'Fig1: no saved latent embeddings/t-SNE inputs, blend trajectories or ellipsoid geometry; show observed omega PCA and saved trajectories with explicit replacement labels.',
      'Fig2: no saved MLP qualitative trajectory; missing panel explicitly marked unavailable. APF is 3D implementation, not planar.',
      'Fig4: SFM gantry trajectories absent; available ORCA/APF are labeled as such. Obstacles cannot be reconstructed from positions alone.',
      'Fig5: no saved lagged velocity/acceleration time series or lagged SFM comparison; use per-episode metrics, not invented time curves.',
      'Fig6: no saved rotor saturation, safety-radius delta, or latent coordinates; show measured speed/height and omega, without saturation arrow.',
      'Supplement trajectory figure: no shielded/unshielded PPO per-prompt trajectories saved; comparison panel marked unavailable.'
    ]
    source_digest=hashlib.sha256()
    for directory in ('core','env','models','baselines','encoders','train','bench'):
        for path in sorted((ROOT/directory).glob('*.py')):
            if path.resolve()==Path(__file__).resolve():continue
            source_digest.update(str(path.relative_to(ROOT)).encode());source_digest.update(path.read_bytes())
    source_match=source_digest.hexdigest()==plan.get('execution_patch',{}).get('source_sha256',plan['source_sha256'])
    if not source_match:issues.append('Saved experimental source fingerprint mismatch (audit script excluded)')
    report={'integrity':{'experimental_source_fingerprint_verified':source_match,'configs':len(configs),'configs_complete':sum(s['complete'] for s in summaries.values()),'training_jobs':len(training),'training_complete':sum(t['complete'] for t in training.values()),'evaluation_episodes':sum(map(len,rows.values())),'NaN_Inf_count':nan,'episode_provenance_mismatches':provenance,'calibration_hash_verified':calibration_ok,'locked_calibration_sha256':locked_hash,'M333_GO':pilot.get('GO') is True,'M333_report_sha256':sha(PILOT/'REPORT_M39.json'),'plan_sha256':sha(OUT/'plan.json'),'workload_GO':work.get('convergence_GO'),'issues':issues},'config_statistics':stats,'training':training,'paired_Wilcoxon_Holm':tests,'nonwins_every_comparison_metric':nonwins,'safety_violations':violations,'figure_data_gaps':figure_gaps,'statistical_limits':['One training seed (7) per config; episode CIs do not quantify training-seed uncertainty.','Main paired test AAS is held-out prompts 12/13/14, NOT anchor AAS.','12-hybrid suite exists only for GLMA-Full; no paired 12-hybrid baseline/ablation tests possible. Held-out 600-episode AAS_sub is not saved; cannot recover without external evaluation embeddings, which this audit does not read.','Interpolation rho/span uses one 5-point trajectory sequence per config, not 50 repetitions; no 50-seed CI/Wilcoxon.','L_topo is one training-run probe per config, not a 50-seed paired endpoint.','M333 anchor/hybrid dev results are reported separately; never pooled with held-out 42000+ test episodes.','Wilcoxon correction is one global Holm family across all available matched non-stress comparisons/metrics.','Bootstrap CIs use 2000 resamples over paired seeds; repeated-prompt stress results are averaged within seed first.','Failure termination can truncate and bias style/latency summaries; latency reflects shared-machine measurement.','Local baseline family implementations are not official author implementations; see saved plan provenance.','Stress geometry/density/speed and qualitative cases are not treated as matched baseline significance comparisons.'],'input_episode_sha256':input_hashes}
    tables=OUT/'tables';tables.mkdir(exist_ok=True);lookup={(t['comparison'],t['metric']):t for t in tests}
    main_names=['GLMA-Full__hocbf','MAPPO__off','PPO+CBF__hocbf','VLM-Social-Nav__off','HEIGHT__off','ORCA__off','SFM__off','APF__off']
    groups={'table_main':[c['name'] for c in configs if c['suite'] in ('main','main_b1')], 'table_ablations':[c['name'] for c in configs if c['suite'] in ('ablation','modality','data_efficiency')], 'table_sensitivity_stress':[c['name'] for c in configs if c['suite'] not in ('main','main_b1','ablation','modality','data_efficiency')]}
    def cell(n,k):
        q=stats[n][k];v=q['mean'];sd=q['std'];test=lookup.get((n,k));mark=''
        if test and test.get('p_holm',1)<.05:mark='^{+}' if test['mean_GLMA_minus_other']*test['direction']>0 else '^{-}'
        return '--' if v is None else f'${v:.3f}\\pm {sd:.3f}{mark}$'
    for filename,ns in groups.items():
        lines=['% Mean +/- sample SD across seeds. + GLMA significantly better; - worse; global Holm p<.05.','% AAS below is held-out prompt AAS, never mislabeled anchor AAS.',r'\begin{tabular}{lrrrrrr}',r'\hline',r'Config & SR & CR & AAS & SCS & QP events & Track events \\',r'\hline']
        for n in ns:lines.append(latex_escape(n)+' & '+' & '.join([cell(n,k) for k in ('SR','CR','AAS','SCS')]+[str(stats[n]['QP_total']),str(stats[n]['Track_total'])])+r' \\')
        lines.extend([r'\hline',r'\end{tabular}']);(tables/(filename+'.tex')).write_text('\n'.join(lines)+'\n')
    auxiliary=['% Additional endpoints. Interpolation is one sequence, L_topo one run: no paired 50-seed significance.',r'\begin{tabular}{lrrrrrr}',r'\hline',r'Config & Jerk & Step ms & QP ms & $L_{\rm topo}$ & Interp. $\rho$ & Span (m/s) \\',r'\hline']
    for c in configs:
        n=c['name'];ss=stats[n];it=ss['interpolation'];lt=training.get(c['train_key'],{}).get('L_topo')
        auxiliary.append(latex_escape(n)+' & '+' & '.join([cell(n,k) for k in ('normalized_jerk','step_latency_ms','qp_latency_ms')]+[fmt(lt),fmt(it['interp_sweep_rho']),fmt(it['interp_sweep_speed_span'])])+r' \\')
    auxiliary.extend([r'\hline',r'\end{tabular}']);(tables/'table_additional_endpoints.tex').write_text('\n'.join(auxiliary)+'\n')
    # Full numeric endpoints, uncertainty, p-values, and all 51 configurations.
    save(tables/'statistics_complete.json',{'statistics':stats,'tests':tests})
    md=['| Config | SR | CR | Held-out AAS | SCS | QP/Track |','|---|---:|---:|---:|---:|---:|']
    for n in main_names+groups['table_ablations']+groups['table_sensitivity_stress']:
        def m(k):
            t=lookup.get((n,k));mark=('†' if t['mean_GLMA_minus_other']*t['direction']>0 else '‡') if t and t.get('p_holm',1)<.05 else ''
            return fmt(stats[n][k]['mean'])+'±'+fmt(stats[n][k]['std'])+mark
        md.append('|'+n+'|'+'|'.join(m(k) for k in ('SR','CR','AAS','SCS'))+f'|{stats[n]["QP_total"]}/{stats[n]["Track_total"]}|')
    (OUT/'M4A_TABLES.md').write_text('\n'.join(md)+'\n')
    # Explicit exhaustive caveat list, including every tie/worse endpoint.
    caveats=['# All non-wins (GLMA versus each matched configuration)']
    for metric in METRICS:
        caveats.append('\n## '+metric)
        for status in ('tie','GLMA worse'):
            ns=[x['comparison'] for x in nonwins if x['metric']==metric and x['status']==status]
            if ns:caveats.append(status+': '+', '.join(ns))
    caveats.append('\n## All nonzero safety/collision counts')
    caveats.extend(str(x) for x in violations)
    (OUT/'M4A_CAVEATS.md').write_text('\n'.join(caveats)+'\n')
    report['figure_inventory']=figures(rows,summaries,pilot,stats)
    after={n:sha(ROOT/n) for n in LOCKED};report['protected_hashes']=before;report['protected_hashes_unchanged']={n:before[n]==after[n] for n in before};assert all(report['protected_hashes_unchanged'].values())
    # Stable output JSON excludes variable runtime; PDF metadata timestamps disabled.
    report['integrity']['PASS']=not issues and not provenance and nan==0 and calibration_ok and pilot.get('GO') is True and len(configs)==51 and len(training)==19 and sum(map(len,rows.values()))==5600
    save(OUT/'M4A_AUDIT_REPORT.json',report)
    print(json.dumps({'integrity':report['integrity'],'figures':len(report['figure_inventory']),'tests':len(tests),'nonwins':len(nonwins),'violating_configs':len(violations),'seconds':round(time.perf_counter()-start,3)}))


def manifest_episodes(plan):
    # Saved episode grid recovered from the base run; no external dataset reads.
    folder=OUT/'configs/GLMA-Full__hocbf/episodes'
    return [read(p) for p in sorted(folder.glob('*.json'))]


def figures(rows,summaries,pilot,stats):
    folder=OUT/'figures';folder.mkdir(exist_ok=True);plt.rcParams.update({'font.family':'DejaVu Sans','font.size':8,'axes.labelsize':8,'axes.titlesize':9,'legend.fontsize':7,'pdf.fonttype':42,'ps.fonttype':42,'axes.spines.top':False,'axes.spines.right':False})
    inventory=[]
    def finish(fig,name,notes):
        fig.savefig(folder/(name+'.pdf'),bbox_inches='tight',metadata={'CreationDate':None,'ModDate':None});fig.savefig(folder/(name+'.png'),dpi=300,bbox_inches='tight');plt.close(fig)
        for ext in ('pdf','png'):assert (folder/(name+'.'+ext)).stat().st_size>1000
        inventory.append({'target_includegraphics':name+'.png','pdf':str((folder/(name+'.pdf')).relative_to(ROOT)),'png':str((folder/(name+'.png')).relative_to(ROOT)),'notes':notes,'trajectory_selection':'First lexicographically sorted saved trajectory; shared data-derived 3D limits across methods/figures'})
    bounds=[]
    for name in ('cluttered_lab','cluttered_lab_APF','nonconvex_gantry','nonconvex_gantry_ORCA'):
        paths=sorted((OUT/'configs'/name).glob('*.npz'))
        if paths:
            with np.load(paths[0],allow_pickle=False) as data:
                points=data['positions'].reshape(-1,3).copy();points[:,2]*=-1;bounds.append(points)
    points=np.concatenate(bounds);lo=points.min(0);hi=points.max(0);padding=.05*np.maximum(hi-lo,1e-6)
    def trajectory(ax,config,title):
        folder0=OUT/'configs'/config;files=sorted(folder0.glob('*.npz'))
        if not files:ax.text(.5,.5,'Trajectory not saved',ha='center',transform=ax.transAxes);return
        f=files[0]
        with np.load(f,allow_pickle=False) as z:p=z['positions']
        for agent in range(p.shape[1]):ax.plot(p[:,agent,0],p[:,agent,1],-p[:,agent,2],lw=.9,color=PALETTE[agent%len(PALETTE)])
        ax.set(xlabel='x (m)',ylabel='y (m)',zlabel='Height (m)',title=title);ax.set_xlim(lo[0]-padding[0],hi[0]+padding[0]);ax.set_ylim(lo[1]-padding[1],hi[1]+padding[1]);ax.set_zlim(lo[2]-padding[2],hi[2]+padding[2]);ax.view_init(25,-60)
    def gap(ax,text):ax.axis('off');ax.text(.5,.5,text,ha='center',va='center',wrap=True,transform=ax.transAxes)
    # Figure1 explicitly shows observed modulation geometry, not an invented t-SNE.
    fig=plt.figure(figsize=(7,2.9),layout='constrained');ax=fig.add_subplot(121)
    rr=pilot['extended']['full']['episodes'][:9];w=np.array([r['semantic_weights'] for r in rr]);center=w.mean(0);_,_,vh=np.linalg.svd(w-center,full_matrices=False);xy=(w-center)@vh[:2].T
    for j in range(3):sel=[i for i,r in enumerate(rr) if r['prompt_id']==j];ax.scatter(xy[sel,0],xy[sel,1],label=('Urgency','Safety','Care')[j],color=PALETTE[j])
    ax.set(xlabel='Observed omega PC1',ylabel='Observed omega PC2',title='(a) M333 development modulation');ax.legend()
    trajectory(fig.add_subplot(122,projection='3d'),'cluttered_lab','(b) Saved GLMA lab trajectories')
    finish(fig,'Generated_image-3','Replacement: observed omega PCA, not latent t-SNE. No ellipsoid or blend claim supported.')
    fig=plt.figure(figsize=(8,3),layout='constrained');trajectory(fig.add_subplot(131,projection='3d'),'cluttered_lab_APF','(a) 3D APF');gap(fig.add_subplot(132),'(b) MLP qualitative trajectory\nnot saved in this benchmark');trajectory(fig.add_subplot(133,projection='3d'),'cluttered_lab','(c) GLMA')
    finish(fig,'fig2_3d_comparison','Actual 3D APF and GLMA traces. Missing MLP panel explicitly marked.')
    ds=sorted({c for c in stats if c.startswith('stress_density')});density=sorted({float(re.search(r'density([\d.]+)_',n).group(1)) for n in ds});speed=sorted({float(n.split('_speed')[1]) for n in ds});mat=np.array([[stats[f'stress_density{d}_speed{v}']['SR']['mean'] for v in speed] for d in density])
    fig,ax=plt.subplots(figsize=(3.6,3),layout='constrained');im=ax.imshow(mat,vmin=0,vmax=1,cmap='cividis',origin='lower');ax.set(xticks=range(len(speed)),xticklabels=speed,yticks=range(len(density)),yticklabels=density,xlabel='Speed multiplier',ylabel='Configured density');fig.colorbar(im,ax=ax,label='SR')
    for i in range(len(density)):
        for j in range(len(speed)):ax.text(j,i,f'{mat[i,j]:.2f}',ha='center',va='center',color='white' if mat[i,j]<.5 else 'black')
    finish(fig,'robustness_heatmap_clean','Observed 50-seed SR per cell; no retained manuscript values.')
    fig=plt.figure(figsize=(6.5,3),layout='constrained');trajectory(fig.add_subplot(121,projection='3d'),'nonconvex_gantry_ORCA','(a) Available ORCA trace');trajectory(fig.add_subplot(122,projection='3d'),'nonconvex_gantry','(b) GLMA')
    finish(fig,'5.6-6','SFM gantry trace absent. Caption must identify ORCA; obstacle geometry not saved.')
    fig,axes=plt.subplots(1,2,figsize=(6.5,2.8),layout='constrained')
    for ax,key,label in zip(axes,['mean_speed','normalized_jerk'],['Episode speed (m/s)','Normalized jerk']):
        values=[[r['metrics'][key] for r in rows[n]] for n in ['GLMA-Full__hocbf','lag_0.5s']];ax.boxplot(values,tick_labels=['No lag','0.5 s lag'],showfliers=False);ax.set_ylabel(label)
    finish(fig,'5.6-5','Per-episode lag comparison; not a velocity/acceleration time series. No SFM lag data.')
    fig,axes=plt.subplots(1,2,figsize=(7,2.8),layout='constrained');rr=rows['semantic_intensity_50'];levels=sorted({r['prompt_id'] for r in rr})
    for key,label,col in [('mean_speed','Speed (m/s)',PALETTE[0]),('vertical_clearance','Height (m)',PALETTE[1])]:
        y=np.array([[r['metrics'][key] for r in rr if r['prompt_id']==level] for level in levels]);axes[0].plot(np.arange(1,51),y.mean(1),label=label,color=col);axes[0].fill_between(np.arange(1,51),y.mean(1)-y.std(1)/np.sqrt(y.shape[1])*1.96,y.mean(1)+y.std(1)/np.sqrt(y.shape[1])*1.96,color=col,alpha=.12)
    axes[0].set(xlabel='Bare-numeral intensity level',ylabel='Measured episode quantity',title='(a) Numeral diagnostic (not interpolation)');axes[0].legend()
    rr=rows['contradictory_prompts'];group=sorted({r['prompt_id'] for r in rr});x=np.arange(3)
    for j,k in enumerate(group):w=np.array([r['metrics']['semantic_weights'] for r in rr if r['prompt_id']==k]);axes[1].bar(x+(j-.5)*.32,w.mean(0),.32,yerr=w.std(0,ddof=1),label=f'Prompt {k}',color=PALETTE[j])
    axes[1].set(xticks=x,xticklabels=['w0','w1','w2'],ylim=(0,1),ylabel='Observed omega',title='(b) Contradictory prompt modulation');axes[1].legend()
    finish(fig,'5.6-9_clean','Measured speed/height and omega; no inferred radius, latent center, or rotor saturation annotation.')
    fig,axes=plt.subplots(1,3,figsize=(7,2.5),layout='constrained');rr=pilot['extended']['full']['episodes'][:9]
    for ax,key,label in zip(axes,['mean_speed','vertical_clearance','normalized_jerk'],['Speed (m/s)','Height (m)','Normalized jerk']):
        y=[[r[key] for r in rr if r['prompt_id']==i] for i in range(3)];ax.bar(range(3),[np.mean(v) for v in y],yerr=[np.std(v,ddof=1) for v in y],color=PALETTE[:3]);ax.set(xticks=range(3),xticklabels=['Urgency','Safety','Care'],ylabel=label)
    finish(fig,'5.6-7','M333 development anchor profiles, three domains each; not held-out 50-seed evidence.')
    fig=plt.figure(figsize=(6.5,3),layout='constrained');trajectory(fig.add_subplot(121,projection='3d'),'cluttered_lab','(a) Available GLMA trajectory');gap(fig.add_subplot(122),'(b) Matched shielded/unshielded\nPPO and blend trajectories not saved')
    finish(fig,'5.6-8','Missing matched PPO/blend trajectories explicitly marked; no reconstructed paths.')
    fig,axes=plt.subplots(1,2,figsize=(7,2.6),layout='constrained')
    for j,model in enumerate(['Full']):
        rr=[r for r in pilot['curve'] if r['model']==model];rr=sorted(rr,key=lambda r:r['episode'])
        for ax,key in zip(axes,['SR','anchor_AAS']):ax.plot([r['episode'] for r in rr],[r[key] for r in rr],marker='o',ms=3,label=model,color=PALETTE[j])
    axes[0].set(xlabel='Training episodes',ylabel='Development SR',ylim=(0,1.05));axes[1].set(xlabel='Training episodes',ylabel='Development anchor AAS');axes[1].legend()
    finish(fig,'m333_convergence','Additional audit figure, no existing includegraphics target. Only Full has a saved development learning curve; matched ablation endpoints are not invented curves.')
    fig,ax=plt.subplots(figsize=(4,2.8),layout='constrained')
    for j,name in enumerate(['GLMA-Full__hocbf','ablation_no_ltopo','ablation_mlp']):
        rr=summaries[name]['interp_sweep_episodes'];ax.plot([r['alpha'] for r in rr],[r['mean_speed'] for r in rr],marker='o',ms=3,color=PALETTE[j],label=name.replace('GLMA-Full__hocbf','Full').replace('ablation_',''))
    ax.set(xlabel='Care → Urgency text interpolation alpha',ylabel='Measured speed (m/s)');ax.legend()
    finish(fig,'continuous_interpolation','Additional real 5-point trajectory sweep; single sequence per config, no error bars invented.')
    previews=sorted(p for p in folder.glob('*.png') if p.name!='audit_contact_sheet.png')
    fig,axes=plt.subplots(5,2,figsize=(12,13))
    for ax,path in zip(axes.flat,previews):ax.imshow(plt.imread(path));ax.set_title(path.name,fontsize=9);ax.axis('off')
    fig.tight_layout();fig.savefig(folder/'audit_contact_sheet.png',dpi=120);plt.close(fig)
    return inventory

if __name__=='__main__':main()
