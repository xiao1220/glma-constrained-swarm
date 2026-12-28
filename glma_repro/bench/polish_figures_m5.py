"""Redraw four affected figure assets from saved arrays; no model execution."""
import os
for k in ('HF_HUB_OFFLINE','TRANSFORMERS_OFFLINE','OPENBLAS_NUM_THREADS','OMP_NUM_THREADS'):os.environ[k]='1'
import json,shutil
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
R=Path(__file__).resolve().parents[1];D=R/'results/m3_full';O=D/'figures_final';eff=json.loads((D/'M5_EFFICIENCY_AUDIT.json').read_text());data=json.loads((O/'extracted_traces.json').read_text());stats=json.loads((D/'M4A_AUDIT_REPORT.json').read_text());backup=Path(json.loads(Path('/tmp/m5_before.json').read_text())['backup'])
for n in ['Generated_image-3','5.6-9_clean','continuous_interpolation','5.6-5']:
 for ext in ['pdf','png']:shutil.copy2(O/f'{n}.{ext}',backup/f'{n}.{ext}')
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.titlesize':10,'axes.labelsize':10,'legend.fontsize':8,'pdf.fonttype':42,'axes.spines.top':False,'axes.spines.right':False})
C=['#0072B2','#D55E00','#009E73']
def save(fig,n):
 fig.savefig(O/f'{n}.pdf',bbox_inches='tight',metadata={'CreationDate':None,'ModDate':None});fig.savefig(O/f'{n}.png',dpi=300,bbox_inches='tight');plt.close(fig)
fig,axes=plt.subplots(1,2,figsize=(6.4,2.8),layout='constrained')
for ax,key,name,lab in zip(axes,['GLMA-Full__hocbf','ablation_no_ltopo'],['GLMA-Full','w/o L_topo'],['(a) Full',r'(b) w/o $\mathcal{L}_{\mathrm{topo}}$']):
 z=np.array(data['latents'][key]['raw']);mu=z[:3].mean(0);_,_,vh=np.linalg.svd(z[:3]-mu,full_matrices=False);xy=(z-mu)@vh[:2].T
 ax.scatter(xy[3:,0],xy[3:,1],s=7,c='#999999',alpha=.5)
 for i,anchor in enumerate(['Urgency','Safety','Care']):ax.scatter(*xy[i],color=C[i],label=anchor,s=20)
 loss=eff['methods'][name]['final_L_topo'];aas=stats['config_statistics'][key]['AAS']['mean']
 ax.set_title(lab+'\n'+rf'$\mathcal{{L}}_{{\mathrm{{topo}}}}={loss:.5f}$; AAS ${aas:+.3f}$',fontsize=9)
 ax.set(xlabel='PC1 (training-anchor fit)',ylabel='PC2');ax.legend(loc='best',fontsize=6.5)
save(fig,'Generated_image-3')
fig,axes=plt.subplots(1,2,figsize=(6.4,2.7),layout='constrained');rr=[json.loads(p.read_text()) for p in sorted((D/'configs/semantic_intensity_50/episodes').glob('*.json'))];levels=sorted({r['prompt_id'] for r in rr});xs=np.arange(1,51)
ax2=axes[0].twinx()
for ax,key,label,color in [(axes[0],'mean_speed','Speed (m/s)',C[0]),(ax2,'vertical_clearance','Height (m)',C[1])]:
 y=np.array([[r['metrics'][key] for r in rr if r['prompt_id']==i] for i in levels]);mean=y.mean(1);sem=y.std(1,ddof=1)/np.sqrt(y.shape[1])*1.96;ax.plot(xs,mean,c=color);ax.fill_between(xs,mean-sem,mean+sem,color=color,alpha=.12);ax.set_ylabel(label,color=color);ax.tick_params(axis='y',colors=color)
axes[0].set(xlabel='Literal numeral level',title='(a) Numeral response')
rr=[json.loads(p.read_text()) for p in sorted((D/'configs/contradictory_prompts/episodes').glob('*.json'))]
for j,prompt in enumerate([15,16]):
 w=np.array([r['metrics']['semantic_weights'] for r in rr if r['prompt_id']==prompt]);axes[1].bar(np.arange(3)+(j-.5)*.32,w.mean(0),.32,yerr=w.std(0,ddof=1),label=f'Prompt {prompt}',color=C[j])
axes[1].set(xticks=np.arange(3),xticklabels=[r'$\omega_0$',r'$\omega_1$',r'$\omega_2$'],ylabel=r'Observed $\omega$',ylim=(0,1),title='(b) Contradictory prompts');axes[1].legend();save(fig,'5.6-9_clean')
fig,ax=plt.subplots(figsize=(4,2.7),layout='constrained')
for j,(key,label) in enumerate([('GLMA-Full__hocbf','Full'),('ablation_no_ltopo',r'w/o $\mathcal{L}_{\mathrm{topo}}$'),('ablation_mlp','MLP')]):
 rr=json.loads((D/'configs'/key/'summary.json').read_text())['interp_sweep_episodes'];ax.plot([r['alpha'] for r in rr],[r['mean_speed'] for r in rr],marker='o',ms=3,label=label,color=C[j])
ax.set(xlabel=r'Care $\rightarrow$ Urgency interpolation $\alpha$',ylabel='Measured speed (m/s)');ax.legend();save(fig,'continuous_interpolation')
fig,axes=plt.subplots(1,3,figsize=(6.4,2.6),layout='constrained')
for key,col,name in [('lag_full',C[0],'Full'),('lag_SFM',C[1],'SFM')]:
 r=data['traces'][key]
 for ax,var,offset in zip(axes,['speed','jerk','h_min'],[0,2,1]):ax.plot((np.arange(len(r[var]))+offset)*r['dt'],r[var],color=col,label=name)
for ax,label in zip(axes,['Mean speed (m/s)',r'Mean jerk (m/s$^3$)',r'Minimum barrier $h$ (m$^2$)']):ax.set(xlabel='Time (s)',ylabel=label);ax.locator_params(axis='x',nbins=4)
axes[0].legend();save(fig,'5.6-5');print('Four figures polished')
