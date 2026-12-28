"""Deterministic visualization-only inference; no training or benchmark writes."""
import os
for k in ('HF_HUB_OFFLINE','TRANSFORMERS_OFFLINE','OPENBLAS_NUM_THREADS','OMP_NUM_THREADS'):os.environ[k]='1'
import json,hashlib
from pathlib import Path
import numpy as np,torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
from encoders.cache import FrozenCache
from baselines.factory import build_policy,planner,choose_action
from env.swarm_env import SwarmEnv
from core.metrics import load_aas
from train.train_ppo import atomic_json
ROOT=Path(__file__).resolve().parents[1];B=ROOT/'results/m3_full';O=B/'figures_final';O.mkdir(exist_ok=True)
C=['#0072B2','#D55E00','#009E73','#CC79A7','#E69F00'];torch.set_num_threads(1);torch.manual_seed(7)
cache=FrozenCache();plan=json.loads((B/'plan.json').read_text());W=load_aas(B/'shared/aas_calibration.npz');models={}
def load(key):
 if key not in models:
  path=B/'training'/key/'checkpoint.pt';s=torch.load(path,weights_only=False,map_location='cpu');p=build_policy(cache,s['config']['policy_kind'],s['config']['latent_dim'],s['config']['encoder_type']);p.load_state_dict(s['policy']);p.eval();models[key]=p
 return models[key]
full=load('GLMA-Full__hocbf');shared=torch.load(B/'shared/common_control.pt',weights_only=False,map_location='cpu')
def rollout(label,method,key,scene,prompt,shield=True,lag=0,switch=False,switch_tick=700):
 p=load(key) if key else None;control=p if method=='GLMA-Full' else build_policy(cache)
 if method!='GLMA-Full':
  for n in ('adapter','margin','actuator'):getattr(control,n).load_state_dict(shared[n])
 ctrl=planner(cache,method)
 e=SwarmEnv(cache,control.adapter,control.margin,control.actuator,scene,prompt,shield=shield,max_steps=1400,evaluation_map=W,action_gain=1.1,a_slew_max=.8,a_track_margin=.5,latent_semantics=method=='GLMA-Full',sensor_lag=lag)
 # Exact saved paired seed, fixed before observing replay outcomes.
 seed=42000;obs,_=e.reset(seed=seed);hs=[];track=[];sw=[]
 with torch.no_grad():
  while not e.finished:
   a=choose_action(method,ctrl,p,obs,e,True)
   if switch and e.tick>=switch_tick and not sw:
    d=e.propose_semantics(15);sw.append({'tick':e.tick,'accepted':d.accepted,'reason':d.reason})
   for j in range(4):
    tick=e.tick;obs,_,term,trunc,_=e.step(a,observe=j==3)
    if e.tick>tick:
     h=e.solver.barriers(e.states,e.obstacles,e.semantic.delta).h;hs.append(float(h.min()));track.append(max(e.tracking_errors[-5:]))
    if term or trunc:break
 positions=np.array(e.positions);v=np.array(e.velocities);acc=np.diff(v,axis=0)/e.dt;jerk=np.linalg.norm(np.diff(acc,axis=0)/e.dt,axis=-1).mean(1)
 return {'label':label,'method':method,'checkpoint':key,'scene':scene,'prompt':prompt,'seed':seed,'shield':shield,'dt':e.dt,'positions':positions.tolist(),'velocities':v.tolist(),'speed':np.linalg.norm(v,axis=-1).mean(1).tolist(),'height':(-positions[:,:,2].mean(1)).tolist(),'jerk':jerk.tolist(),'h_min':hs,'tracking_max':track,'switch':sw,'shapes':[{'kind':s.kind,'center':s.center,'size':s.size,'human':s.human} for s in e.shapes],'metrics':e.episode_metrics()}
path=O/'extracted_traces.json'
if path.exists():data=json.loads(path.read_text())
else:
 specs=[('lab_full','GLMA-Full','GLMA-Full__hocbf','cluttered_lab',12,True,0,False),('lab_mlp','GLMA-Full','ablation_mlp','cluttered_lab',12,True,0,False),('lab_APF','APF',None,'cluttered_lab',12,False,0,False),('lab_ORCA','ORCA',None,'cluttered_lab',12,False,0,False),('gantry_full','GLMA-Full','GLMA-Full__hocbf','nonconvex_gantry',12,True,0,False),('gantry_SFM','SFM',None,'nonconvex_gantry',12,False,0,False),('lag_full','GLMA-Full','GLMA-Full__hocbf','hospital_wards_0',12,True,.5,False),('lag_SFM','SFM',None,'hospital_wards_0',12,False,.5,False),('PPO_off','PPO+CBF','PPO+CBF__trained','hospital_wards_0',0,False,0,False),('Urgency','GLMA-Full','GLMA-Full__hocbf','hospital_wards_0',0,True,0,False),('Safety','GLMA-Full','GLMA-Full__hocbf','hospital_wards_0',1,True,0,False),('Care','GLMA-Full','GLMA-Full__hocbf','hospital_wards_0',2,True,0,False),('switch','GLMA-Full','GLMA-Full__hocbf','hospital_wards_0',12,True,0,True)]
 data={'scope':'Visualization-only deterministic replay, seed42000; not added to benchmark or significance tests. No retraining. Replay outcomes need not equal aggregate outcomes.','traces':{}}
 for spec in specs:data['traces'][spec[0]]=rollout(*spec);print('Replay',spec[0],flush=True)
 data['latents']={}
 with torch.no_grad():
  for key in ['GLMA-Full__hocbf','ablation_no_ltopo']:
   p=load(key);x=torch.stack([cache.context(i,'hospital_wards_0') for i in range(len(cache.data['text']))]);z=p.adapter(x);data['latents'][key]={'raw':z.tolist(),'conditioned':p.condition_latent(z).tolist(),'prompt_ids':list(range(len(x)))}
 data['checkpoint_sha256']={key:hashlib.sha256((B/'training'/key/'checkpoint.pt').read_bytes()).hexdigest() for key in models};atomic_json(path,data)
if 'switch_visualization' not in data['traces']:
 data['traces']['switch_visualization']=rollout('switch_visualization','GLMA-Full','GLMA-Full__hocbf','hospital_wards_0',12,True,0,True,250)
 data['traces']['switch_visualization']['scope']='Additional visualization-only proposal at tick250 (5s); distinct from the benchmark tick700 protocol.'
 atomic_json(path,data)
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':8,'axes.labelsize':8,'axes.titlesize':9,'legend.fontsize':7,'pdf.fonttype':42,'axes.spines.top':False,'axes.spines.right':False})
def save(fig,name):
 fig.savefig(O/(name+'.pdf'),bbox_inches='tight',metadata={'CreationDate':None,'ModDate':None});fig.savefig(O/(name+'.png'),dpi=300,bbox_inches='tight');plt.close(fig)
def traj(ax,key,title):
 r=data['traces'][key];p=np.array(r['positions'])
 for i in range(5):ax.plot(p[:,i,0],p[:,i,1],-p[:,i,2],color=C[i],lw=1)
 for s in r['shapes']:
  center=np.array(s['center']);center[2]*=-1
  if s['kind']=='box':
   half=np.array(s['size']);verts=np.array([center+half*np.array(v) for v in [(-1,-1,-1),(-1,-1,1),(-1,1,-1),(-1,1,1),(1,-1,-1),(1,-1,1),(1,1,-1),(1,1,1)]]);faces=[[verts[j] for j in ids] for ids in [(0,1,3,2),(4,5,7,6),(0,1,5,4),(2,3,7,6),(0,2,6,4),(1,3,7,5)]];ax.add_collection3d(Poly3DCollection(faces,alpha=.10,facecolor='grey',edgecolor='grey',linewidth=.3))
  else:
   theta=np.linspace(0,2*np.pi,18);radius=s['size'][0]
   if s['kind']=='sphere':
    phi=np.linspace(0,np.pi,9);xx=center[0]+radius*np.outer(np.cos(theta),np.sin(phi));yy=center[1]+radius*np.outer(np.sin(theta),np.sin(phi));zz=center[2]+radius*np.outer(np.ones(len(theta)),np.cos(phi))
   else:
    zz=np.tile(np.linspace(center[2]-s['size'][1],center[2]+s['size'][1],5),(len(theta),1));xx=center[0]+radius*np.cos(theta)[:,None]*np.ones((1,5));yy=center[1]+radius*np.sin(theta)[:,None]*np.ones((1,5))
   ax.plot_wireframe(xx,yy,zz,color='grey',alpha=.25,linewidth=.4)
 ax.set(xlabel='x (m)',ylabel='y (m)',zlabel='Height (m)',title=title,zlim=(0,3.4));ax.view_init(25,-60)
fig,axes=plt.subplots(1,2,figsize=(6.4,2.8),layout='constrained')
for ax,key,title in zip(axes,['GLMA-Full__hocbf','ablation_no_ltopo'],['(a) Full adapter PCA','(b) Without topology PCA']):
 z=np.array(data['latents'][key]['raw']);mu=z[:3].mean(0);_,_,vh=np.linalg.svd(z[:3]-mu,full_matrices=False);xy=(z-mu)@vh[:2].T;ax.scatter(xy[3:,0],xy[3:,1],s=7,color='#999999',alpha=.5)
 for i,name in enumerate(['Urgency','Safety','Care']):ax.scatter(*xy[i],s=25,color=C[i],label=name)
 ax.set(xlabel='PC1 (training-anchor fit)',ylabel='PC2',title=title);ax.legend()
save(fig,'Generated_image-3')
fig=plt.figure(figsize=(7.1,2.7),layout='constrained')
for i,key in enumerate(['lab_APF','lab_mlp','lab_full']):traj(fig.add_subplot(1,3,i+1,projection='3d'),key,['(a) APF, unshielded','(b) MLP, shielded','(c) Full, shielded'][i])
save(fig,'fig2_3d_comparison')
fig=plt.figure(figsize=(6.4,2.9),layout='constrained')
for i,key in enumerate(['gantry_SFM','gantry_full']):traj(fig.add_subplot(1,2,i+1,projection='3d'),key,['(a) SFM, unshielded','(b) Full, shielded'][i])
save(fig,'5.6-6')
fig,axes=plt.subplots(1,3,figsize=(7.1,2.6),layout='constrained')
for key,col,name in [('lag_full',C[0],'Full'),('lag_SFM',C[1],'SFM')]:
 r=data['traces'][key]
 for ax,var,offset in zip(axes,['speed','jerk','h_min'],[0,2,1]):y=r[var];ax.plot((np.arange(len(y))+offset)*r['dt'],y,color=col,label=name)
for ax,label in zip(axes,['Mean speed (m/s)','Mean jerk (m/s³)','Minimum barrier h (m²)']):ax.set(xlabel='Time (s)',ylabel=label)
axes[0].legend();save(fig,'5.6-5')
fig,axes=plt.subplots(1,3,figsize=(7.1,2.5),layout='constrained')
for j,(var,label) in enumerate([('speed','Mean speed (m/s)'),('height','Mean height (m)'),('jerk','Mean jerk (m/s³)')]):
 for i,key in enumerate(['Urgency','Safety','Care']):r=data['traces'][key];axes[j].plot(np.arange(len(r[var]))*r['dt'],r[var],color=C[i],label=key)
 axes[j].set(xlabel='Time (s)',ylabel=label)
axes[0].legend();save(fig,'5.6-7')
fig=plt.figure(figsize=(7.1,2.7),layout='constrained')
for i,key in enumerate(['PPO_off','Urgency','Care']):traj(fig.add_subplot(1,3,i+1,projection='3d'),key,['(a) PPO+CBF policy, shield off','(b) Full: Urgency','(c) Full: Care'][i])
save(fig,'5.6-8')
fig,axes=plt.subplots(1,2,figsize=(6.4,2.7),layout='constrained');r=data['traces']['switch_visualization']
for ax,var,label in zip(axes,['h_min','tracking_max'],['Minimum barrier h (m²)','Acceleration tracking error (m/s²)']):
 ax.plot((np.arange(len(r[var]))+1)*r['dt'],r[var],color=C[0]);ax.set(xlabel='Time (s)',ylabel=label)
 for event in r['switch']:ax.axvline(event['tick']*r['dt'],color=C[1],ls='--',label='Proposal')
axes[1].axhline(plan['a_track_margin'],color=C[1],ls=':',label='Tracking margin');axes[1].legend();save(fig,'semantic_switch')
# Existing data-only finalized metric panels are preserved, without replay mixing.
import shutil
for name in ['robustness_heatmap_clean','5.6-9_clean','continuous_interpolation','m333_convergence']:
 for ext in ['pdf','png']:shutil.copy2(B/'figures'/f'{name}.{ext}',O/f'{name}.{ext}')
print('Final figures:',len(list(O.glob('*.pdf'))),flush=True)
