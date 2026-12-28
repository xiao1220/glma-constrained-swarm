"""Offline PPO+topology, complete-episode updates, immutable AAS calibration.
Pilot development seeds are separate from the 50 final benchmark seeds.
"""
import os
for name in ('HF_HUB_OFFLINE','TRANSFORMERS_OFFLINE','OPENBLAS_NUM_THREADS','OMP_NUM_THREADS'):os.environ[name]='1'
import argparse,json,platform,hashlib,contextlib,copy
from pathlib import Path
from time import perf_counter
import importlib.metadata
import numpy as np
import torch
from core.manifold import topology_loss
from core.metrics import AASCalibration,load_aas
from encoders.cache import FrozenCache
from env.geometry import DOMAINS
from env.swarm_env import SwarmEnv,write_eval_manifest
from models.glma_policy import GLMAPolicy
from baselines.factory import build_policy
ROOT=Path(__file__).resolve().parents[1]

def _to_jsonable(obj):
    """Normalize supported numeric containers without weakening strict JSON."""
    if isinstance(obj,torch.Tensor):return _to_jsonable(obj.detach().cpu().tolist())
    if isinstance(obj,np.ndarray):return _to_jsonable(obj.tolist())
    if isinstance(obj,np.bool_):return bool(obj)
    if isinstance(obj,np.integer):return int(obj)
    if isinstance(obj,np.floating):return float(obj)
    if isinstance(obj,Path):return str(obj)
    if isinstance(obj,dict):return {_to_jsonable(k):_to_jsonable(v) for k,v in obj.items()}
    if isinstance(obj,(list,tuple)):return [_to_jsonable(v) for v in obj]
    return obj

def atomic_json(path,value):
    # Serialize BEFORE opening a temporary file: NaN/Inf or unsupported objects
    # cannot damage a previous successful result.
    payload=json.dumps(_to_jsonable(value),indent=2,allow_nan=False,sort_keys=True)+'\n'
    path=Path(path);tmp=path.with_suffix(path.suffix+'.tmp')
    tmp.write_text(payload);tmp.replace(path)


def tensors(obs):return {k:torch.as_tensor(v,dtype=torch.float32) for k,v in obs.items()}

def flatten_agent_batch(batch):
    t,n=batch['proprio'].shape[:2]
    return {k:(v[:,None,:].expand(t,n,-1).reshape(t*n,-1) if k=='context'
               else v.reshape(t*n,1,*v.shape[2:])) for k,v in batch.items()}

def curriculum_scale(episode,enabled):
    return max(0.,1.-episode/25.) if enabled else 0.


def make_env(cache,policy,args,scene_id,prompt_id,evaluation_map=None,max_steps=None,curriculum=0.):
    return SwarmEnv(cache,policy.adapter,policy.margin,policy.actuator,scene_id,prompt_id,
        args.modality,args.no_llm,not args.no_shield,max_steps or args.max_steps,evaluation_map=evaluation_map,
        action_gain=args.action_gain,semantic_weight=args.semantic_weight,training_curriculum=curriculum,a_track_margin=getattr(args,'a_track_margin',.45),a_slew_max=args.a_slew_max,latent_semantics=args.latent_semantics)

def calibrate_aas(cache,policy,args,outdir):
    """Freeze W_eval using actual training-anchor trajectories; no test data.
    Fixed 48-step calibration is retained as an explicit common protocol. Its
    extrapolation to long trajectories is reported, never hidden by re-fitting.
    """
    descriptions=[];trajectory_paths=[];all_behavior=[]
    for anchor in range(3):
        env=make_env(cache,policy,args,'hospital_wards_0',anchor,max_steps=24);env.reset(seed=700+anchor)
        for t in range(24):
            action=np.tile(([0.,1.,0.] if anchor==0 else [0.,-.8,-.5] if anchor==1 else [0.,-.4,.35*np.sin(t/12)]),(5,1))
            _,_,term,trunc,_=env.step(action)
            if term or trunc:break
        if env.collision or env.shield_failure:raise RuntimeError('AAS training-anchor calibration failed')
        all_behavior.extend(env.behavior);descriptions.append(np.mean(env.behavior,axis=0));p=outdir/f'aas_anchor_{anchor}.npz'
        np.savez_compressed(p,positions=np.array(env.positions),behavior=np.array(env.behavior));trajectory_paths.append(str(p))
    B=np.array(descriptions);E=cache.data['eval_text'][:3]
    if np.linalg.matrix_rank(B)<3:raise RuntimeError('Rank-deficient AAS calibration')
    samples=np.array(all_behavior);mu=samples.mean(0);scale=samples.std(0);active=scale>1e-6;scale=np.where(active,scale,1.)
    emean=E.mean(0);design=(B-mu)/scale;design[:,~active]=0
    weights=np.linalg.lstsq(design,E-emean,rcond=None)[0].T;weights[:,~active]=0
    W=AASCalibration(weights,mu,scale,emean)
    np.savez_compressed(outdir/'aas_calibration.npz',W_eval=weights,behavior=B,reference=E,behavior_mean=mu,behavior_scale=scale,reference_mean=emean,training_behavior=samples)
    atomic_json(outdir/'aas_calibration.json',{'scope':'Training-only controller calibration, fixed before training/evaluation.','prompt_ids':[0,1,2],'seeds':[700,701,702],
        'rank':int(np.linalg.matrix_rank(B)),'condition_number':float(np.linalg.cond(B)),
        'behavior_features':['mean_speed_m_s','mean_ground_height_m_div_3','mean_shape_clearance_m_div_5','mean_jerk_m_s3_div_10'],
        'fit':'Training-anchor-only behavior standardization and RoBERTa anchor centering, then least squares; no outcome offsets','zero_cosine_convention':'zero','calibration_residual':float(np.linalg.norm(((B-mu)/scale)@weights.T-(E-emean))),
        'horizon_steps':24,'active_behavior_features':active.tolist(),'trajectories':trajectory_paths,'limitation':'A short-anchor linear calibration is extrapolated on long navigation trajectories.'})
    return W

def semantic_phase(episode,history,warmup=75):
    prior=[r['episode'] for r in history if r.get('semantic_active',False)]
    recent=history[-10:]
    sr=np.mean([r['SR'] for r in recent]) if recent else 0.
    speed=np.mean([r['mean_speed'] for r in recent]) if recent else 0.
    authority=np.mean([r.get('ep_det_mag',0.) for r in recent]) if recent else 0.
    ready=len(recent)==10 and ((episode>=max(75,warmup) and sr>=.90 and authority>=.88 and speed>=.52) or (episode>=130 and sr>=.80))
    active=bool(prior or ready)
    return active,(episode-(prior[0] if prior else episode) if active else 0)


def stage1_rolling_decision(window,best_score):
    current=window[-1];sr=float(np.mean([r['SR'] for r in window]))
    det=float(current.get('ep_det_mag',0.))
    score=(sr>=1.,det,float(np.mean([r.get('ep_det_mag',0.) for r in window])),float(np.mean([r['mean_speed'] for r in window])))
    eligible=len(window)==10 and current['SR']==1. and sr>=.90
    if eligible and (best_score is None or score>tuple(best_score)):return 'save',score
    if best_score is not None and (current['SR'],det)<(1.,best_score[1]) and sr<.8:return 'restore',score
    return 'keep',score


def stage1_lr_multiplier(episode,window):
    return .5 if episode>=50 and len(window)==10 and np.mean([r['SR'] for r in window])>=.90 else 1.


def stage1_readiness_append(window,record,restored=False):
    if restored:return []
    return (window+[{'episode':record['episode'],'SR':record['SR'],'mean_speed':record['mean_speed'],'ep_det_mag':record['ep_det_mag']}])[-10:]


@contextlib.contextmanager
def measure_navigation_authority(policy,enabled):
    samples=[]
    if not enabled or not hasattr(policy,'modulate_navigation'):
        yield samples;return
    original=policy.modulate_navigation
    def measured(logits,*args,**kwargs):
        samples.append(float(torch.tanh(policy.NAVIGATION_GAIN*logits).detach().norm(dim=-1).mean()))
        return original(logits,*args,**kwargs)
    policy.modulate_navigation=measured
    try:yield samples
    finally:policy.modulate_navigation=original


def configure_training_stage(policy,semantic_active):
    """Stage1: original navigation/topology parameters. Stage2: head ONLY."""
    if not hasattr(policy,'_stage1_trainable_names'):
        policy._stage1_trainable_names={n for n,p in policy.named_parameters() if p.requires_grad and not n.startswith('semantic_head.')}
    for name,param in policy.named_parameters():
        enabled=name.startswith('semantic_head.') if semantic_active else name in policy._stage1_trainable_names
        param.requires_grad_(enabled)
        if not enabled:param.grad=None
    policy.train(not semantic_active) # Freeze stateful trunk layers/buffers too.
    if semantic_active and hasattr(policy,'training_anchor_contexts'):
        with torch.no_grad():
            policy.semantic_head._anchor_features=policy.condition_latent(policy.adapter(policy.training_anchor_contexts)).detach().clone()


def awr_weights(z,returns,beta_sim=12.,temperature=.6,w_max=20.):
    """Feature-only repeated-context baseline and density-balanced AWR weights. beta_sim is retained for config compatibility, not used by this exact-context estimator.
    Similarity grouping is soft: no cluster labels or prompt IDs are consumed.
    """
    if temperature<=0 or w_max<=0:raise ValueError('Positive AWR temperature/clip required')
    with torch.no_grad():
        # Frozen repeated contexts are identical to float precision. Conditioning
        # on them avoids treating cross-scene cosine neighbors as the same state.
        distances=(z[:,None,:]-z[None,:,:]).square().sum(-1)
        members=distances<=1e-10
        kernel=members.to(z.dtype)/members.sum(1,keepdim=True)
        baseline=kernel@returns
        advantage=returns-baseline
        raw=torch.exp((advantage/temperature).clamp(max=float(np.log(w_max))))
        local_mean=kernel@raw
        density=members.sum(1).to(z.dtype)
        weights=raw/local_mean.clamp_min(1e-12)/density.clamp_min(1e-12)
        return weights/weights.sum(),baseline


def awr_update(head,replay,beta_sim=12.,temperature=.6,w_max=20.,lambda_w=.01,steps=50):
    """Fixed-replay convex weighted regression; only this tiny head is optimized.
    Finite L-BFGS steps approximate the empirical optimum; growing data need not
    yield a flat optimum or any particular unseen-prompt generalization.
    """
    if not replay:raise ValueError('Empty AWR replay')
    if any(set(r)!={'z','ell','return'} for r in replay):raise ValueError('AWR records contain features, sampled logits, semantic return ONLY')
    z=torch.stack([r['z'].detach() for r in replay]);ell=torch.stack([r['ell'].detach() for r in replay]);returns=torch.tensor([r['return'] for r in replay],dtype=z.dtype)
    weights,baseline=awr_weights(z,returns,beta_sim,temperature,w_max)
    opt=torch.optim.LBFGS(head.parameters(),lr=1.,max_iter=steps,tolerance_grad=1e-7,tolerance_change=1e-10,line_search_fn='strong_wolfe')
    def objective():
        mu=head(z)
        return (weights*(mu-ell).square().sum(-1)).sum()+lambda_w*head.weight.square().sum()+.5*torch.relu(mu.abs()-2.4).square().mean()
    def closure():
        opt.zero_grad();loss=objective()
        if not torch.isfinite(loss):raise FloatingPointError('Nonfinite AWR loss')
        loss.backward();return loss
    before=float(objective().detach());prior=[q.detach().clone() for q in head.parameters()];opt.step(closure)
    # Damped policy iteration: a convex combination cannot increase this convex
    # fixed-replay objective relative to the previous head.
    with torch.no_grad():
        for q,old in zip(head.parameters(),prior):q.copy_(.60*old+.40*q)
    return {'loss_before':before,'loss_after':float(objective().detach()),'replay_size':len(replay),'baseline_rmse':float((returns-baseline).square().mean().sqrt())}


def fit_episodic_q(replay,ridge=.05):
    """Concave-in-action contextual bandit critic, fit only to measured replay.

    Ridge least squares with nonnegative shared quadratic damping is convex.
    No labels, calibration targets, or held-out observations are accepted.
    """
    from scipy.optimize import lsq_linear
    if not replay or any(set(r)!={'z','ell','return'} for r in replay):
        raise ValueError('Replay schema must be z, ell, return only')
    z=torch.stack([r['z'].detach().cpu() for r in replay]).double()
    omega=torch.sigmoid(torch.stack([r['ell'].detach().cpu() for r in replay]).double())
    returns=torch.tensor([r['return'] for r in replay],dtype=torch.float64)
    x=torch.cat([z,torch.ones(len(z),1,dtype=z.dtype)],-1)
    design=torch.cat([x,*[x*omega[:,k:k+1] for k in range(3)],-omega.square()],-1)
    A=design.numpy();y=returns.numpy();n=A.shape[1]
    augmented=np.concatenate([A,np.sqrt(ridge)*np.eye(n)])
    target=np.concatenate([y,np.zeros(n)])
    lower=np.full(n,-np.inf);lower[-3:]=0.
    fit=lsq_linear(augmented,target,bounds=(lower,np.full(n,np.inf)),tol=1e-10,max_iter=300)
    if not fit.success:raise RuntimeError('Episodic Q fit failed: '+fit.message)
    coeff=torch.from_numpy(fit.x.copy())
    return coeff,{'critic_rmse':float(np.sqrt(np.mean((A@fit.x-y)**2))),
                  'critic_design_rank':int(np.linalg.matrix_rank(A)),
                  'critic_design_columns':n,'critic_ridge':ridge}


def episodic_q(coeff,z,omega):
    x=torch.cat([z,torch.ones_like(z[...,:1])],-1)
    design=torch.cat([x,*[x*omega[...,k:k+1] for k in range(3)],-omega.square()],-1)
    return design@coeff.to(device=z.device,dtype=z.dtype)


def critic_dpg_update(head,replay,lambda_w=.01,steps=50):
    """Stateless fitted bandit critic + deterministic policy gradient ascent.

    Unseen actions are model extrapolations, not measured rewards. Empirical
    canonical evaluation must independently validate any proposed improvement.
    """
    coeff,diagnostics=fit_episodic_q(replay)
    z=torch.stack([r['z'].detach() for r in replay]).to(head.weight)
    opt=torch.optim.LBFGS(head.parameters(),lr=1.,max_iter=steps,
                         tolerance_grad=1e-7,tolerance_change=1e-10,line_search_fn='strong_wolfe')
    def objective():
        mu=head(z)
        return -episodic_q(coeff,z,torch.sigmoid(mu)).mean()+lambda_w*head.weight.square().sum()+.5*torch.relu(mu.abs()-2.2).square().mean()
    def closure():
        opt.zero_grad();loss=objective()
        if not torch.isfinite(loss):raise FloatingPointError('Nonfinite Critic-DPG objective')
        loss.backward();return loss
    before=float(objective().detach());opt.step(closure)
    return {**diagnostics,'loss_before':before,'loss_after':float(objective().detach()),
            'replay_size':len(replay),'algorithm':'episodic_critic_dpg'}


def begin_awr_episode(policy,context,sigma,epsilon,age):
    """Zero-centred symmetric broad collection, then a gradual mean-policy blend.
    Gaussian/antithetic sampling remains genuine; no semantic labels enter it.
    """
    with torch.no_grad():
        d,value=policy.episode_distribution(context,sigma)
        alpha=min(max((age-24)/48.,0.),1.)
        center=(1-alpha)*torch.zeros_like(d.mean)+alpha*d.mean
        sample=center+d.scale*epsilon
        lp=torch.distributions.Normal(center,d.scale).log_prob(sample).sum(-1)
    policy._episode_logits=sample.detach();policy._detach_episode=True
    return sample.detach(),lp.detach(),value.detach()


def semantic_ppo_record(policy,context,sample,old_logp,sigma,episode_return):
    with torch.no_grad():
        z=policy.condition_latent(policy.adapter(context)).detach().clone()
        mean=policy.semantic_head(z).detach().clone()
    return {'z':z,'ell':sample.detach().clone(),'old_logp':old_logp.detach().clone(),
            'old_mean':mean,'sigma':float(sigma),'return':float(episode_return)}


def training_anchor_projector(features):
    """Minimum-norm linear extension, using frozen training anchors ONLY.

    Null directions are unidentifiable from the anchors; Adam's coordinatewise
    preconditioning can introduce them even from zero initialization.
    """
    _,s,vh=torch.linalg.svd(features.detach().double(),full_matrices=False)
    rank=int((s>max(float(s.max())*1e-6,1e-8)).sum())
    return (vh[:rank].T@vh[:rank]).to(features)


def paired_semantic_ppo_update(head,optimizer,records,age,lr=.018,epochs=6,target_kl=.20,pair_adv_scale=10.,anchor_features=None):
    if len(records)!=12:raise ValueError('Exactly six complete antithetic pairs required')
    schema={'z','ell','old_logp','old_mean','sigma','return'}
    if any(set(r)!=schema for r in records):raise ValueError('Feature-only paired PPO record required')
    z=torch.stack([r['z'] for r in records]);ell=torch.stack([r['ell'] for r in records])
    old_mean=torch.stack([r['old_mean'] for r in records]);old_lp=torch.stack([r['old_logp'] for r in records])
    sigma=z.new_tensor([r['sigma'] for r in records])[:,None]
    for i in range(0,12,2):
        if not torch.equal(z[i],z[i+1]) or not torch.equal(old_mean[i],old_mean[i+1]) or sigma[i]!=sigma[i+1]:raise ValueError('Pairs must share frozen context, sampling mean and sigma')
    adv=paired_semantic_advantages(z.new_tensor([r['return'] for r in records]),pair_adv_scale)
    anchors=anchor_features if anchor_features is not None else getattr(head,'_anchor_features',None)
    projector=training_anchor_projector(anchors).to(head.weight) if anchors is not None else None
    def project():
        if projector is not None:
            with torch.no_grad():head.weight.copy_(head.weight@projector)
    project()
    for group in optimizer.param_groups:group['lr']=lr*semantic_lr_multiplier(age)
    def distribution():return torch.distributions.Normal(head(z),sigma)
    scales=[];kl=0.;clip=0.
    for _ in range(epochs):
        d=distribution();lp=d.log_prob(ell).sum(-1);ratio=(lp-old_lp).exp()
        loss=-torch.minimum(ratio*adv,ratio.clamp(.8,1.2)*adv).mean()+semantic_logit_regularization(d.mean)
        optimizer.zero_grad();loss.backward()
        scale,kl=semantic_optimizer_step(optimizer,list(head.parameters()),distribution,old_mean,semantic_kl_limit(age,target_kl),project);scales.append(scale)
        with torch.no_grad():clip=float(((distribution().log_prob(ell).sum(-1)-old_lp).exp().sub(1).abs()>.2).float().mean())
    return {'epochs':epochs,'kl':kl,'step_scales':scales,'clip_fraction':clip,'logit_delta':float((head(z)-old_mean).detach().abs().mean())}


def active_cosine(age,start,end):
    phase=min(max((age-start)/(end-start),0.),1.)
    return .5*(1.+np.cos(np.pi*phase))


def semantic_lr_multiplier(age):
    """Full LR through active age72; cosine to .005 at120, then fixed floor."""
    return .005+.995*active_cosine(age,72.,120.)


def semantic_kl_limit(age,maximum=.20):
    if maximum<=0:return maximum
    floor=min(.01,maximum)
    return floor+(maximum-floor)*active_cosine(age,72.,120.)


def semantic_exploration_sigma(age):
    return .90-.60*min(max(age/120.,0.),1.)


def navigation_tail_multiplier(age,active):
    return 0. if active else 1.


def navigation_lr_multiplier(episode,budget,age=0,active=False):
    """Full Stage1 navigation LR; no navigation optimization in Stage2."""
    return 0. if active else 1.


def semantic_logit_regularization(logits):
    # Soft outer band preserves gradients; no hard saturation/clipping map.
    return 1e-5*logits.square().mean()+0.5*torch.relu(logits.abs()-2.4).square().mean()


def semantic_gaussian_kl(distribution,old_mean):
    # Collection and update use the same fixed per-record Gaussian sigma.
    return (.5*((distribution.mean-old_mean)/distribution.scale).square().sum(-1)).mean()


def semantic_optimizer_step(optimizer,parameters,distribution_fn,old_mean,max_kl,project=None):
    """Backtrack only the optimizer proposal; keep the clipped PPO objective.
    An accepted interpolation is the same Adam direction at a smaller step size.
    Rejecting all proposals restores parameters AND optimizer moments.
    """
    params=[p for p in parameters if p.grad is not None]
    before=[p.detach().clone() for p in params]
    state=copy.deepcopy(optimizer.state_dict())
    optimizer.step()
    if project is not None:project()
    proposal=[p.detach().clone() for p in params]
    with torch.no_grad():
        for scale in [1.,.5,.25,.125,.0625,.03125,.015625,.0078125]:
            for p,a,b in zip(params,before,proposal):p.copy_(a+scale*(b-a))
            kl=float(semantic_gaussian_kl(distribution_fn(),old_mean))
            if np.isfinite(kl) and (max_kl<=0 or kl<=max_kl):return scale,kl
        for p,a in zip(params,before):p.copy_(a)
        optimizer.load_state_dict(state)
        return 0.,float(semantic_gaussian_kl(distribution_fn(),old_mean))


def orthogonal_gaussian_directions(generator=None):
    """Three dependent directions, each marginally standard Gaussian.
    A Haar orthonormal frame times an independent chi(3) radius yields isotropic
    empirical covariance. Pair each row with its negative on identical context.
    """
    q,r=torch.linalg.qr(torch.randn(3,3,generator=generator))
    q=q*torch.sign(torch.diag(r))[None,:]
    return q*torch.randn(3,generator=generator).norm()


def completion_style_return(components,arrival_rate,collision,mean_speed=None,intent_weights=None):
    """Undiscounted physical style credit, gated by actual arrivals/safety.
    No route-progress, terminal, calibration or evaluation-score terms enter it.
    """
    score=.1*float(arrival_rate)*float(not collision)*sum(float(r.get('semantic_cost',0.)) for r in components)
    if mean_speed is not None:
        if intent_weights is None:raise ValueError('Training embedding intent weights required')
        # Whole-episode speed bands are not instantaneous cruise-speed targets.
        # Multiplicative physical tracking cost preserves zero credit on failure.
        target=np.array([.78,.54,.43]);band=np.array([.22,.06,.14])
        error=(float(mean_speed)-target)/band
        cost=float(np.dot(np.asarray(intent_weights),np.sqrt(1+error**2)-1))
        score/=1+4*cost
    return score


def paired_semantic_advantages(returns,scale=10.):
    """Pair-centred score-function credit; fixed scaling, no mixed-intent z-score.
    Adjacent antithetic trials share context/geometry/seed and sigma. At the
    sampling policy the common pair baseline cancels from their opposite scores.
    """
    r=torch.as_tensor(returns)
    if r.numel()%2:raise ValueError('Only complete antithetic pairs can update')
    pairs=r.reshape(-1,2)
    return ((pairs-pairs.mean(-1,keepdim=True))/scale).reshape_as(r)


def discounted_episode_return(rewards,gamma):
    return float(sum(np.mean(r)*gamma**t for t,r in enumerate(rewards)))


def gae(rewards,values,bootstrap,terminated,gamma=.99,lam=.95):
    rewards=np.asarray(rewards,dtype=np.float32);values=np.asarray(values,dtype=np.float32);bootstrap=np.asarray(bootstrap,dtype=np.float32)
    adv=np.zeros_like(rewards,dtype=np.float32);carry=np.zeros_like(bootstrap);next_value=bootstrap
    for t in reversed(range(len(rewards))):
        mask=0. if terminated[t] else 1.;delta=rewards[t]+gamma*next_value*mask-values[t]
        carry=delta+gamma*lam*mask*carry;adv[t]=carry;next_value=values[t]
    return adv,adv+np.asarray(values,dtype=np.float32)

def evaluate(cache,policy,args,W,manifest):
    rows=[];count=0;start=perf_counter()
    for i in range(args.eval_episodes):
        offsets=(0,17,34);counts=(17,17,16);index=offsets[i%3]+(i//3)%counts[i%3];spec=manifest['episodes'][index].copy()
        if args.development_eval:spec.update(seed=31000+i//3,prompt_id=i%3,scene_id=DOMAINS[(i//3)%3]+'_0')
        env=make_env(cache,policy,args,spec['scene_id'],spec['prompt_id'],W,max_steps=getattr(args,'dev_max_steps',None));obs,_=env.reset(seed=spec['seed'])
        decision=0
        while not env.finished:
            with torch.no_grad():action,_,_=policy.act(tensors(obs),deterministic=True)
            decision+=1
            for _ in range(args.action_repeat):
                obs,_,term,trunc,info=env.step(action.numpy(),observe=(not getattr(args,'decision_observations',False) or _==args.action_repeat-1));count+=1
                if term or trunc:break
        row=env.episode_metrics();row.update(seed=spec['seed'],policy_decisions=decision);rows.append(row)
    wall=perf_counter()-start
    keys=('SR','CR','SCS','AAS','normalized_jerk','step_latency_ms','qp_latency_ms','goal_distance_mean','mean_speed','vertical_clearance','a_tracking_mean','a_tracking_p95','a_tracking_max','h_min')
    means={k:float(np.mean([r[k] for r in rows if r[k] is not None])) if any(r[k] is not None for r in rows) else None for k in keys}
    return {'episodes':rows,'metrics':means,'steps':count,'wall_seconds':wall,'shield_failures':sum(r['shield_failure'] for r in rows)}

def run(args):
    torch.set_num_threads(1)
    if torch.__version__.split('+')[0]!='2.5.1':raise RuntimeError('Torch 2.5.1 required')
    torch.manual_seed(args.seed);np.random.seed(args.seed);outdir=Path(args.output);outdir.mkdir(parents=True,exist_ok=True)
    if (outdir/'checkpoint.pt').exists() and not args.resume:raise FileExistsError('Run exists; use --resume or a new directory')
    cache=FrozenCache();manifest=json.loads((ROOT/'assets'/'eval_manifest.json').read_text())
    policy=build_policy(cache,args.policy_kind,args.latent_dim,args.encoder_type).cpu()
    if args.common_control and args.policy_kind!='GLMA-Full':
        common=torch.load(args.common_control,map_location='cpu',weights_only=False)
        for name in ('adapter','margin','actuator'):getattr(policy,name).load_state_dict(common[name])
    fast=list(policy.goal_actor.parameters()) if hasattr(policy,'goal_actor') else []
    semantic=list(policy.semantic_head.parameters()) if hasattr(policy,'semantic_head') else []
    fast=[p for p in fast if p.requires_grad];semantic=[p for p in semantic if p.requires_grad]
    critic=list(policy.critic.parameters())+(list(policy.episode_critic.parameters()) if hasattr(policy,'episode_critic') else []);ids={id(p) for p in fast+semantic+critic}
    optimizer=torch.optim.Adam([{'params':[p for p in policy.parameters() if p.requires_grad and id(p) not in ids],'lr':3e-4},
                               {'params':fast,'lr':9e-4},{'params':[p for p in semantic if p.ndim>1],'lr':args.semantic_lr,'weight_decay':1e-5},{'params':[p for p in semantic if p.ndim==1],'lr':args.semantic_lr},{'params':critic,'lr':9e-4,'constant_lr':True}])
    semantic_optimizer=torch.optim.Adam(semantic,lr=args.semantic_lr) if semantic else None
    for group in optimizer.param_groups:group['initial_lr']=group['lr']
    topo_enabled=args.policy_kind=='GLMA-Full' and not args.no_ltopo
    config={**{k:v for k,v in vars(args).items() if k!='progress_callback'},'stage1_protocol':'authority_window_v33b','shield_interface':'paired_onpolicy_v31b_anchor_span','device':'cpu','hardware':{'platform':platform.platform(),'machine':platform.machine(),'cpu_count':os.cpu_count()},
        'versions':{k:importlib.metadata.version(k) for k in ('torch','numpy','scipy','osqp','gymnasium','transformers','pillow')},
        'lr':3e-4,'gamma_per_decision':getattr(args,'gamma',.99),'gae_lambda':getattr(args,'gae_lambda',.95),'ppo_clip':.2,'physics_dt':.02,'offline':True,
        'adapter':{'dims':[cache.input_dim,32,args.latent_dim],'spectral_caps':[.9,.9],'certificate':policy.adapter.certificate()},
        'architecture':str(policy),'frozen_cache_sha256':cache.manifest['cache_sha256'],'parameter_count':sum(p.numel() for p in policy.parameters()),
        'protocol_notes':['Native 6-DOF RK4, not recovered manuscript results.','Shared learned actors command velocity directly; no goal autopilot.',
          'Navigation PPO excludes style; semantic PPO uses arrival-gated episodic style only.',
          'Stage1 mature navigation; Stage2 frozen trunk with 12-episode on-policy antithetic paired PPO. Legacy replay algorithms are not used. Pair batch, Adam and RNG states are checkpointed.',
          'Actor observations may repeat; HO-CBF and physics still run every 0.02 s.','Adapter/margin fixed within complete episodes; PPO updates between episodes.',
          'AAS never enters reward; training-text anchor weights modulate actual distance, proximity and jerk costs.',
          'Optional start curriculum is training-only; canonical test starts, goals and success thresholds unchanged.',
          'Data fraction is on-policy rollout budget fraction, not a claim of offline-label efficiency.']}
    if not (outdir/'train_config.json').exists():atomic_json(outdir/'train_config.json',config)
    if args.aas_calibration:
        W=load_aas(args.aas_calibration)
    elif args.resume and (outdir/'aas_calibration.npz').exists():
        W=load_aas(outdir/'aas_calibration.npz')
    else:W=calibrate_aas(cache,policy,args,outdir)
    probe_context,probe_reference=cache.topology_batch('hospital_wards_0',args.modality,args.no_llm,args.data_fraction)
    def probe():
        with torch.no_grad():return float(topology_loss(policy.adapter(probe_context),probe_reference,args.beta)) if args.policy_kind=='GLMA-Full' else None
    initial=probe();history=[];topo_values=[initial];steps=0;first_episode=0;prior_wall=0.;initial_eval=None;semantic_buffer=[];semantic_replay=[];pending_pair=None;epsilon_queue=[];pending_navigation=None;training_stage=1;stage2_started_episode=None;stage1_best=None;stage1_window=[]
    checkpoint=outdir/'last.pt'
    if args.resume and checkpoint.exists():
        saved=torch.load(checkpoint,map_location='cpu',weights_only=False)
        if saved['config'].get('shield_interface')!='paired_onpolicy_v31b_anchor_span':raise ValueError('Incompatible motor-space checkpoint; use a clean run directory')
        if saved['config'].get('stage1_protocol')!='authority_window_v33b':raise ValueError('Stage1 protocol changed; use a fresh run directory')
        if saved['cache_sha256']!=cache.manifest['cache_sha256']:raise ValueError('Resume cache changed')
        policy.load_state_dict(saved['policy']);optimizer.load_state_dict(saved['optimizer']);
        if semantic_optimizer is not None:semantic_optimizer.load_state_dict(saved['semantic_optimizer'])
        torch.set_rng_state(saved['torch_rng']);np.random.set_state(saved['numpy_rng'])
        history=saved['history'];topo_values=saved['topo_values'];initial=saved['initial'];steps=saved['steps'];first_episode=saved['next_episode'];prior_wall=saved['training_wall'];initial_eval=saved['initial_eval'];semantic_buffer=saved.get('semantic_buffer',[]);semantic_replay=saved.get('semantic_replay',[]);pending_pair=saved.get('pending_pair');epsilon_queue=saved.get('epsilon_queue',[]);pending_navigation=saved.get('pending_navigation');training_stage=saved.get('training_stage',1);stage2_started_episode=saved.get('stage2_started_episode');stage1_best=saved.get('stage1_best');stage1_window=saved.get('stage1_window',[])
    configure_training_stage(policy,training_stage==2)
    start=perf_counter();deadline=start+args.wall_seconds if args.wall_seconds>0 else float('inf')
    if args.evaluate_initial and initial_eval is None:initial_eval=evaluate(cache,policy,args,W,manifest)
    layouts=[f'{d}_{i}' for i in range(4) for d in DOMAINS]
    train_ids=cache.train_ids
    budget=max(1,int(np.ceil(args.episodes*args.data_fraction)))
    def save(next_episode):
        state={'policy':policy.state_dict(),'optimizer':optimizer.state_dict(),'config':config,'aas_map':W,'history':history,'topo_values':topo_values,'initial':initial,'steps':steps,
            'semantic_optimizer':semantic_optimizer.state_dict() if semantic_optimizer else None,'training_stage':training_stage,'stage2_started_episode':stage2_started_episode,'stage1_best':stage1_best,'stage1_window':stage1_window,'semantic_buffer':semantic_buffer,'semantic_replay':semantic_replay,'pending_pair':pending_pair,'epsilon_queue':epsilon_queue,'pending_navigation':pending_navigation,'next_episode':next_episode,'training_wall':prior_wall+perf_counter()-start,'initial_eval':initial_eval,'cache_sha256':cache.manifest['cache_sha256'],
            'torch_rng':torch.get_rng_state(),'numpy_rng':np.random.get_state()}
        tmp=checkpoint.with_suffix('.tmp');torch.save(state,tmp);tmp.replace(checkpoint)
        atomic_json(outdir/'progress.json',{'episodes_completed':next_episode,'target_episodes':budget,'steps':steps,'last_episode':history[-1] if history else None,'elapsed_seconds':state['training_wall']})
    for episode in range(first_episode,budget):
        # Reserve time for final development evaluation and disk writes.
        if perf_counter()>deadline-12:break
        scene=layouts[episode%len(layouts)];prompt_id=int(train_ids[(episode//len(layouts)+episode)%len(train_ids)])
        semantic_active,semantic_age=semantic_phase(episode,stage1_window,getattr(args,'semantic_warmup',65))
        if not hasattr(policy,'semantic_head'):semantic_active=False;semantic_age=0
        if training_stage==2:
            semantic_active=True;semantic_age=episode-stage2_started_episode
        elif semantic_active:
            if episode>=130 and stage1_best is not None and stage1_window and (stage1_best['ep_SR'],stage1_best['ep_det_mag'])>(stage1_window[-1]['SR'],stage1_window[-1]['ep_det_mag']):
                policy.load_state_dict(stage1_best['policy']);optimizer.load_state_dict(stage1_best['optimizer']);stage1_window=[]
            training_stage=2;stage2_started_episode=episode;semantic_age=0
            pending_navigation=None
            if getattr(args,'stage1_only',False):
                save(episode);break
        configure_training_stage(policy,semantic_active)
        nav_lr_scale=navigation_lr_multiplier(episode,budget,semantic_age,semantic_active)
        nav_tail_scale=navigation_tail_multiplier(semantic_age,semantic_active)
        stage1_damping=stage1_lr_multiplier(episode,stage1_window) if not semantic_active else 1.
        for group in optimizer.param_groups:group['lr']=group['initial_lr']*nav_lr_scale*(stage1_damping if any(group is g for g in optimizer.param_groups[:2]) else 1.)
        if hasattr(policy,'exploration_scale') and not semantic_active:
            target=max(.20,1.-.80*episode/80.)
            if history and np.mean([e['SR'] for e in history[-10:]])>=.6:target=min(target,.22)
            policy.exploration_scale.mul_(.9).add_(.1*target)
        curriculum=curriculum_scale(episode,args.train_curriculum)
        semantic_sigma=semantic_exploration_sigma(semantic_age) if semantic_active else .35
        effective_semantic_kl=semantic_kl_limit(semantic_age,args.semantic_target_kl) if semantic_active else None
        epsilon=None;paired=None;seed=1000+args.seed+episode;reverse=bool(episode%2)
        if semantic_active:
            if pending_pair is None:
                # Training-anchor scheduling only: two pairs per anchor in
                # each six-pair batch. IDs never enter the sampler or update.
                prompt_id=int(train_ids[:3][(semantic_age//2)%3])
                if not epsilon_queue:epsilon_queue=list(orthogonal_gaussian_directions().unbind(0))
                epsilon=epsilon_queue.pop(0)
                pending_pair={'epsilon':epsilon,'scene':scene,'prompt':prompt_id,'seed':seed,'reverse':reverse,'sigma':semantic_sigma,'curriculum':curriculum,'exploration_scale':policy.exploration_scale.clone(),'collection_age':semantic_age}
            else:
                paired=pending_pair;pending_pair=None
                scene=paired['scene'];prompt_id=paired['prompt'];seed=paired['seed'];reverse=paired['reverse'];semantic_sigma=paired['sigma'];curriculum=paired['curriculum'];epsilon=-paired['epsilon'];policy.exploration_scale.copy_(paired['exploration_scale'])
        env=make_env(cache,policy,args,scene,prompt_id,W,curriculum=curriculum);obs,_=env.reset(seed=seed,options={'reverse_route':reverse})
        semantic_context=tensors(obs)['context']
        # Keep semantic LR active through the useful post-navigation window.
        semantic_ids={id(p) for p in policy.semantic_head.parameters()} if hasattr(policy,'semantic_head') else set()
        for group in optimizer.param_groups:
            if any(id(p) in semantic_ids for p in group['params']):group['lr']=0. if semantic_active else group['initial_lr'] # Head uses its own episodic Adam optimizer.
        semantic_record=(policy.begin_semantic_episode(semantic_context,semantic_sigma,epsilon) if semantic_active else policy.begin_semantic_episode(semantic_context,semantic_sigma,epsilon=torch.zeros(3))) if hasattr(policy,'begin_semantic_episode') else None
        if semantic_active:
            if paired is None:pending_pair['action_rng']=torch.get_rng_state()
            else:torch.set_rng_state(paired['action_rng'])
        rollout_snapshot=None if semantic_active else {'policy':copy.deepcopy(policy.state_dict()),'optimizer':copy.deepcopy(optimizer.state_dict())}
        observations=[];actions=[];log_probs=[];values=[];rewards=[];terminals=[]
        with measure_navigation_authority(policy,not semantic_active) as det_samples:
            while not env.finished:
                current=tensors(obs)
                with torch.no_grad():action,logp,value=policy.act_agents(current) if args.policy_kind=='GLMA-Full' else policy.act(current)
                reward_sum=np.zeros(5) if args.policy_kind=='GLMA-Full' else 0.;term=False
                for repeat in range(args.action_repeat):
                    obs,reward,term,trunc,info=env.step(action.numpy(),observe=(not getattr(args,'decision_observations',False) or repeat==args.action_repeat-1));steps+=1;reward_sum+=(np.asarray(info['agent_navigation_rewards']) if args.policy_kind=='GLMA-Full' else reward-info.get('agent_style_rewards',np.zeros(5)).mean())*(getattr(args,'gamma',.99)**(repeat/args.action_repeat))
                    if term or trunc:break
                observations.append(current);actions.append(action);log_probs.append(logp);values.append(value.numpy());rewards.append(.1*reward_sum);terminals.append(term)
        with torch.no_grad():_,bootstrap=policy.distribution_value(tensors(obs),per_agent=True) if args.policy_kind=='GLMA-Full' else policy.distribution_value(tensors(obs))
        # The benchmark has a finite deadline: timeout is failure, not an
        # unobserved continuation worth the critic's current prediction.
        finite=getattr(args,'finite_episode',False)
        bootstrap_value=np.zeros_like(bootstrap.numpy()) if finite else bootstrap.numpy()
        advantages,returns=gae(rewards,values,bootstrap_value,terminals,gamma=getattr(args,'gamma',.99),lam=getattr(args,'gae_lambda',.95));advantages=torch.tensor(advantages)
        advantages=(advantages-advantages.mean(dim=0))/(advantages.std(dim=0,unbiased=False)+1e-8)
        returns=torch.tensor(returns);old_logp=torch.stack(log_probs);action_tensor=torch.stack(actions)
        batch={k:torch.stack([o[k] for o in observations]) for k in observations[0]}
        if args.policy_kind=='GLMA-Full':
            batch=flatten_agent_batch(batch);action_tensor=action_tensor.reshape(-1,1,action_tensor.shape[-1])
        advantages=advantages.flatten();returns=returns.flatten();old_logp=old_logp.flatten()
        old_value_vector=torch.as_tensor(np.asarray(values),dtype=torch.float32).flatten()
        defer_navigation=semantic_active
        pending_navigation=None # Stage1 has no semantic pairs; Stage2 has no nav updates.
        ctx,ref=cache.topology_batch(scene,args.modality,args.no_llm,args.data_fraction);loss_values=[];kl_values=[];clip_values=[];value_losses=[]
        stop_update=False
        for epoch in range(0 if defer_navigation else args.epochs):
            for indices in torch.randperm(advantages.numel()).split(args.batch_size):
                sub={k:v[indices] for k,v in batch.items()};new_logp,entropy,value=policy.evaluate_agents(sub,action_tensor[indices]) if args.policy_kind=='GLMA-Full' else policy.evaluate(sub,action_tensor[indices])
                new_logp=new_logp.flatten();entropy=entropy.flatten();value=value.flatten()
                ratio=torch.exp((new_logp-old_logp[indices]).clamp(-20,20));surrogate=torch.minimum(ratio*advantages[indices],ratio.clamp(.8,1.2)*advantages[indices])
                delta=(new_logp-old_logp[indices]).detach();kl_values.append(float(((ratio.detach()-1)-delta).mean()));clip_values.append(float(((ratio.detach()-1).abs()>.2).float().mean()))
                if getattr(args,'target_kl',0)>0 and kl_values[-1]>args.target_kl:
                    stop_update=True;break
                value_loss=torch.nn.functional.smooth_l1_loss(value,returns[indices]);value_losses.append(float(value_loss.detach()))
                ppo=-surrogate.mean()+.5*value_loss-.01*entropy.mean()
                topo=topology_loss(policy.adapter(ctx),ref,args.beta) if topo_enabled else ppo.new_zeros(())
                # Navigation PPO never optimizes style credit or head priors.
                loss=ppo+args.topo_weight*topo
                if not torch.isfinite(loss):raise FloatingPointError('Nonfinite PPO loss')
                optimizer.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(policy.parameters(),.5);optimizer.step();loss_values.append(float(loss.detach()))
            if stop_update:break
        episode_stats=env.episode_metrics()
        semantic_return=completion_style_return(env.reward_components,episode_stats['per_agent_arrival_rate'],env.collision,episode_stats['mean_speed'],env.reward_weights)
        semantic_update_epochs=0;semantic_update_kl=None;semantic_update_clip=None;semantic_logit_delta=None;semantic_step_scales=[];awr_diagnostics=None
        if semantic_record is not None:
            sample,old_lp,old_v=semantic_record
            if semantic_active:
                semantic_buffer.append(semantic_ppo_record(policy,semantic_context,sample,old_lp,semantic_sigma,semantic_return))
                if pending_pair is None and len(semantic_buffer)==12:
                    stats=paired_semantic_ppo_update(policy.semantic_head,semantic_optimizer,semantic_buffer,semantic_age,args.semantic_lr,args.semantic_epochs,args.semantic_target_kl,args.pair_adv_scale)
                    semantic_update_epochs=stats['epochs'];semantic_update_kl=stats['kl'];semantic_step_scales=stats['step_scales'];semantic_logit_delta=stats['logit_delta'];semantic_update_clip=stats['clip_fraction']
                    semantic_buffer.clear()
            else:
                for _ in range(args.epochs):
                    _,ep_value=policy.episode_distribution(semantic_context,semantic_sigma)
                    baseline_loss=.5*torch.nn.functional.mse_loss(ep_value/30.,torch.tensor(semantic_return/30.))
                    optimizer.zero_grad();baseline_loss.backward();torch.nn.utils.clip_grad_norm_(policy.parameters(),.5);optimizer.step()
            policy.end_semantic_episode()
        value=probe();topo_values.append(value);ep=env.episode_metrics();ep.update(awr_diagnostics=awr_diagnostics,semantic_replay_size=len(semantic_replay),training_stage=training_stage,stage2_started_episode=stage2_started_episode,effective_semantic_kl=effective_semantic_kl,navigation_lr_multiplier=nav_lr_scale,navigation_tail_multiplier=nav_tail_scale,semantic_update_epochs=semantic_update_epochs,semantic_step_scales=semantic_step_scales,semantic_update_kl=semantic_update_kl,semantic_update_clip_fraction=semantic_update_clip,semantic_logit_delta_mean=semantic_logit_delta,semantic_lr=args.semantic_lr*semantic_lr_multiplier(semantic_age) if semantic_active else args.semantic_lr,pair_adv_scale=args.pair_adv_scale,semantic_head_row_gradient_norms=policy.semantic_head.weight.grad.norm(dim=1).tolist() if hasattr(policy,'semantic_head') and policy.semantic_head.weight.grad is not None else None,semantic_head_gradient_norm=float(policy.semantic_head.weight.grad.norm()) if hasattr(policy,'semantic_head') and policy.semantic_head.weight.grad is not None else None,episode=episode,semantic_active=semantic_active,semantic_age=semantic_age,semantic_episode_return=semantic_return,semantic_sigma=semantic_sigma,exploration_scale=float(policy.exploration_scale) if hasattr(policy,'exploration_scale') else None,value_target_mean=float(returns.mean()),value_target_std=float(returns.std(unbiased=False)),value_explained_variance=float(1-(returns-old_value_vector).var(unbiased=False)/(returns.var(unbiased=False)+1e-8)),value_loss=float(np.mean(value_losses)) if value_losses else 0.,learning_rates=[g['lr'] for g in optimizer.param_groups],approx_kl=float(np.mean(kl_values)) if kl_values else 0.,clip_frac=float(np.mean(clip_values)) if clip_values else 0.,log_std=policy.log_std.detach().tolist(),topology_probe=value,optimization_loss=float(np.mean(loss_values)) if loss_values else 0.,curriculum=curriculum)
        ep['ep_det_mag']=float(np.mean(det_samples)) if det_samples else 0.
        ep['stage1_lr_damping']=stage1_damping
        ep['stage1_restored']=False
        if not semantic_active and rollout_snapshot is not None and len(stage1_window)>=9:
            window=stage1_window[-9:]+[ep]
            action,score=stage1_rolling_decision(window,None if stage1_best is None else stage1_best['score'])
            if action=='save':
                stage1_best={**rollout_snapshot,'score':score,'episode':episode,'ep_SR':ep['SR'],'ep_det_mag':ep['ep_det_mag']}
            elif action=='restore':
                policy.load_state_dict(stage1_best['policy']);optimizer.load_state_dict(stage1_best['optimizer']);ep['stage1_restored']=True
        if not semantic_active:stage1_window=stage1_readiness_append(stage1_window,ep,ep['stage1_restored'])
        history.append(ep)
        callback=getattr(args,'progress_callback',None)
        if callback and (episode+1)%getattr(args,'log_every',10)==0:
            callback({'kind':'train','episode':episode+1,'target':budget,'elapsed':prior_wall+perf_counter()-start,'history':history[-10:]})
        if (episode+1)%args.checkpoint_every==0:save(episode+1)
        if getattr(args,'dev_snapshot_every',0) and (episode+1)%args.dev_snapshot_every==0:
            snapshot=evaluate(cache,policy,args,W,manifest)
            atomic_json(outdir/f'dev{episode+1:03d}.json',snapshot)
            if callback:callback({'kind':'dev','episode':episode+1,'metrics':snapshot['metrics'],'episodes':snapshot['episodes']})
            torch.save({'policy':policy.state_dict(),'config':config,'aas_map':W,'episode':episode+1},outdir/f'episode{episode+1:03d}.pt')
        if (episode+1)%20==0:torch.save({'policy':policy.state_dict(),'config':config,'aas_map':W,'episode':episode+1},outdir/f'episode{episode+1:03d}.pt')
        if episode+1==args.matched_episodes:torch.save({'policy':policy.state_dict(),'config':config,'aas_map':W},outdir/'matched.pt')
    wall=prior_wall+perf_counter()-start;save(len(history))
    final_eval=evaluate(cache,policy,args,W,manifest);final=probe()
    if any(not torch.isfinite(p).all() for p in policy.parameters()):raise FloatingPointError('Nonfinite parameters')
    tmp=outdir/'checkpoint.tmp';torch.save({'policy':policy.state_dict(),'optimizer':optimizer.state_dict(),'config':config,'aas_map':W},tmp);tmp.replace(outdir/'checkpoint.pt')
    throughput=steps/max(wall,1e-9);eval_rate=final_eval['steps']/max(final_eval['wall_seconds'],1e-9)
    passed=None
    if initial_eval:
        a=initial_eval['metrics'];b=final_eval['metrics']
        passed=bool(b['SR']>0 and b['AAS'] is not None and a['AAS'] is not None and b['AAS']>a['AAS'])
    result={'scope':'New offline native-RK4 experiments, not manuscript results.','initial_topology_loss':initial,'final_topology_loss':final,'topology_probe_history':topo_values,
        'episodes_trained':len(history),'target_episodes':budget,'training_complete':len(history)>=budget,'training_steps':steps,'training_wall_seconds':wall,
        'cpu_training_steps_per_second':throughput,'cpu_eval_steps_per_second':eval_rate,'evaluation_steps':final_eval['steps'],
        'evaluation_metrics':final_eval['metrics'],'evaluation_shield_failures':final_eval['shield_failures'],'training_episodes':history,'evaluation_episodes':final_eval['episodes'],
        'initial_evaluation':initial_eval,'convergence_gate_passed':passed,'evaluation_split':'development (31000+) with training prompts' if args.development_eval else 'paired final test seeds (42000+)',
        'benchmark_estimate':{'assumption':'5000 training episodes plus 50 evaluation episodes, each max_steps physics steps, PER configuration.','per_configuration_hours':(5000*args.max_steps/throughput+50*args.max_steps/max(eval_rate,1e-9))/3600 if throughput>0 else None}}
    atomic_json(outdir/'metrics.json',result)
    print(json.dumps({k:v for k,v in result.items() if k not in ('training_episodes','evaluation_episodes','topology_probe_history','initial_evaluation')},indent=2));return result

def parser():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',default=str(ROOT/'runs'/'smoke'))
    p.add_argument('--episodes',type=int,default=4);p.add_argument('--max-steps',type=int,default=64);p.add_argument('--eval-episodes',type=int,default=3)
    p.add_argument('--epochs',type=int,default=4);p.add_argument('--batch-size',type=int,default=32);p.add_argument('--seed',type=int,default=7)
    p.add_argument('--latent-dim',type=int,default=32);p.add_argument('--encoder-type',choices=['attention','mlp'],default='attention')
    for flag in ('no-ltopo','no-llm','no-shield','resume','evaluate-initial','development-eval','train-curriculum'):p.add_argument('--'+flag,action='store_true')
    p.add_argument('--modality',choices=['text','text_visual','text_acoustic','full'],default='full');p.add_argument('--beta',type=float,default=1.)
    p.add_argument('--data-fraction',type=float,default=1.);p.add_argument('--topo-weight',type=float,default=10.)
    p.add_argument('--policy-kind',choices=['GLMA-Full','MAPPO','PPO+CBF','HEIGHT'],default='GLMA-Full')
    p.add_argument('--train-max-steps',dest='max_steps',type=int,default=argparse.SUPPRESS);p.add_argument('--dev-snapshot-every',type=int,default=0);p.add_argument('--dev-max-steps',type=int);p.add_argument('--action-repeat',type=int,default=1);p.add_argument('--action-gain',type=float,default=.3);p.add_argument('--semantic-weight',type=float,default=0.)
    p.add_argument('--awr-beta',type=float,default=12.);p.add_argument('--awr-temperature',type=float,default=.6);p.add_argument('--awr-max-weight',type=float,default=20.);p.add_argument('--awr-lambda',type=float,default=.01);p.add_argument('--awr-steps',type=int,default=50)
    p.add_argument('--semantic-lr',type=float,default=.018);p.add_argument('--semantic-epochs',type=int,default=6);p.add_argument('--pair-adv-scale',type=float,default=10.);p.add_argument('--semantic-target-kl',type=float,default=.20)
    p.add_argument('--stage1-only',action='store_true')
    p.add_argument('--semantic-warmup',type=int,default=65);p.add_argument('--finite-episode',action='store_true');p.add_argument('--gae-lambda',type=float,default=.95);p.add_argument('--gamma',type=float,default=.99);p.add_argument('--target-kl',type=float,default=0.);p.add_argument('--decision-observations',action='store_true');p.add_argument('--log-every',type=int,default=10)
    p.add_argument('--wall-seconds',type=float,default=0.);p.add_argument('--checkpoint-every',type=int,default=5)
    p.add_argument('--a-track-margin',type=float,default=.5);p.add_argument('--a-slew-max',type=float,default=.8);p.add_argument('--latent-semantics',action='store_true');p.add_argument('--matched-episodes',type=int,default=20);p.add_argument('--aas-calibration');p.add_argument('--common-control');return p

if __name__=='__main__':
    args=parser().parse_args()
    if min(args.episodes,args.max_steps,args.eval_episodes,args.epochs,args.batch_size,args.action_repeat,args.checkpoint_every)<1 or not 0<args.data_fraction<=1:raise ValueError('Invalid run budget')
    run(args)
