"""Guard replay, low-feature-perturbation test and modality geometry audit.
No guard equations, pretrained features, calibration or archived files are edited.
"""
import os
for k in ('HF_HUB_OFFLINE','TRANSFORMERS_OFFLINE','OPENBLAS_NUM_THREADS','OMP_NUM_THREADS'):os.environ[k]='1'
import csv,json,math,time
from pathlib import Path
from collections import Counter
import numpy as np
import torch
from bench.run_m13_early_switch import ROOT,BASE,CALIBRATION,read,write,sha,threads,load_policy,choose_action
from encoders.cache import FrozenCache
from core.metrics import load_aas
from core.manifold import topology_loss
from core.hocbf_qp import jump_bound
from env.swarm_env import SwarmEnv
OUT=Path(__file__).resolve().parents[1]
OLD=ROOT/'results/reviewer_audits/interface_switch_projection_20261229_104424'

def csv_write(path,rows):
    with Path(path).open('x',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def dist(values):
    a=np.asarray(values,float);assert np.isfinite(a).all()
    return {'n':len(a),'min':float(a.min()),'median':float(np.median(a)),'max':float(a.max())}
def mean_sd(values):
    a=np.asarray(values,float);assert np.isfinite(a).all()
    return {'n':len(a),'mean':float(a.mean()),'SD':float(a.std(ddof=1))}

def modalities():
    cache=FrozenCache();specs=read(ROOT/'assets/eval_manifest.json')['episodes'];result={};features=[];pair_rows=[]
    configs={'GLMA-Full':'GLMA-Full__hocbf','Without text':'ablation_no_llm','Text':'modality_text','Text + visual':'modality_text_visual','Text + acoustic':'modality_text_acoustic'}
    for name,key in configs.items():
        checkpoint=BASE/'training'/key/'checkpoint.pt';model,cfg=load_policy(cache,checkpoint);mode=cfg.get('modality','full');no_llm=bool(cfg.get('no_llm',False));beta=float(cfg.get('beta',1.))
        with torch.no_grad():
            x=torch.stack([cache.context(s['prompt_id'],s['scene_id'],mode,no_llm) for s in specs]);z=model.adapter(x);ref=torch.from_numpy(cache.data['text'][[s['prompt_id'] for s in specs]]).float();norm=z.norm(dim=-1);loss=float(topology_loss(z,ref,beta))
            pc,pr=cache.topology_batch('hospital_wards_0',mode,no_llm,cfg.get('data_fraction',1.));train_loss=float(topology_loss(model.adapter(pc),pr,beta))
            distance=(z[:,None,:]-z[None,:,:]).norm(dim=-1);target=beta*(1-torch.nn.functional.cosine_similarity(ref[:,None,:],ref[None,:,:],dim=-1));residual=distance-target;ix=torch.triu_indices(len(specs),len(specs),1);unique_mse=float(residual[ix[0],ix[1]].square().mean())
        archived=read(BASE/'training'/key/'metrics.json')['final_topology_loss'];assert np.isclose(train_loss,archived,rtol=1e-5,atol=1e-8)
        result[name]={'config':key,'checkpoint_sha256':sha(checkpoint),'modality':mode,'no_llm':no_llm,'latent_dim':int(z.shape[1]),'mean_raw_norm':float(norm.mean()),'SD_raw_norm':float(norm.std(unbiased=True)),'L_topo_test_ordered_including_diagonal':loss,'L_topo_test_unique_unordered_pairs':unique_mse,'L_topo_training_probe':train_loss,'archived_training_probe_reproduced':True,'beta':beta,'test_contexts':len(specs),'ordered_pairs':len(specs)**2,'unique_unordered_pairs':len(specs)*(len(specs)-1)//2}
        for i,s in enumerate(specs):features.append({'model':name,'seed':s['seed'],'prompt_id':s['prompt_id'],'scene_id':s['scene_id'],'raw_norm':float(norm[i])})
        for i,j in zip(ix[0].tolist(),ix[1].tolist()):pair_rows.append({'model':name,'seed_i':specs[i]['seed'],'seed_j':specs[j]['seed'],'distance_z':float(distance[i,j]),'beta_d_cos_text':float(target[i,j]),'squared_distortion':float(residual[i,j]**2)})
    for d in result.values():d['norm_ratio_to_Full']=d['mean_raw_norm']/result['GLMA-Full']['mean_raw_norm']
    write(OUT/'TRAP3_MODALITY_AUDIT.json',{'models':result,'definition':'Original core.manifold.topology_loss on the same 50 held-out contexts: mean squared raw-z distance distortion against beta*(1-cos(MiniLM text)); all ordered pairs including diagonal. Unique unordered and training-probe values reported separately.','input_integrity':'Each checkpoint uses its own recorded modality/no_llm mask. Frozen teacher text is retained as in the original topology-loss definition; no new encoders or fitting.','calibration_sha256':sha(CALIBRATION)})
    csv_write(OUT/'modality_context_norms.csv',features);csv_write(OUT/'modality_pairwise_distortions.csv',pair_rows)
    print('Modality audit complete.',flush=True)

def make_env(cache,policy,cfg,spec,W,plan):
    return SwarmEnv(cache,policy.adapter,policy.margin,policy.actuator,spec['scene_id'],spec['prompt_id'],cfg.get('modality','full'),cfg.get('no_llm',False),True,plan['max_steps'],evaluation_map=W,action_gain=plan['action_gain'],a_slew_max=plan['a_slew_max'],a_track_margin=plan['a_track_margin'],latent_semantics=plan['latent_semantics'])

def geometry(env,target):
    old=env.solver.barriers(env.states,env.obstacles,env.semantic.delta);obs=np.array([k=='obstacle' for k in old.kinds]);assert obs.any()
    eps=float(torch.linalg.vector_norm(target-env.semantic._features));base=env.solver.base_radius+max(o.radius for o in env.obstacles)
    delta=jump_bound(eps,base,env.margin.delta_max,env.margin.L_delta,env.adapter.L_F)
    with torch.no_grad():new_delta=float(env.semantic.margin(env.semantic.adapter(target)))
    post=env.solver.barriers(env.states,env.obstacles,new_delta)
    return {'min_h_obs':float(np.min(old.h[obs])),'min_h_non_obstacle':float(np.min(old.h[~obs])) if (~obs).any() else None,'Delta_jump':delta,'epsilon':eps,'old_delta':env.semantic.delta,'candidate_delta':new_delta,'effective_base_radius':base,'obstacle_slack_pass':bool(np.min(old.h[obs])>=delta),'nonobstacle_h_pass':bool(np.all(old.h[~obs]>=0)),'post_psi1_min':float(np.min(post.psi1)),'post_psi1_pass':bool(np.all(post.psi1>=0)),'nonzero_feature_perturbation':eps>0}

def choose_small(env,target,old_geo):
    current=env.semantic._features;direction=target-current
    def candidate(alpha):return current+float(alpha)*direction
    cap=.01
    if old_geo['min_h_obs']<=0:return cap,candidate(cap),'No positive obstacle h budget; no positive jump can satisfy this guard.'
    lo,hi=0.,cap;budget=.5*old_geo['min_h_obs']
    for _ in range(60):
        mid=(lo+hi)/2;eps=float(torch.linalg.vector_norm(candidate(mid)-current));bound=jump_bound(eps,old_geo['effective_base_radius'],env.margin.delta_max,env.margin.L_delta,env.adapter.L_F)
        if bound<=budget:lo=mid
        else:hi=mid
    return lo,candidate(lo),'Largest alpha <=0.01 whose actual float32 feature jump uses <= half the observed obstacle h budget.'

def guard_test(mode):
    folder=OUT/('TRAP2A_replay' if mode=='archived_replay' else 'TRAP2B_low_perturbation');folder.mkdir(exist_ok=False)
    cache=FrozenCache();checkpoint=BASE/'training/GLMA-Full__hocbf/checkpoint.pt';policy,cfg=load_policy(cache,checkpoint);plan=read(BASE/'plan.json');W=load_aas(CALIBRATION);specs=read(ROOT/'assets/eval_manifest.json')['episodes'];assert [s['seed'] for s in specs]==list(range(42000,42050));records=[];frames=[];start=time.perf_counter()
    archived={r['seed']:r for r in (read(p) for p in (OLD/'A_early_switch/episodes').glob('*.json'))}
    for spec in specs:
        env=make_env(cache,policy,cfg,spec,W,plan);obs,_=env.reset(seed=spec['seed']);proposals=[]
        while not env.finished:
            if env.tick>=148 and not proposals:
                assert env.tick==148
                target=cache.context(15,env.scene_id,env.modality,env.no_llm);full=geometry(env,target)
                frames.append({'seed':spec['seed'],'scene_id':spec['scene_id'],'prompt_id':spec['prompt_id'],'step':148,'states':[{'p':s.p.tolist(),'v':s.v.tolist(),'R':s.R.tolist(),'omega':s.omega.tolist()} for s in env.states],'obstacles':[{'center':o.center.tolist(),'radius':float(o.radius)} for o in env.obstacles],'old_delta':env.semantic.delta})
                if mode=='archived_replay':alpha=1.;candidate=target;note='Original full prompt-15 proposal.';geo=full
                else:alpha,candidate,note=choose_small(env,target,full);geo=geometry(env,candidate)
                previous_a=env.solver.previous_a.copy();previous_reference=env.solver.previous_reference.copy()
                if mode=='archived_replay':decision=env.propose_semantics(15)
                else:
                    reference=env.acceleration_reference(np.zeros((5,3)))
                    decision=env.semantic.propose(candidate,env.tick+1,env.solver,env.states,env.obstacles,reference,continuation_check=None)
                    if decision.accepted:env.context=candidate;obs=env._observe()
                assert abs(float(decision.bound)-geo['Delta_jump'])<1e-12
                proposals.append({**geo,'alpha':float(alpha),'alpha_rule':note,'trigger_step':env.tick,'time_seconds':env.tick*env.dt,'accepted':bool(decision.accepted),'reason':decision.reason,'continuation_certificate_supplied':False,'solver_previous_a_change_norm':float(np.linalg.norm(env.solver.previous_a-previous_a)),'solver_previous_reference_change_norm':float(np.linalg.norm(env.solver.previous_reference-previous_reference))})
            action=choose_action('GLMA-Full',None,policy,obs,env,True)
            for j in range(plan['action_repeat']):
                obs,_,term,trunc,_=env.step(action,observe=j==plan['action_repeat']-1)
                if term or trunc:break
        metrics=env.episode_metrics();assert len(proposals)==1
        row={**spec,'metrics':metrics,'proposal':proposals[0],'checkpoint_sha256':sha(checkpoint),'calibration_sha256':sha(CALIBRATION)}
        if mode=='archived_replay':
            original=archived[spec['seed']];assert abs(proposals[0]['Delta_jump']-original['proposals'][0]['jump_bound'])<1e-12
            diffs={k:float(metrics[k])-float(original['metrics'][k]) for k in ['SR','CR','AAS','SCS','steps','mean_speed','normalized_jerk','tracking_bound_violations']};row['archived_metric_differences']=diffs
            assert all(abs(v)<1e-9 for v in diffs.values()),diffs
        write(folder/'episodes'/f"seed{spec['seed']}.json",row);records.append(row)
        if len(records)%10==0:print(f'{mode}: {len(records)}/50',flush=True)
    qs=[r['proposal'] for r in records]
    summary={'mode':mode,'n':len(records),'triggered':len(qs),'accepted':sum(q['accepted'] for q in qs),'rejected':sum(not q['accepted'] for q in qs),'rejection_reasons':dict(Counter(q['reason'] for q in qs if not q['accepted'])),'SR':mean_sd([r['metrics']['SR'] for r in records]),'CR':mean_sd([r['metrics']['CR'] for r in records]),'AAS_original_prompt_reference':mean_sd([r['metrics']['AAS'] for r in records]),'QP_terminations':sum(int(r['metrics']['shield_failure']) for r in records),'tracking_violations':sum(r['metrics']['tracking_bound_violations'] for r in records),'min_h_obs_distribution':dist([q['min_h_obs'] for q in qs]),'Delta_jump_distribution':dist([q['Delta_jump'] for q in qs]),'epsilon_distribution':dist([q['epsilon'] for q in qs]),'alpha_distribution':dist([q['alpha'] for q in qs]),'obstacle_slack_pass_count':sum(q['obstacle_slack_pass'] for q in qs),'all_clearance_h_pass_count':sum(q['obstacle_slack_pass'] and q['nonobstacle_h_pass'] for q in qs),'post_psi1_pass_count':sum(q['post_psi1_pass'] for q in qs),'nonzero_perturbations':sum(q['nonzero_feature_perturbation'] for q in qs),'negative_obstacle_h_count':sum(q['min_h_obs']<0 for q in qs),'rejected_proposals_mutating_solver_history':sum((not q['accepted']) and (q['solver_previous_a_change_norm']>0 or q['solver_previous_reference_change_norm']>0) for q in qs),'continuation_certificate_supplied':False,'wall_seconds':time.perf_counter()-start,'exact_archived_replay_verified':mode=='archived_replay','feature_test_scope':'Low perturbations interpolate cached multimodal feature vectors toward prompt 15; not newly encoded natural-language strings. No mathematical certificate is fabricated. Secondary AAS retains the original discrete prompt reference.'}
    if mode=='archived_replay':summary['bound_to_obstacle_h_ratio']=dist([q['Delta_jump']/q['min_h_obs'] for q in qs if q['min_h_obs']>0])
    write(folder/'SUMMARY.json',summary);write(folder/'states_at_trigger.json',frames)
    csv_write(folder/'proposals.csv',[{'seed':r['seed'],'scene_id':r['scene_id'],'prompt_id':r['prompt_id'],**r['proposal']} for r in records])
    print(json.dumps({'mode':mode,'accepted':summary['accepted'],'reasons':summary['rejection_reasons']}),flush=True)

if __name__=='__main__':
    threads()
    write(OUT/'GUARD_TEST_PROTOCOL.json',{'source_checkpoint':str((BASE/'training/GLMA-Full__hocbf/checkpoint.pt').relative_to(ROOT)),'checkpoint_sha256':sha(BASE/'training/GLMA-Full__hocbf/checkpoint.pt'),'trigger_physics_step':148,'trigger_seconds':2.96,'seeds':list(range(42000,42050)),'PartA':'Deterministic full replays of the recorded early-switch run; terminal metrics and original jump bounds must match. Barrier values at step148 were not saved originally and are reconstructed, not claimed recovered.','PartB':'Positive feature perturbation along original-to-prompt15 context; predeclared alpha cap0.01, max half of current obstacle h budget via actual float32 candidate norm and unchanged jump_bound. Default continuation_check=None; no always-true certificate or guard relaxation.','nonvacuity_rule':'Only nonzero feature perturbations count as genuine proposals. Absence of accepted updates is reported as an acceptance blocker, never as successful non-vacuous switching.'})
    modalities();guard_test('archived_replay');guard_test('low_perturbation')
