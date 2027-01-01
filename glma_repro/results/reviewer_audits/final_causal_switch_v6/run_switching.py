"""Empirical operational one-step switches; explicitly not an infinite-horizon certificate.

Candidate QPs run on isolated solver copies. Rejections restore the semantic tick
and both slew-history arrays; the live OSQP object is never queried by candidates.
Accepted checks commit the candidate semantic state and candidate solver history.
"""
from common import *
import copy,time,torch
from collections import Counter
from encoders.cache import FrozenCache
from core.metrics import load_aas
from core.hocbf_qp import jump_bound
from baselines.factory import choose_action
from env.swarm_env import SwarmEnv

ALPHAS=[.01,.1,.25,.5,1.]
def warm_state(solver):
    native=getattr(getattr(solver,'_prob',None),'_solver',None)
    solution=getattr(native,'solution',None)
    if solution is None:return None
    return {key:np.array(getattr(solution,key),copy=True) for key in ['x','y']}
def same_warm(a,b):
    return (a is None and b is None) or (a is not None and b is not None and all(np.array_equal(a[k],b[k]) for k in a))
def candidate_transaction(env,features):
    live=env.solver;previous_a=live.previous_a.copy();previous_ref=live.previous_reference.copy()
    native=live._prob;warm=warm_state(live);tick=env.semantic.tick
    old_context=env.context.clone();old_features=env.semantic._features.clone();old_code=env.semantic._code.clone();old_delta=env.semantic._delta
    trial=object.__new__(type(live))
    trial.__dict__.update(copy.deepcopy({k:v for k,v in live.__dict__.items() if k!='_prob'}))
    trial._prob=None;trial._pattern=None
    certificate_calls=[]
    def operational_one_step(states,obstacles,delta,solution):
        # Called only AFTER the unchanged guard's validated candidate-QP solve.
        ok=solution is not None and bool(np.isfinite(solution.u).all())
        certificate_calls.append(ok)
        return ok
    reference=env.acceleration_reference(np.zeros((5,3))) # Exact V2 PartB/API reference.
    decision=env.semantic.propose(features,env.tick+1,trial,env.states,env.obstacles,reference,
                                  continuation_check=operational_one_step)
    assert live._prob is native and same_warm(warm,warm_state(live))
    assert np.array_equal(previous_a,live.previous_a) and np.array_equal(previous_ref,live.previous_reference)
    if decision.accepted:
        assert certificate_calls==[True]
        env.solver=trial;env.context=features.detach().clone()
    else:
        live.previous_a=previous_a.copy();live.previous_reference=previous_ref.copy()
        env.semantic.tick=tick;env.semantic._features=old_features;env.semantic._code=old_code;env.semantic._delta=old_delta
        assert torch.equal(env.context,old_context)
        assert live._prob is native and same_warm(warm,warm_state(live))
    return decision,{'callback_invoked':len(certificate_calls),'callback_values':certificate_calls,
        'live_solver_history_unchanged_during_trial':True,'live_OSQP_identity_unchanged_during_trial':True,
        'live_OSQP_exposed_vectors_unchanged':True if warm is not None else None,
        'rejected_solver_history_restored':not decision.accepted,
        'rejected_semantic_tick_restored':not decision.accepted,
        'candidate_solver_mode':'Deep-copy Python solver state; fresh OSQP workspace; commit only on acceptance.'}

def main():
    threads();cache=FrozenCache();checkpoint=G/'results/m3_full/training/GLMA-Full__hocbf/checkpoint.pt'
    policy,cfg=load_policy(cache,checkpoint);policy.requires_grad_(False)
    specs=read(G/'assets/eval_manifest.json')['episodes'];assert [s['seed'] for s in specs]==list(range(42000,42050))
    plan=read(G/'results/m3_full/plan.json');W=load_aas(CALIBRATION)
    archived={r['seed']:r for r in [read(p) for p in (G/'results/m3_full/configs/GLMA-Full__hocbf/episodes').glob('*.json')]}
    assert len(archived)==50
    protocol={'alphas':ALPHAS,'trigger_step':148,'trigger_seconds':2.96,'target_prompt_id':15,
        'candidate':'s_old + alpha * (cached_context15 - s_old), all modalities as V2 PartB',
        'guard_math':'Unchanged core.hocbf_qp.SemanticZOH.propose and guarded_update.',
        'callback':'Return True after the validated candidate one-step QP succeeds. Empirical operational gate ONLY; NOT an infinite-horizon Theorem3 certificate.',
        'reference':'Unchanged V2 PartB / SwarmEnv.propose_semantics zero Nx3 action reference.',
        'transaction':'Candidate solve on isolated solver copy with fresh OSQP; accepted solver/context committed. Rejected previous_a/previous_reference and semantic tick restored; original live OSQP untouched.',
        'post_delta_definition':'For each seed, new post-step148 mean minus archived unswitched post-step148 mean. Archived post mean = (archived whole-episode mean*steps - identical replayed prefix sum)/(steps-148). No inferred trajectories or extra baseline fitting.',
        'delta_scope':'Per-episode post-window endpoints differ if termination times differ. Accepted-only and all50 contrasts both reported; not a fixed-time causal effect.',
        'checkpoint_sha256':sha(checkpoint),'calibration_sha256':sha(CALIBRATION),
        'AAS_note':'Feature-interpolated candidates have no exact discrete prompt target. Secondary logged AAS retains original prompt and is not interpreted as switched alignment.'}
    if not (O/'SWITCHING_PROTOCOL.json').exists():write(O/'SWITCHING_PROTOCOL.json',protocol)
    prefix_references={};summary={};start=time.perf_counter()
    for alpha in ALPHAS:
        folder=O/'switching'/f'alpha_{alpha:g}'
        if (folder/'SUMMARY.json').exists():summary[str(alpha)]=read(folder/'SUMMARY.json');continue
        rows=[]
        for spec in specs:
            target_file=folder/'episodes'/f"seed{spec['seed']}.json"
            if target_file.exists():rows.append(read(target_file));continue
            env=SwarmEnv(cache,policy.adapter,policy.margin,policy.actuator,spec['scene_id'],spec['prompt_id'],cfg.get('modality','full'),cfg.get('no_llm',False),True,plan['max_steps'],evaluation_map=W,action_gain=plan['action_gain'],a_slew_max=plan['a_slew_max'],a_track_margin=plan['a_track_margin'],latent_semantics=plan['latent_semantics'])
            obs,_=env.reset(seed=spec['seed']);proposal=None;prefix=None
            while not env.finished:
                if env.tick>=148 and proposal is None:
                    assert env.tick==148
                    old=env.semantic._features.clone();target=cache.context(15,env.scene_id,env.modality,env.no_llm)
                    candidate=old+alpha*(target-old)
                    before=env.solver.barriers(env.states,env.obstacles,env.semantic.delta)
                    mask=np.array([k=='obstacle' for k in before.kinds]);epsilon=float((candidate-old).norm())
                    bound=jump_bound(epsilon,env.solver.base_radius+max(x.radius for x in env.obstacles),env.margin.delta_max,env.margin.L_delta,env.adapter.L_F)
                    prefix=np.asarray(env.behavior,float)
                    assert len(prefix)==148
                    prefix_sum={'speed':float(prefix[:,0].sum()),'height':float((prefix[:,1]*3).sum())}
                    original=archived[spec['seed']];base=original['metrics'];assert base['steps']>148
                    ref={'post_steps':base['steps']-148,
                         'speed_m_s':(base['mean_speed']*base['steps']-prefix_sum['speed'])/(base['steps']-148),
                         'height_m':(base['vertical_clearance']*base['steps']-prefix_sum['height'])/(base['steps']-148),
                         'prefix_sums':prefix_sum}
                    if spec['seed'] in prefix_references:assert ref==prefix_references[spec['seed']]
                    else:prefix_references[spec['seed']]=ref
                    decision,transaction=candidate_transaction(env,candidate)
                    assert abs(decision.bound-bound)<1e-12
                    proposal={'step':148,'seconds':env.tick*env.dt,'alpha':alpha,'epsilon':epsilon,
                        'jump_bound':bound,'min_h_obs':float(before.h[mask].min()),'accepted':bool(decision.accepted),
                        'native_guard_reason':decision.reason,'operational_scope':'one-step feasible, no formal infinite-horizon certificate',
                        'new_context_change_norm':float((env.context-old).norm()),
                        'semantic_feature_change_norm':float((env.semantic._features-old).norm()),**transaction}
                    if decision.accepted:obs=env._observe()
                action=choose_action('GLMA-Full',None,policy,obs,env,True)
                for j in range(plan['action_repeat']):
                    obs,_,term,trunc,_=env.step(action,observe=j==plan['action_repeat']-1)
                    if term or trunc:break
            assert proposal is not None
            metrics=env.episode_metrics();post=np.asarray(env.behavior,float)[148:]
            physical={'post_steps':len(post),'post_speed_m_s':float(post[:,0].mean()) if len(post) else None,
                'post_height_m':float((post[:,1]*3).mean()) if len(post) else None,
                'archived_unswitched_post':ref}
            physical['paired_speed_delta_m_s']=physical['post_speed_m_s']-ref['speed_m_s'] if len(post) else None
            physical['paired_height_delta_m']=physical['post_height_m']-ref['height_m'] if len(post) else None
            diff={k:float(metrics[k])-float(archived[spec['seed']]['metrics'][k]) for k in ['SR','CR','AAS','SCS','steps','mean_speed','vertical_clearance','tracking_bound_violations']}
            if not proposal['accepted']:assert max(abs(v) for v in diff.values())<1e-9,diff
            row={**spec,'metrics':metrics,'proposal':proposal,'physical':physical,
                 'difference_from_archived_unswitched':diff,'checkpoint_sha256':sha(checkpoint),'calibration_sha256':sha(CALIBRATION)}
            write(target_file,row);rows.append(row)
            trace=np.asarray(env.behavior,float)
            np.savez_compressed(folder/f"seed{spec['seed']}_physical_trace.npz",speed_m_s=trace[:,0],height_m=trace[:,1]*3)
            if len(rows)%10==0:print(json.dumps({'alpha':alpha,'done':len(rows),'elapsed':time.perf_counter()-start}),flush=True)
        accepted=[r for r in rows if r['proposal']['accepted']];valid=[r for r in rows if r['physical']['post_steps']]
        result={'alpha':alpha,'triggered':len(rows),'accepted':len(accepted),'rejected':len(rows)-len(accepted),
            'rejection_reasons':dict(Counter(r['proposal']['native_guard_reason'] for r in rows if not r['proposal']['accepted'])),
            'SR':stats([r['metrics']['SR'] for r in rows]),'CR':stats([r['metrics']['CR'] for r in rows]),
            'QP_terminations':sum(int(r['metrics']['shield_failure']) for r in rows),
            'tracking_violations':sum(r['metrics']['tracking_bound_violations'] for r in rows),
            'post_speed_delta_m_s':stats([r['physical']['paired_speed_delta_m_s'] for r in valid]),
            'post_height_delta_m':stats([r['physical']['paired_height_delta_m'] for r in valid]),
            'accepted_only_post_speed_delta_m_s':stats([r['physical']['paired_speed_delta_m_s'] for r in accepted if r['physical']['post_steps']]) if accepted else None,
            'accepted_only_post_height_delta_m':stats([r['physical']['paired_height_delta_m'] for r in accepted if r['physical']['post_steps']]) if accepted else None,
            'zero_post_samples_episodes':sum(r['physical']['post_steps']==0 for r in rows),
            'rejected_solver_mutation_count':0,'rejected_replay_max_metric_difference':max([abs(v) for r in rows if not r['proposal']['accepted'] for v in r['difference_from_archived_unswitched'].values()],default=0.),
            'formal_infinite_horizon_certificate':False,'operational_callback':True}
        write(folder/'SUMMARY.json',result);summary[str(alpha)]=result
        csv_write(folder/'paired_post_switch.csv',[{'seed':r['seed'],'accepted':r['proposal']['accepted'],'SR':r['metrics']['SR'],'CR':r['metrics']['CR'],**{k:v for k,v in r['physical'].items() if k!='archived_unswitched_post'}} for r in rows])
        print(json.dumps({'alpha':alpha,'accepted':result['accepted'],'SR':result['SR'],'QP':result['QP_terminations']}),flush=True)
    write(O/'SWITCHING_RESULT.json',{'status':'complete','curve':summary,'protocol':protocol,'wall_seconds':time.perf_counter()-start})

if __name__=='__main__':main()
