"""One 148-step inference prefix: force rejection AFTER a successful trial QP.
This is a rollback unit check, excluded from all switching-curve statistics.
"""
from common import *
import torch
from run_switching import candidate_transaction,warm_state,same_warm
from encoders.cache import FrozenCache
from baselines.factory import choose_action
from env.swarm_env import SwarmEnv
from core.metrics import load_aas

threads();cache=FrozenCache();model,cfg=load_policy(cache,G/'results/m3_full/training/GLMA-Full__hocbf/checkpoint.pt')
model.requires_grad_(False);spec=read(G/'assets/eval_manifest.json')['episodes'][0];plan=read(G/'results/m3_full/plan.json')
e=SwarmEnv(cache,model.adapter,model.margin,model.actuator,spec['scene_id'],spec['prompt_id'],cfg['modality'],cfg['no_llm'],True,plan['max_steps'],evaluation_map=load_aas(CALIBRATION),action_gain=plan['action_gain'],a_slew_max=plan['a_slew_max'],a_track_margin=plan['a_track_margin'],latent_semantics=plan['latent_semantics'])
obs,_=e.reset(seed=spec['seed'])
while e.tick<148:
    a=choose_action('GLMA-Full',None,model,obs,e,True)
    for j in range(4):obs,_,_,_,_=e.step(a,observe=j==3)
assert not e.finished and e.tick==148
previous_a=e.solver.previous_a.copy();previous_reference=e.solver.previous_reference.copy();native=e.solver._prob;warm=warm_state(e.solver);tick=e.semantic.tick
old=e.semantic._features.clone();candidate=old+.01*(cache.context(15,e.scene_id,e.modality,e.no_llm)-old)
original=e.semantic.propose;callback=[]
def forced_reject(*args,**kw):
    def reject(states,obstacles,delta,solution):
        callback.append(bool(np.isfinite(solution.u).all()))
        return False
    kw['continuation_check']=reject
    return original(*args,**kw)
e.semantic.propose=forced_reject
decision,transaction=candidate_transaction(e,candidate)
assert not decision.accepted and callback==[True]
assert decision.reason=='Continuing feasibility certificate failed'
assert np.array_equal(previous_a,e.solver.previous_a) and np.array_equal(previous_reference,e.solver.previous_reference)
assert e.solver._prob is native and same_warm(warm,warm_state(e.solver)) and e.semantic.tick==tick
assert torch.equal(e.context,old) and torch.equal(e.semantic._features,old)
write(O/'REJECTED_QP_ROLLBACK_VALIDATION.json',{'status':'pass','seed':spec['seed'],'prefix_steps':148,
    'trial_QP_success_verified':True,'forced_false_operational_gate_calls':1,'native_rejection_reason':decision.reason,
    'live_previous_a_difference_norm':float(np.linalg.norm(e.solver.previous_a-previous_a)),
    'live_previous_reference_difference_norm':float(np.linalg.norm(e.solver.previous_reference-previous_reference)),
    'live_OSQP_identity_and_exposed_vectors_unchanged':True,'semantic_tick_features_context_unchanged':True,
    'excluded_from_experimentB_curve':True,'extra_training_episodes':0,
    'scope':'Rejection after a successful candidate-QP solve; no infinite-horizon certificate claimed.'})
print('REJECTED_SUCCESSFUL_QP_ROLLBACK_PASS',flush=True)
