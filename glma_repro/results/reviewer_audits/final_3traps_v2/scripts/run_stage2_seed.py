"""Matched frozen-trunk multi-seed projection ablation using the original PPO run loop.
Two arms restart semantic learning from an actual neutral-head, frozen-trunk
checkpoint. All original experiment files are read-only. No held-out feedback.
"""
import os
for k in ('HF_HUB_OFFLINE','TRANSFORMERS_OFFLINE','OPENBLAS_NUM_THREADS','OMP_NUM_THREADS'):os.environ[k]='1'
import argparse,copy,json,time,hashlib
from pathlib import Path
import numpy as np
import torch
from bench.run_m13_early_switch import ROOT,BASE,CALIBRATION,read,write,sha,threads,evaluate50
import train.train_ppo as t

def run_arm(root,arm,seed):
    root=Path(root).resolve()
    threads();torch.manual_seed(seed);np.random.seed(seed)
    src=BASE/'training/GLMA-Full__hocbf';full=torch.load(src/'last.pt',map_location='cpu',weights_only=False);frozen_file=src/'checkpoint.pt';frozen=copy.deepcopy(torch.load(frozen_file,map_location='cpu',weights_only=False)['policy']);frozen['semantic_head.weight'].zero_();frozen['semantic_head.bias'].fill_(-1.);start=int(full['stage2_started_episode'])
    reference=torch.load(ROOT/'results/reviewer_audits/interface_switch_projection_20261229_104424/B_projected_seed7/INITIAL_FROZEN_POLICY.pt',map_location='cpu',weights_only=False)['policy'];assert set(reference)==set(frozen) and all(torch.equal(reference[k],frozen[k]) for k in frozen),'Frozen initial state differs from seed7';assert start==130 and torch.count_nonzero(frozen['semantic_head.weight'])==0 and torch.equal(frozen['semantic_head.bias'],torch.full_like(frozen['semantic_head.bias'],-1.))
    nonhead=[n for n in frozen if not n.startswith('semantic_head.')];assert all(torch.equal(frozen[n],full['policy'][n]) for n in nonhead),'Source trunk was not stationary'
    folder=Path(root)/('B_'+arm+'_seed'+str(seed));folder.mkdir(parents=True,exist_ok=False)
    args=t.parser().parse_args([])
    for k,v in full['config'].items():
        if hasattr(args,k):setattr(args,k,v)
    args.output=str(folder);args.resume=True;args.seed=seed;args.reused_stage1_seed=7;args.episodes=320;args.wall_seconds=0.;args.aas_calibration=str(CALIBRATION);args.projection_ablation=(arm=='without_projection');args.reused_stage1_episodes=start
    assert args.max_steps==1400 and args.epochs==4 and args.batch_size==256 and args.semantic_weight==16 and args.latent_semantics
    state=copy.deepcopy(full);state['policy']=copy.deepcopy(frozen);state['next_episode']=start;state['history']=copy.deepcopy(full['history'][:start]);state['topo_values']=full['topo_values'][:start+1];state['steps']=sum(r['steps'] for r in state['history']);state['training_wall']=0.;state['semantic_buffer']=[];state['semantic_replay']=[];state['pending_pair']=None;state['epsilon_queue']=[];state['pending_navigation']=None;state['training_stage']=2;state['stage2_started_episode']=start
    # Fresh optimizer/RNG for both arms. The original boundary RNG was not saved;
    # therefore a matched projected control is rerun as well as the ablated arm.
    temp=[torch.nn.Parameter(torch.zeros_like(frozen['semantic_head.weight'])),torch.nn.Parameter(torch.zeros_like(frozen['semantic_head.bias']))]
    state['semantic_optimizer']=torch.optim.Adam(temp,lr=args.semantic_lr).state_dict();torch.manual_seed(seed);np.random.seed(seed);state['torch_rng']=torch.get_rng_state();state['numpy_rng']=np.random.get_state()
    torch.save(state,folder/'last.pt');torch.save({'policy':frozen,'config':full['config'],'aas_map':full['aas_map']},folder/'INITIAL_FROZEN_POLICY.pt')
    protocol={'arm':arm,'only_algorithm_difference':'Remove W_aff <- W_aff P_train at the original paired PPO updater; all other objective/schedules/hyperparameters unchanged.','source_checkpoint':str(frozen_file.relative_to(ROOT)),'source_sha256':sha(frozen_file),'original_stage2_start':start,'reused_stage1_episodes':start,'new_stage2_episodes':320-start,'stage2_seed':seed,'source_stage1_seed':7,'stage2_RNG_note':'Same freshly seeded Stage2 stream in both arms; not a bitwise replay of archived Full because its transition RNG was not saved.','head_initialization':'W_aff=0, b_aff=-1 reset on the final archived frozen trunk; exact tensor equality verified against the seed7 initial frozen policy.','frozen_nonhead_matches_archived_final':True,'calibration_sha256':sha(CALIBRATION),'heldout_feedback_into_training':False}
    write(folder/'ARM_PROTOCOL.json',protocol)
    original=t.paired_semantic_ppo_update;calls=[]
    def update(head,optimizer,records,age,*a,**kw):
        saved=getattr(head,'_anchor_features',None)
        if arm=='without_projection':head._anchor_features=None;kw['anchor_features']=None
        try:
            result=original(head,optimizer,records,age,*a,**kw);calls.append({'age':age,'projection_enabled':arm=='projected','epochs':result['epochs'],'kl':result['kl']});return result
        finally:head._anchor_features=saved
    t.paired_semantic_ppo_update=update
    wall=time.perf_counter();result=t.run(args);wall=time.perf_counter()-wall
    checkpoint=folder/'checkpoint.pt';after=torch.load(checkpoint,map_location='cpu',weights_only=False)['policy'];assert all(torch.equal(frozen[n],after[n]) for n in nonhead),'Non-head drift'
    assert result['episodes_trained']==320 and len(calls)==15
    cache=t.FrozenCache();policy=t.build_policy(cache);policy.load_state_dict(after);t.configure_training_stage(policy,True)
    P=t.training_anchor_projector(policy.semantic_head._anchor_features).double();W=policy.semantic_head.weight.detach().double();null=float((W@(torch.eye(W.shape[1],dtype=W.dtype)-P)).norm());rank=int(torch.linalg.matrix_rank(P,tol=1e-6))
    write(folder/'TRAINING_AUDIT.json',{'fresh_stage2_wall_seconds':wall,'new_training_episodes':320-start,'reused_stage1_episodes':start,'semantic_updates':calls,'frozen_nonhead_tensors_verified':len(nonhead),'projection_rank':rank,'head_weight_Frobenius_norm':float(W.norm()),'head_null_space_Frobenius_norm':null,'checkpoint_sha256':sha(checkpoint)})
    summary=evaluate50(checkpoint,folder/'evaluation50');write(folder/'RESULT.json',{'training':read(folder/'TRAINING_AUDIT.json'),'evaluation':summary});print(json.dumps({'arm':arm,'evaluation':summary,'head_null_norm':null}),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,required=True);p.add_argument('--arm',choices=['projected','without_projection'],required=True);p.add_argument('--seed',type=int,choices=[11,19],required=True);a=p.parse_args();run_arm(a.output,a.arm,a.seed)
