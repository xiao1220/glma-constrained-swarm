"""Non-destructive one-phase GLMA ablation, using the archived trainer's PPO code.
Navigation/topology and semantic head train from episode 1, with no maturity gate
or permanent trunk freezing. Two rollouts form one stationary antithetic pair;
its navigation batches are merged before PPO. Head PPO still uses six pairs.
"""
import os
for k in ('HF_HUB_OFFLINE','TRANSFORMERS_OFFLINE','OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','PYTHONDONTWRITEBYTECODE'):os.environ[k]='1'
import argparse,copy,difflib,inspect,json,time
from pathlib import Path
import numpy as np
import torch
import train.train_ppo as t
from bench.run_m13_early_switch import read,write,sha,threads,evaluate50,CALIBRATION
OUT=Path(__file__).resolve().parents[1];ROOT=OUT.parents[2]
FOLDER=OUT/'training/GLMA_joint__hocbf'
TRACE={'projection_calls':0,'projection_ranks':set(),'max_postprojection_null_norm':0.,'nav_update_pairs':0,'semantic_updates':[],'initial_trainable_names':None}

def configure_joint(policy,unused):
    if not hasattr(policy,'_joint_trainable_names'):
        policy._joint_trainable_names={n for n,p in policy.named_parameters() if p.requires_grad}
        TRACE['initial_trainable_names']=sorted(policy._joint_trainable_names)
        if not (FOLDER/'INITIAL_POLICY.pt').exists():
            assert not torch.count_nonzero(policy.semantic_head.weight)
            assert torch.equal(policy.semantic_head.bias,torch.full_like(policy.semantic_head.bias,-1.))
            torch.save({'policy':copy.deepcopy(policy.state_dict()),'trainable_names':TRACE['initial_trainable_names']},FOLDER/'INITIAL_POLICY.pt')
    for n,p in policy.named_parameters():p.requires_grad_(n in policy._joint_trainable_names)
    assert policy.semantic_head.weight.requires_grad and policy.adapter.layers[0].weight.requires_grad
    assert policy.goal_actor.weight.requires_grad and not policy.margin.weight.requires_grad if hasattr(policy.margin,'weight') else True
    policy.train(True)
    refresh_anchors(policy)

def refresh_anchors(policy):
    with torch.no_grad():
        policy.semantic_head._anchor_features=policy.condition_latent(policy.adapter(policy.training_anchor_contexts)).detach().clone()

def project_current_head(policy):
    refresh_anchors(policy)
    P=t.training_anchor_projector(policy.semantic_head._anchor_features)
    with torch.no_grad():policy.semantic_head.weight.copy_(policy.semantic_head.weight@P)
    rank=int(torch.linalg.matrix_rank(P.double(),tol=1e-6))
    residual=float((policy.semantic_head.weight.detach().double()@(torch.eye(P.shape[0],dtype=torch.float64)-P.double())).norm())
    TRACE['projection_calls']+=1;TRACE['projection_ranks'].add(rank)
    TRACE['max_postprojection_null_norm']=max(TRACE['max_postprojection_null_norm'],residual)

def head_update(*args,**kw):
    result=t.paired_semantic_ppo_update(*args,**kw)
    TRACE['semantic_updates'].append({'collection_age':int(args[3]),'epochs':result['epochs'],'kl':result['kl'],'step_scales':result['step_scales']})
    return result

def prepare():
    original=inspect.getsource(t.run);source=original
    replacements=[]
    def patch(old,new):
        nonlocal source
        count=source.count(old);assert count==1,(old[:100],count)
        source=source.replace(old,new,1);replacements.append({'old':old,'new':new})
    start=source.index('        semantic_active,semantic_age=semantic_phase(')
    end=source.index('        configure_training_stage(policy,semantic_active)',start)
    old=source[start:end]
    patch(old,'        semantic_active=True;semantic_age=episode\n        training_stage=1;stage2_started_episode=None # ONE phase, not a frozen Stage2.\n')
    source=source.replace('configure_training_stage(', 'configure_joint(')
    patch("        stage1_damping=stage1_lr_multiplier(episode,stage1_window) if not semantic_active else 1.","        stage1_damping=stage1_lr_multiplier(episode,history[-10:])")
    patch("        if hasattr(policy,'exploration_scale') and not semantic_active:","        if hasattr(policy,'exploration_scale'):")
    marker="        if semantic_active:\n            if paired is None:pending_pair['action_rng']=torch.get_rng_state()"
    patch(marker,"        collection_record=semantic_ppo_record(policy,semantic_context,semantic_record[0],semantic_record[1],semantic_sigma,0.)\n"+marker)
    patch('with measure_navigation_authority(policy,not semantic_active) as det_samples:','with measure_navigation_authority(policy,True) as det_samples:')
    patch('        defer_navigation=semantic_active\n        pending_navigation=None # Stage1 has no semantic pairs; Stage2 has no nav updates.', '''        # Preserve the original identical-context antithetic invariant. Navigation
        # PPO runs after BOTH rollouts, using both collected per-agent batches.
        defer_navigation=pending_pair is not None
        current_navigation={'batch':batch,'action_tensor':action_tensor,'advantages':advantages,'returns':returns,'old_logp':old_logp}
        if defer_navigation:
            assert pending_navigation is None
            pending_navigation=current_navigation
        else:
            assert pending_navigation is not None
            previous=pending_navigation
            batch={k:torch.cat([previous['batch'][k],batch[k]],dim=0) for k in batch}
            action_tensor=torch.cat([previous['action_tensor'],action_tensor],dim=0)
            advantages=torch.cat([previous['advantages'],advantages],dim=0)
            returns=torch.cat([previous['returns'],returns],dim=0)
            old_logp=torch.cat([previous['old_logp'],old_logp],dim=0)
            pending_navigation=None
            TRACE['nav_update_pairs']+=1''')
    patch('optimizer.step();loss_values.append(float(loss.detach()))','optimizer.step();project_current_head(policy);loss_values.append(float(loss.detach()))')
    patch('semantic_buffer.append(semantic_ppo_record(policy,semantic_context,sample,old_lp,semantic_sigma,semantic_return))',"collection_record['return']=float(semantic_return)\n                semantic_buffer.append(collection_record)")
    patch("value_explained_variance=float(1-(returns-old_value_vector).var(unbiased=False)/(returns.var(unbiased=False)+1e-8))","value_explained_variance=float(1-(current_navigation['returns']-old_value_vector).var(unbiased=False)/(current_navigation['returns'].var(unbiased=False)+1e-8))")
    patch("        ep['stage1_lr_damping']=stage1_damping","        ep['stage1_lr_damping']=stage1_damping\n        ep['joint_one_phase']=True;ep['joint_navigation_update']=not defer_navigation;ep['joint_projection_calls']=TRACE['projection_calls']")
    source=source.replace("'stage1_protocol':'authority_window_v33b'","'stage1_protocol':'joint_onephase_v3'")
    source=source.replace("saved['config'].get('stage1_protocol')!='authority_window_v33b'","saved['config'].get('stage1_protocol')!='joint_onephase_v3'")
    source=source.replace('Stage1 mature navigation; Stage2 frozen trunk with 12-episode on-policy antithetic paired PPO. Legacy replay algorithms are not used. Pair batch, Adam and RNG states are checkpointed.','Joint one-phase training: navigation/topology PPO after each identical-context antithetic pair; semantic PPO after six pairs, active from episode1. No maturity selection, rollback or permanent trunk freezing. Original detached head objective, schedules and training-anchor projection retained.')
    source=source.replace('Adapter/margin fixed within complete episodes; PPO updates between episodes.','Adapter/margin fixed within each two-episode antithetic pair; navigation PPO updates between pairs. Margin/actuator are the original fixed control-design modules.')
    source=source.replace('stats=paired_semantic_ppo_update(', 'stats=head_update(')
    generated=OUT/'scripts/joint_run_generated.py'
    if generated.exists():assert generated.read_text()==source
    else:generated.write_text(source)
    diff=''.join(difflib.unified_diff(original.splitlines(True),source.splitlines(True),fromfile='read_only/train/train_ppo.py::run',tofile='audit/scripts/joint_run_generated.py'))
    if not (OUT/'scripts/joint_run.patch').exists():(OUT/'scripts/joint_run.patch').write_text(diff)
    ns=dict(vars(t));ns.update(configure_joint=configure_joint,project_current_head=project_current_head,TRACE=TRACE,head_update=head_update,navigation_lr_multiplier=lambda episode,budget,age=0,active=False:1.,navigation_tail_multiplier=lambda age,active:1.)
    exec(compile(source,str(generated),'exec'),ns)
    return ns['run'],replacements

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--resume',action='store_true');args_cli=ap.parse_args();threads()
    assert ROOT.name=='glma_repro' and sha(CALIBRATION)=='d1a12126c65179ba0be68ab310ef055538a22b1d81ec12f6df98c8a2cc5494d0'
    FOLDER.mkdir(parents=True,exist_ok=args_cli.resume)
    args=t.parser().parse_args([]);archived=read(ROOT/'results/m3_full/training/GLMA-Full__hocbf/train_config.json')
    for k,v in archived.items():
        if hasattr(args,k):setattr(args,k,v)
    args.output=str(FOLDER);args.resume=args_cli.resume;args.episodes=320;args.seed=7;args.wall_seconds=0.;args.aas_calibration=str(CALIBRATION);args.joint_ablation=True
    args.dev_snapshot_every=0;args.stage1_only=False
    assert args.max_steps==1400 and args.epochs==4 and args.batch_size==256 and args.semantic_weight==16 and args.topo_weight==10 and not args.no_ltopo and not args.no_shield and args.encoder_type=='attention' and args.latent_semantics
    protocol={'ablation':'joint_one_phase','training_seed':7,'training_episodes':320,'max_physics_steps':1400,'source_training_config':'results/m3_full/training/GLMA-Full__hocbf/train_config.json','source_training_config_sha256':sha(ROOT/'results/m3_full/training/GLMA-Full__hocbf/train_config.json'),'source_train_code_sha256':sha(ROOT/'train/train_ppo.py'),'differences':['Semantic exploration/head PPO active from the first episode, with original active-age schedules starting at zero.','All originally trainable navigation/critic/adapter/LayerNorm parameters remain trainable throughout; original fixed margin/actuator remain fixed.','Navigation PPO uses both rollouts after each pair (4 epochs; batch256), preserving identical-context/old-mean pairing. Semantic PPO uses the original six-pair batch and detached feature records.','No maturity transition or best-trunk rollback; original training-metric LR damping, navigation exploration target and KL threshold retained.','Original training-anchor rank2 projection retained at semantic steps; refreshed/applied after each navigation step because the anchor span now moves.'],'common_settings':{k:getattr(args,k) for k in ['action_gain','action_repeat','gamma','gae_lambda','target_kl','a_track_margin','a_slew_max','topo_weight','semantic_weight','semantic_lr','semantic_epochs','semantic_target_kl','pair_adv_scale','modality','latent_dim','finite_episode','train_curriculum']},'calibration_sha256':sha(CALIBRATION),'test_seeds':list(range(42000,42050)),'heldout_feedback_into_training':False,'interpretation_scope':'One seed, one concrete matched-budget one-phase optimizer schedule; this is not an exhaustive optimization/tuning comparison. Objectives retain original stop-gradient separation (navigation/topology vs episodic head), not a new end-to-end pathwise style-gradient algorithm.'}
    if not (OUT/'JOINT_PROTOCOL.json').exists():write(OUT/'JOINT_PROTOCOL.json',protocol)
    def progress(v):
        if v['kind']=='train':
            h=v['history'];print(json.dumps({'episode':v['episode'],'elapsed':round(v['elapsed'],2),'train_SR_last10':float(np.mean([r['SR'] for r in h])),'speed_last10':float(np.mean([r['mean_speed'] for r in h])),'semantic_updates':len(TRACE['semantic_updates']),'nav_pairs':TRACE['nav_update_pairs']}),flush=True)
    args.progress_callback=progress
    run,_=prepare();wall=time.perf_counter();result=run(args);elapsed=time.perf_counter()-wall
    assert result['training_complete'] and result['episodes_trained']==320
    history=result['training_episodes'];assert all(h['semantic_active'] and h['joint_one_phase'] and h['training_stage']==1 and h['stage2_started_episode'] is None and h['navigation_lr_multiplier']==1. for h in history)
    assert sum(h['joint_navigation_update'] for h in history)==160
    assert sum(h['semantic_update_epochs']>0 for h in history)==26
    initial=torch.load(FOLDER/'INITIAL_POLICY.pt',map_location='cpu',weights_only=False)['policy'];state=torch.load(FOLDER/'checkpoint.pt',map_location='cpu',weights_only=False)['policy'];changes={k:float((state[k].double()-initial[k].double()).norm()) for k in initial if state[k].is_floating_point()}
    audit={'training_episodes':320,'training_wall_seconds_reported':result['training_wall_seconds'],'training_plus_final_dev_wall_seconds':elapsed,'navigation_pair_updates':160,'semantic_updates':TRACE['semantic_updates'],'projection_calls':TRACE['projection_calls'],'projection_ranks':sorted(TRACE['projection_ranks']),'maximum_postprojection_null_Frobenius_norm':TRACE['max_postprojection_null_norm'],'initial_trainable_names':TRACE['initial_trainable_names'],'parameter_L2_changes':changes,'final_topology_loss':result['final_topology_loss'],'checkpoint_sha256':sha(FOLDER/'checkpoint.pt'),'calibration_sha256':sha(CALIBRATION),'all_parameters_finite':all(torch.isfinite(x).all().item() for x in state.values() if x.is_floating_point())}
    write(OUT/'TRAINING_AUDIT.json',audit)
    evaluation=evaluate50(FOLDER/'checkpoint.pt',OUT/'evaluation50')
    write(OUT/'RESULT.json',{'training':audit,'evaluation':evaluation})
    print('JOINT_TRAINING_AND_50_EVAL_COMPLETE',flush=True)

if __name__=='__main__':main()
