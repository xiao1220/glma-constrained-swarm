"""Neutral-head restart on frozen trunk19, exact V2 190-episode protocol."""
from common import *
import argparse,copy,time,torch
import train.train_ppo as t
from bench.run_m3 import interpolation_sweep
from argparse import Namespace

def main():
    p=argparse.ArgumentParser();p.add_argument('--rng',type=int,choices=[7,19],required=True)
    p.add_argument('--resume',action='store_true');cli=p.parse_args();threads()
    folder=O/f'trunk19_rng{cli.rng}'
    if (folder/'RESULT.json').exists():print('Already complete',flush=True);return
    source=G/'results/reviewer_audits/final_e2e_seeds_v4/training/GLMA-Full_seed19'
    full=torch.load(source/'last.pt',map_location='cpu',weights_only=False)
    cp=torch.load(source/'checkpoint.pt',map_location='cpu',weights_only=False)
    frozen=copy.deepcopy(cp['policy']);names=[k for k in frozen if not k.startswith('semantic_head.')]
    assert full['stage2_started_episode']==132 and full['stage1_best']['episode']==60
    assert all(torch.equal(frozen[k],full['policy'][k]) and torch.equal(frozen[k],full['stage1_best']['policy'][k]) for k in names)
    frozen['semantic_head.weight'].zero_();frozen['semantic_head.bias'].fill_(-1.)
    args=t.parser().parse_args([])
    for k,v in full['config'].items():
        if hasattr(args,k):setattr(args,k,v)
    args.output=str(folder);args.seed=cli.rng;args.resume=True;args.episodes=320;args.wall_seconds=0.
    args.aas_calibration=str(CALIBRATION);args.reused_stage1_seed=19;args.reused_stage1_episodes=132
    args.checkpoint_every=5
    assert args.max_steps==1400 and args.epochs==4 and args.batch_size==256 and args.semantic_weight==16 and args.latent_semantics
    if not cli.resume:
        folder.mkdir(exist_ok=False)
        state=copy.deepcopy(full);state['policy']=copy.deepcopy(frozen)
        # Match V2's episode-clock130..319 for scenes/seed/reversal schedule.
        # The source actually completed132 Stage1 episodes. Its archived first130
        # records are bookkeeping only; they are not reported as this swap's training.
        start=130;state['next_episode']=start;state['history']=copy.deepcopy(full['history'][:start])
        state['topo_values']=full['topo_values'][:start+1];state['steps']=sum(r['steps'] for r in state['history'])
        state['training_wall']=0.;state['semantic_buffer']=[];state['semantic_replay']=[]
        state['pending_pair']=None;state['epsilon_queue']=[];state['pending_navigation']=None
        state['training_stage']=2;state['stage2_started_episode']=start
        temp=[torch.nn.Parameter(torch.zeros_like(frozen['semantic_head.weight'])),torch.nn.Parameter(torch.zeros_like(frozen['semantic_head.bias']))]
        state['semantic_optimizer']=torch.optim.Adam(temp,lr=args.semantic_lr).state_dict()
        torch.manual_seed(cli.rng);np.random.seed(cli.rng)
        state['torch_rng']=torch.get_rng_state();state['numpy_rng']=np.random.get_state()
        torch.save(state,folder/'last.pt')
        torch.save({'policy':frozen,'config':full['config'],'aas_map':full['aas_map']},folder/'INITIAL_FROZEN_POLICY.pt')
        write(folder/'ARM_PROTOCOL.json',{'source_checkpoint':str((source/'checkpoint.pt').relative_to(G)),
            'source_checkpoint_sha256':sha(source/'checkpoint.pt'),'source_training_seed':19,
            'source_stage1_completed_episodes':132,'source_selected_snapshot_zero_based':60,
            'source_snapshot_actor_authority':full['stage1_best']['ep_det_mag'],
            'all_nonhead_tensors_match_frozen_snapshot':True,'neutral_head':'W_aff=0,b_aff=-1',
            'Stage2_RNG_seed':cli.rng,'new_Stage2_episodes':190,'driver_clock':[130,319],
            'clock_note':'V2 matched clock controls scene/reversal/environment RNG schedule; not a new320-episode end-to-end run. Archived source first130 history records are bookkeeping only.',
            'protocol_source':'final_3traps_v2/scripts/run_stage2_seed.py projected arm',
            'trainer_sha256':sha(G/'train/train_ppo.py'),'calibration_sha256':sha(CALIBRATION),
            'checkpoints_every_episodes':5,'heldout_feedback_into_training':False})
    else:assert (folder/'last.pt').exists()
    def progress(x):
        if x['kind']=='train':
            r=x['history'][-1];print(json.dumps({'seed':cli.rng,'episode_clock':x['episode'],'active_age':r['semantic_age'],'new_episodes':x['episode']-130,'elapsed':x['elapsed']}),flush=True)
    args.progress_callback=progress
    if not (folder/'checkpoint.pt').exists() or not (folder/'metrics.json').exists() or not read(folder/'metrics.json')['training_complete']:
        t.run(args)
    end=torch.load(folder/'last.pt',map_location='cpu',weights_only=False)
    assert end['next_episode']==320 and len([r for r in end['history'][130:] if r['semantic_active']])==190
    assert all(torch.equal(frozen[k],end['policy'][k]) for k in names)
    cache=t.FrozenCache();policy=t.build_policy(cache);policy.load_state_dict(end['policy']);t.configure_training_stage(policy,True)
    P=t.training_anchor_projector(policy.semantic_head._anchor_features).double();W=policy.semantic_head.weight.detach().double()
    audit={'new_training_episodes':190,'stage2_rng':cli.rng,'frozen_nonhead_tensors_verified':len(names),
        'head_weight_Frobenius_norm':float(W.norm()),'head_null_space_Frobenius_norm':float((W@(torch.eye(32,dtype=W.dtype)-P)).norm()),
        'semantic_updates':[{k:r[k] for k in ['episode','semantic_age','semantic_update_kl']} for r in end['history'][130:] if r.get('semantic_update_epochs',0)>0],
        'checkpoint_sha256':sha(folder/'checkpoint.pt')}
    if not (folder/'TRAINING_AUDIT.json').exists():write(folder/'TRAINING_AUDIT.json',audit)
    if not (folder/'evaluation50/SUMMARY.json').exists():evaluation=evaluate50(folder/'checkpoint.pt',folder/'evaluation50')
    else:evaluation=read(folder/'evaluation50/SUMMARY.json')
    if not (folder/'INTERPOLATION400.json').exists():
        policy.eval();policy.requires_grad_(False)
        with torch.no_grad():interp=interpolation_sweep(cache,policy,None,policy,{'method':'GLMA-Full','shield':'hocbf'},end['config'],Namespace(action_gain=1.1,a_slew_max=.8,a_track_margin=.5,latent_semantics=True,action_repeat=4))
        write(folder/'INTERPOLATION400.json',interp)
    else:interp=read(folder/'INTERPOLATION400.json')
    write(folder/'RESULT.json',{'status':'complete','training':audit,'evaluation':evaluation,'interpolation':interp})
    print(json.dumps({'status':'complete','seed':cli.rng,'AAS':evaluation['AAS'],'rho':interp['interp_sweep_rho'],'span':interp['interp_sweep_speed_span']}),flush=True)

if __name__=='__main__':main()
