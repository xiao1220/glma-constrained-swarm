"""Exact original two-stage train.train_ppo.run, without monkeypatches or reused weights."""
import os
for k in ('HF_HUB_OFFLINE','TRANSFORMERS_OFFLINE','OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','VECLIB_MAXIMUM_THREADS','PYTHONDONTWRITEBYTECODE'):os.environ[k]='1'
import argparse,inspect,json
from pathlib import Path
import numpy as np
import torch
import train.train_ppo as t
from bench.run_m13_early_switch import threads,evaluate50,read,write,sha,CALIBRATION
O=Path(__file__).resolve().parents[1];G=O.parents[2]
def main():
 p=argparse.ArgumentParser();p.add_argument('--seed',type=int,choices=[11,19],required=True);p.add_argument('--resume',action='store_true');cli=p.parse_args();threads();folder=O/'training'/f'GLMA-Full_seed{cli.seed}';resultfile=O/f'seed{cli.seed}_RESULT.json'
 if resultfile.exists():print('Already complete',cli.seed,flush=True);return
 if not cli.resume:folder.mkdir(parents=True,exist_ok=False);assert not (folder/'last.pt').exists()
 else:assert (folder/'last.pt').exists()
 original=read(G/'results/m3_full/training/GLMA-Full__hocbf/train_config.json');args=t.parser().parse_args([])
 for k,v in original.items():
  if hasattr(args,k):setattr(args,k,v)
 args.output=str(folder);args.seed=cli.seed;args.aas_calibration=str(CALIBRATION)
 assert args.resume and args.episodes==320 and args.max_steps==1400 and args.checkpoint_every==5 and args.epochs==4 and args.batch_size==256 and args.semantic_weight==16 and args.policy_kind=='GLMA-Full' and args.encoder_type=='attention' and not args.no_ltopo and not args.no_shield
 assert sha(CALIBRATION)==sha(G/'results/m3_full/shared/aas_calibration.npz')=='d1a12126c65179ba0be68ab310ef055538a22b1d81ec12f6df98c8a2cc5494d0'
 before=read(O/'INITIAL_INTEGRITY.json');assert sha(G/'train/train_ppo.py')==before['protected']['train/train_ppo.py'];assert Path(inspect.getsourcefile(t.run)).resolve()==G/'train/train_ppo.py'
 diff={k:{'archived':original[k],'new':getattr(args,k)} for k in original if hasattr(args,k) and original[k]!=getattr(args,k)};assert set(diff)=={'seed','output','aas_calibration'},diff
 protocol={'seed':cli.seed,'from_scratch':not cli.resume,'unmodified_trainer':'train/train_ppo.py::run','trainer_sha256':sha(G/'train/train_ppo.py'),'source_config_sha256':sha(G/'results/m3_full/training/GLMA-Full__hocbf/train_config.json'),'only_config_differences':diff,'checkpoint_every':5,'episodes':320,'max_steps':1400,'thread_limits':1,'calibration_sha256':sha(CALIBRATION),'algorithm_changes':False,'heldout_feedback_into_training':False}
 if not (folder/'AUDIT_PROTOCOL.json').exists():write(folder/'AUDIT_PROTOCOL.json',protocol)
 def progress(v):
  if v['kind']=='train':
   h=v['history'];print(json.dumps({'seed':cli.seed,'episode':v['episode'],'elapsed':round(v['elapsed'],2),'stage':h[-1]['training_stage'],'transition_after_episode':h[-1]['stage2_started_episode'],'SR_last10':float(np.mean([r['SR'] for r in h]))}),flush=True)
 args.progress_callback=progress
 if not (folder/'checkpoint.pt').exists() or not (folder/'metrics.json').exists() or not read(folder/'metrics.json')['training_complete']:result=t.run(args)
 else:result=read(folder/'metrics.json')
 assert result['training_complete'] and result['episodes_trained']==320
 last=torch.load(folder/'last.pt',map_location='cpu',weights_only=False);assert last['next_episode']==320 and len(last['history'])==320;start=last['stage2_started_episode'];active=[r['episode'] for r in last['history'] if r['semantic_active']];assert (start==active[0] if active else start is None)
 train={'seed':cli.seed,'training_complete':True,'training_episodes':320,'training_steps':result['training_steps'],'training_wall_seconds':result['training_wall_seconds'],'initial_topology_loss':result['initial_topology_loss'],'final_topology_loss':result['final_topology_loss'],'stage1_completed_episodes_at_transition':start,'first_stage2_episode_ordinal':start+1 if start is not None else None,'stage2_episodes':len(active),'checkpoint_sha256':sha(folder/'checkpoint.pt'),'unmodified_trainer_sha256':sha(G/'train/train_ppo.py'),'all_parameters_finite':all(torch.isfinite(x).all().item() for x in last['policy'].values() if x.is_floating_point())};assert train['all_parameters_finite']
 if not (folder/'TRAINING_AUDIT.json').exists():write(folder/'TRAINING_AUDIT.json',train)
 evaluation=evaluate50(folder/'checkpoint.pt',O/f'seed{cli.seed}_evaluation50');write(resultfile,{'status':'complete','training':train,'evaluation':evaluation});print(json.dumps({'seed':cli.seed,'status':'complete','AAS':evaluation['AAS']}),flush=True)
if __name__=='__main__':main()
