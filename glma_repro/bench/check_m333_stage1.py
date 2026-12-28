"""Stage1-only training check; invocation is explicit and never part of pytest."""
import os
for key in ('HF_HUB_OFFLINE','TRANSFORMERS_OFFLINE','OPENBLAS_NUM_THREADS','OMP_NUM_THREADS'):os.environ[key]='1'
import argparse,contextlib,time,sys
from pathlib import Path
import torch
from baselines.factory import build_policy
from encoders.cache import FrozenCache
from core.metrics import load_aas
from train.train_ppo import run,make_env,tensors,atomic_json
from bench.run_m39_pilot import parser as pilot_parser,train_args
ROOT=Path(__file__).resolve().parents[1]


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--seed',type=int,default=7);parser.add_argument('--output',type=Path,default=ROOT/'results/m333');cli=parser.parse_args()
    cli.output.mkdir(parents=True,exist_ok=True)
    base=pilot_parser().parse_args(['--output',str(cli.output/'stage1'),'--episodes','140','--train-max-steps','1400','--epochs','4','--batch-size','256','--semantic-weight','16','--full-distance','--seed',str(cli.seed)])
    args=train_args(base,'full');args.stage1_only=True;args.evaluate_initial=False;args.dev_snapshot_every=0;args.wall_seconds=0;args.resume=False
    stream=sys.stdout
    args.progress_callback=lambda e:print(f'[Stage1 ep {e["episode"]}/140 | SR={sum(x["SR"] for x in e["history"])/len(e["history"]):.3f} | det={sum(x["ep_det_mag"] for x in e["history"])/len(e["history"]):.3f}]',file=stream,flush=True) if e['kind']=='train' else None
    with open(cli.output/'stage1_training.log','w') as log,contextlib.redirect_stdout(log):result=run(args)
    state=torch.load(Path(args.output)/'last.pt',map_location='cpu',weights_only=False);transition=state['stage2_started_episode']
    cache=FrozenCache();policy=build_policy(cache);policy.load_state_dict(state['policy']);policy.eval();W=load_aas(ROOT/'results/m36/calibration/aas_calibration.npz');forced=[]
    # Training has stopped. These held-out diagnostics never select a checkpoint.
    for anchor in range(3):
        omega=torch.full((3,),.05);omega[anchor]=.9
        hook=policy.semantic_head.register_forward_hook(lambda m,a,y:torch.logit(omega).expand_as(y))
        try:
            env=make_env(cache,policy,args,'hospital_wards_0',anchor,W,max_steps=1400);obs,_=env.reset(seed=31000)
            with torch.no_grad():
                while not env.finished:
                    action=policy.act(tensors(obs),True)[0].numpy()
                    for repeat in range(args.action_repeat):
                        obs,_,term,trunc,_=env.step(action,observe=repeat==args.action_repeat-1)
                        if term or trunc:break
            forced.append(env.episode_metrics())
        finally:hook.remove()
    neutral=result['evaluation_metrics'];rows=result['evaluation_episodes']+forced
    qp=sum(bool(r['shield_failure']) for r in rows);track=sum(r['tracking_bound_violations'] for r in rows)
    passed=transition is not None and neutral['SR']==1 and qp==0 and track==0 and neutral['mean_speed']>=.52 and forced[0]['mean_speed']>=.69 and forced[0]['AAS']>.85
    report={'GO':bool(passed),'transition_episode':transition,'episodes_completed':result['episodes_trained'],'transition_det_mag':result['training_episodes'][-1]['ep_det_mag'],'neutral':neutral,'forced_corners':forced,'QP':qp,'Track':track,'scope':'Training-only transition; held-out verification performed after training stops. No Stage2 episodes.'}
    atomic_json(cli.output/'STAGE1_CHECK.json',report)
    print(f'Transition={transition}; det={report["transition_det_mag"]:.4f}; neutral SR={neutral["SR"]:.3f}, speed={neutral["mean_speed"]:.4f}; QP={qp}, Track={track}',flush=True)
    for label,row in zip(('U','S','C'),forced):print(f'{label}: speed={row["mean_speed"]:.4f}, AAS={row["AAS"]:.4f}',flush=True)
    print('PASS' if passed else 'NO-GO',flush=True);return 0 if passed else 2

if __name__=='__main__':raise SystemExit(main())
