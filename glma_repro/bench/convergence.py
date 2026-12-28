"""Time-bounded development pilot. Never runs the multi-hour full benchmark."""
import os
for k in ('HF_HUB_OFFLINE','TRANSFORMERS_OFFLINE','OPENBLAS_NUM_THREADS','OMP_NUM_THREADS'):os.environ[k]='1'
import argparse,contextlib,json,time
from pathlib import Path
from train.train_ppo import parser,run,atomic_json,ROOT

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--seconds',type=float,default=180);p.add_argument('--episodes',type=int,default=250)
    p.add_argument('--output',default=str(ROOT/'results'/'convergence_pilot'));p.add_argument('--resume',action='store_true');a=p.parse_args()
    if not 15<=a.seconds<=240:raise ValueError('Pilot budget must be 15..240 seconds')
    out=Path(a.output);out.mkdir(parents=True,exist_ok=True)
    args=parser().parse_args(['--output',str(out),'--episodes',str(a.episodes),'--max-steps','800','--action-repeat','4','--action-gain','2.4',
        '--semantic-weight','0.05','--epochs','4','--wall-seconds',str(a.seconds),'--evaluate-initial','--development-eval','--train-curriculum'])
    args.resume=a.resume;start=time.perf_counter()
    with (out/'stdout.log').open('a') as f,contextlib.redirect_stdout(f):result=run(args)
    elapsed=time.perf_counter()-start
    atomic_json(out/'pilot_status.json',{'wall_seconds':elapsed,'budget_seconds':a.seconds,'under_5_minutes':elapsed<300,'gate_passed':result['convergence_gate_passed'],
        'initial_metrics':result['initial_evaluation']['metrics'],'final_metrics':result['evaluation_metrics'],
        'scope':'Development seeds 31000+ and TRAINING anchor prompts, not the final 50-seed test.','diagnosis':
        'Gate requires positive SR and an actual paired-development AAS increase. A failed gate must not be described as convergence.'})
    print(json.dumps({'wall_seconds':elapsed,'episodes':result['episodes_trained'],'steps':result['training_steps'],'initial':result['initial_evaluation']['metrics'],
        'final':result['evaluation_metrics'],'initial_topology_loss':result['initial_topology_loss'],'final_topology_loss':result['final_topology_loss'],
        'convergence_gate_passed':result['convergence_gate_passed'],'steps_per_second':result['cpu_training_steps_per_second']},indent=2))
if __name__=='__main__':main()
