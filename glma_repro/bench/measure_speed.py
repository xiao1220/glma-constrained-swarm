"""Matched replay: identical states/references/tolerances, cached vs cold OSQP."""
import os
for k in ('HF_HUB_OFFLINE','TRANSFORMERS_OFFLINE','OPENBLAS_NUM_THREADS','OMP_NUM_THREADS'):os.environ[k]='1'
import json
from pathlib import Path
from time import perf_counter
import numpy as np
import torch
from core.hocbf_qp import HOCBFQP
from bench._cold_qp_reference import HOCBFQP as ColdQP
from encoders.cache import FrozenCache
from env.swarm_env import SwarmEnv
from models.glma_policy import GLMAPolicy

def measure(steps=48):
    torch.set_num_threads(1);torch.manual_seed(7);cache=FrozenCache();p=GLMAPolicy(cache.input_dim)
    result={};commands={}
    for name,cls in [('before',ColdQP),('after',HOCBFQP)]:
        env=SwarmEnv(cache,p.adapter,p.margin,p.actuator,max_steps=steps+1);env.reset(seed=101)
        env.solver=cls(env.plants,.12,2.,2.,eps_abs=1e-8,eps_rel=1e-8)
        start=perf_counter();actions=[]
        for i in range(steps):
            obs,r,t,tr,info=env.step(np.zeros((5,3)))
            actions.append(np.stack([s.pack() for s in env.states]))
            if t:raise RuntimeError('Timing replay terminated unexpectedly')
        wall=perf_counter()-start;commands[name]=np.array(actions)
        result[name]={'qp_latency_ms':float(np.mean(env.qp_times)),'environment_steps_per_second':steps/wall,'steps':steps}
    error=float(np.max(np.abs(commands['after']-commands['before'])))
    if error>2e-5:raise AssertionError(f'Warm/cold trajectories differ {error}')
    result['max_state_difference']=error
    result['scope']='Identical five-agent hospital trajectory, 0.02 s RK4 steps; no PPO optimization included.'
    result['qp_speedup']=result['before']['qp_latency_ms']/result['after']['qp_latency_ms']
    path=Path(__file__).resolve().parents[1]/'results'/'speed_comparison.json';path.write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2));return result
if __name__=='__main__':measure()
