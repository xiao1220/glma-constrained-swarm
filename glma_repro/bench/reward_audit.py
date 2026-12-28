"""Training-reference physics rollouts for reward auditing ONLY.
This reference controller is never used by GLMA execution or PPO rollouts.
Matrices are discounted actual rewards recomputed on recorded 6-DOF trajectories;
rows are frozen training-text intent weights, columns are physical profiles.
"""
import numpy as np
from env.swarm_env import SwarmEnv,progress_style_reward
from env.geometry import clearance

def collect(cache,policy,profiles=None,return_metrics=False,noise_std=0.,noise_seed=1700):
    records=[];metrics=[]
    for speed,height in (profiles or ((.78,1.42),(.55,1.70),(.435,1.42))):
        env=SwarmEnv(cache,policy.adapter,policy.margin,policy.actuator,'hospital_wards_0',0,max_steps=2400,semantic_weight=0.,latent_semantics=True)
        env.reset(seed=700);features=[];rng=np.random.default_rng(noise_seed);noise=np.zeros((5,3))
        while not env.finished:
            pos=env._positions();relative=env.goals-pos;horizontal=np.linalg.norm(relative[:,:2],axis=1)
            t=np.clip((horizontal-.35)/.85,0,1);target=1.4+(height-1.4)*t*t*(3-2*t)
            delta=relative.copy();delta[:,2]=-target-pos[:,2]
            vel=delta/np.maximum(np.linalg.norm(delta,axis=1,keepdims=True),1e-9)*np.minimum(speed,.9*np.linalg.norm(delta,axis=1,keepdims=True))
            # Match the policy's explicit cruise-height feedback rather than
            # spreading the vertical correction along a distant 3-D goal ray.
            vel[:,2]=np.clip(.4*(-target-pos[:,2]),-.2,.2)
            if len(features)%4==0:noise=rng.normal(0.,noise_std,(5,3))
            vel=vel+noise # Held across four physics steps, matching PPO action cadence.
            previous_best=env.best_distance.copy();previous_acc=env.last_acc.copy()
            env.step(np.concatenate([vel,np.zeros((5,3))],axis=1),observe=False)
            if env.shield_failure:raise RuntimeError('Reference audit QP failure: '+env.failure_reason)
            p=env._positions();v=np.stack([s.v for s in env.states]);d=np.linalg.norm(env.goals-p,axis=1)
            acc=(v-env.velocities[-2])/env.dt
            features.append({'progress':np.maximum(previous_best-d,0.),'height':-p[:,2],'clearance':clearance(p,env.shapes),'jerk':np.linalg.norm(acc-previous_acc,axis=1)/env.dt,'speed':np.linalg.norm(v,axis=1),'distance':d,'base':sum(z for k,z in env.reward_components[-1].items() if k!='semantic_cost')})
        if not env.success:raise RuntimeError('Reference profile failed to finish: '+str(env.episode_metrics()))
        records.append(features);metrics.append(env.episode_metrics())
    return (records,metrics) if return_metrics else records

def intent_weights(cache):
    e=cache.data['text'][:3];scores=e@e.T;w=np.exp(8*(scores-scores.max(1,keepdims=True)));return w/w.sum(1,keepdims=True)

def matrix(records,weights,gamma=.995,strength=8.):
    values=np.zeros((len(weights),len(records)))
    for i,w in enumerate(weights):
        for j,features in enumerate(records):
            for t,f in enumerate(features):
                style=progress_style_reward(f['progress'],.02,f['height'],f['clearance'],f['jerk'],w,strength,f['distance'],speed=f['speed']).mean()
                values[i,j]+=.1*(f['base']+style)*gamma**(t/4.)
    return values
