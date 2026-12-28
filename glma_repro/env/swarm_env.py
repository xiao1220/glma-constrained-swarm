"""Five-agent NED rigid-body Gym environment, using Milestone 1 kernels directly.
This native NumPy/RK4 testbed is NOT AirSim, Isaac Sim or paper-result recovery.
Policy controls bounded acceleration residuals around a geometric goal controller.
"""
import copy,json
from collections import deque
from pathlib import Path
from time import perf_counter
import numpy as np
import torch
import gymnasium as gym
from gymnasium import spaces
from core.dynamics import RigidState,Quadrotor,QuadrotorParams,tracking_reference
from core.hocbf_qp import HOCBFQP,AccelerationHOCBFQP,SemanticZOH,QPInfeasible
from core.metrics import success_rate,collision_rate,normalized_jerk,social_comfort_score,cosine_aas
from core.manifold import CertifiedAdapter,LipschitzMargin,LatentActuatorMap
from encoders.cache import FrozenCache
from env.geometry import DOMAINS,SCENE_IDS,Shape,scene_shapes,sphere_cover,ray_directions,raycast,clearance
ROOT=Path(__file__).resolve().parents[1]


def write_eval_manifest(path=None):
    episodes=[];seed=42000
    for domain,count in zip(DOMAINS,(17,17,16)):
        for i in range(count):
            episodes.append({'seed':seed,'domain':domain,'scene_id':f'{domain}_{i%4}','prompt_id':12+i%3});seed+=1
    data={'scope':'New reproduction protocol, not recovered manuscript test seeds','agents':5,'coordinate_system':'NED','dt':.02,'max_steps':500,
          'paired_seed_rule':'Every compared method uses this identical list and same seeded domain randomization.',
          'success':'All agents within 0.35 m of assigned goal and speed <= 0.25 m/s; no collision or shield failure.',
          'collision':'Any sampled shape clearance <= body radius 0.12 m, inter-agent distance <= 0.24 m, or world-boundary crossing.',
          'shield_failure':'Terminate on QPInfeasible; report separately; not a fabricated collision.',
          'timeout':'Truncate after max_steps without success. Timeout is not success and not automatically collision.',
          'collision_sampling':'At every 0.02 s RK4 step; no continuous swept-volume collision certificate.',
          'domain_randomization':{'mass_inertia_drag_fraction':.1},'episodes':episodes,
          'heldout_geometry':['cluttered_lab','nonconvex_gantry'],'training_seed_start':1000}
    (Path(path) if path else ROOT/'assets'/'eval_manifest.json').write_text(json.dumps(data,indent=2)+'\n')
    return data


def progress_style_reward(progress,dt,height,shape_dist,jerk,weights,strength,distance=None,speed=None):
    """Bounded per-new-metre target scores; equal maxima for pure training intents.
    This uses frozen TRAINING text weights only, never evaluation AAS or IDs.
    """
    forward=np.maximum(np.asarray(progress)/dt,0.)
    speed=forward if speed is None else np.asarray(speed)
    height=np.asarray(height);jerk=np.asarray(jerk)
    # Pseudo-Huber tracking costs retain useful tails; bounded rational scores
    # cannot turn goal progress negative or pay for stationary hovering.
    huber=lambda x:np.sqrt(1+np.asarray(x)**2)-1
    urgency=1/(1+huber((speed-.78)/.22)+2*huber((height-1.42)/.16))
    safety=1/(1+huber((speed-.61)/.16)+2*huber((height-1.69)/.18))
    care=1/(1+huber((speed-.43)/.14)+huber((height-1.42)/.18)+.75*huber(jerk/2.))
    score=weights[0]*urgency+weights[1]*safety+weights[2]*care
    taper=1. if distance is None else np.clip((np.asarray(distance)-.35)/.85,0.,1.)**2
    return strength*np.maximum(progress,0.)*score*taper


class SwarmEnv(gym.Env):
    metadata={'render_modes':[]}
    def __init__(self,cache=None,adapter=None,margin=None,actuator=None,scene_id='hospital_wards_0',
                 prompt_id=0,modality='full',no_llm=False,shield=True,max_steps=500,dt=.02,evaluation_map=None,
                 action_gain=.3,speed_multiplier=1.,density=None,sensor_lag=0.,semantic_weight=0.,training_curriculum=0.,workspace_guard=True,k1=2.,k2=2.,shield_space='acceleration',a_track_margin=.5,a_slew_max=.8,latent_semantics=False):
        self.cache=cache or FrozenCache();self.scene_id=scene_id;self.prompt_id=int(prompt_id)
        self.modality=modality;self.no_llm=no_llm;self.shield=bool(shield);self.max_steps=int(max_steps);self.dt=float(dt);self.n=5
        if self.dt<=0 or self.max_steps<4:raise ValueError('dt>0 and max_steps>=4 required')
        self.adapter=adapter or CertifiedAdapter(self.cache.input_dim,32)
        self.margin=margin or LipschitzMargin(self.adapter.latent_dim,.25,.3)
        self.actuator=actuator or LatentActuatorMap(self.adapter.latent_dim)
        self.latent_semantics=bool(latent_semantics);self.a_slew_max=float(a_slew_max)
        self.shield_space=shield_space;self.a_track_margin=float(a_track_margin)
        self.workspace_guard=bool(workspace_guard);self.k1=float(k1);self.k2=float(k2)
        self.action_gain=float(action_gain);self.speed_multiplier=float(speed_multiplier);self.density=density
        self.sensor_lag=float(sensor_lag);self.semantic_weight=float(semantic_weight);self.training_curriculum=float(training_curriculum)
        if self.action_gain<=0 or self.speed_multiplier<=0 or self.sensor_lag<0:raise ValueError('Invalid control/stress settings')
        self.evaluation_map=evaluation_map;self.directions=ray_directions();self.body_radius=.12
        self.action_space=spaces.Box(-np.inf,np.inf,(self.n,6),np.float32)
        self.observation_space=spaces.Dict({'proprio':spaces.Box(-np.inf,np.inf,(self.n,21),np.float32),
            'rays':spaces.Box(-1,1,(self.n,len(self.directions),4),np.float32),
            'neighbors':spaces.Box(-np.inf,np.inf,(self.n,self.n-1,6),np.float32),
            'context':spaces.Box(-np.inf,np.inf,(self.cache.input_dim,),np.float32),
            'humans':spaces.Box(-np.inf,np.inf,(self.n,4,6),np.float32)})

    def reset(self,seed=None,options=None):
        super().reset(seed=seed);options=options or {}
        self.scene_id=options.get('scene_id',self.scene_id);self.prompt_id=int(options.get('prompt_id',self.prompt_id))
        self.shapes=scene_shapes(self.scene_id)
        if self.density is not None:
            # Density is measured in a declared 6 x 4.5 x 2 m placement volume.
            # Extra humans are static; speed_multiplier is EGO commanded speed.
            count=int(round(float(self.density)*54));existing=sum(s.human for s in self.shapes)
            for j in range(max(0,count-existing)):
                c=self.np_random.uniform([-3.,-.8,-2.3],[3.,3.7,-.3])
                self.shapes.append(Shape('sphere',tuple(c),(.22,),True))
        self.obstacles=sphere_cover(self.shapes)
        template=QuadrotorParams(1.,np.diag([.02,.02,.035]),.2,5.,.02,drag=.08)
        self.plants=[Quadrotor(template.randomized(self.np_random,.1)) for _ in range(self.n)]
        self.states=[RigidState([x,-3.5,-1.4],np.zeros(3),np.eye(3),np.zeros(3)) for x in np.linspace(-2,2,self.n)]
        self.goals=np.array([[x,4.,-1.4] for x in np.linspace(-2,2,self.n)])
        solver_class=AccelerationHOCBFQP if self.shield_space=='acceleration' else HOCBFQP
        extra={'a_track_margin':self.a_track_margin,'a_slew_max':self.a_slew_max,'control_dt':self.dt,'a_min':-1.2*self.speed_multiplier,'a_max':1.2*self.speed_multiplier} if self.shield_space=='acceleration' else {}
        self.solver=solver_class(self.plants,self.body_radius,k1=self.k1,k2=self.k2,eps_abs=1e-8,eps_rel=1e-8,
            workspace_bounds=[[-3.85,3.85],[-3.85,4.85],[-3.35,-.3]] if self.workspace_guard else None,**extra)
        self.context=self.cache.context(self.prompt_id,self.scene_id,self.modality,self.no_llm)
        if 'context_override' in options:
            # Evaluation-only callers may supply an interpolation of real cached
            # embeddings; no prompt label or control command enters this path.
            context=torch.as_tensor(options['context_override'],dtype=self.context.dtype).detach().clone()
            if context.shape!=self.context.shape or not torch.isfinite(context).all():raise ValueError('Invalid interpolated context')
            self.context=context
        # Optional TRAINING-ONLY start curriculum. Evaluation always uses canonical starts.
        # Sample physically clear, C_star-valid starts; never change goal/termination thresholds.
        if self.training_curriculum>0:
            start_y=-3.5+min(self.training_curriculum,1.)*6.9
            candidate=[RigidState([x,start_y,-1.8],np.zeros(3),np.eye(3),np.zeros(3)) for x in np.linspace(-2,2,5)]
            trial=self.solver.barriers(candidate,self.obstacles,.25)
            if np.all(trial.h>=0):self.states=candidate
        if options.get('reverse_route',False):
            candidate=[RigidState(g,np.zeros(3),np.eye(3),np.zeros(3)) for g in self.goals]
            if np.all(self.solver.barriers(candidate,self.obstacles,.25).h>=0):
                targets=self._positions().copy();self.states=candidate;self.goals=targets
        self.best_distance=np.linalg.norm(self.goals-self._positions(),axis=1)
        self._observation_history=deque(maxlen=int(round(self.sensor_lag/self.dt))+1)
        # Immutable hold snapshot; PPO updates happen after complete episodes.
        adapter=copy.deepcopy(self.adapter).eval().requires_grad_(False);margin=copy.deepcopy(self.margin).eval().requires_grad_(False)
        self.actuator_hold=copy.deepcopy(self.actuator).eval().requires_grad_(False)
        self.semantic=SemanticZOH(adapter,margin,self.context)
        self.semantic_weights=np.full(3,1/3)
        # Reward intent uses frozen training text geometry ONLY; it is never a control lookup.
        text=self.context.numpy()[:self.cache.data['text'].shape[1]]
        scores=self.cache.data['text'][:3]@text/max(np.linalg.norm(text),1e-12)
        self.reward_weights=np.exp(8*(scores-scores.max()));self.reward_weights/=self.reward_weights.sum()
        self.reference_filtered=np.zeros((5,3));self.velocity_reference_filtered=np.zeros((5,3))
        self.failure_reason=None;self.collision_reason=None;self.tick=0;self.collision=False;self.success=False;self.shield_failure=False;self.finished=False
        self.positions=[self._positions()];self.velocities=[np.stack([s.v for s in self.states])]
        self.arrival_paid=np.zeros(self.n,dtype=bool);self.tracking_errors=[];self.reward_components=[];self.behavior=[];self.step_times=[];self.qp_times=[];self.rewards=[];self.h_min=float('inf');self.last_acc=np.zeros((self.n,3))
        return self._observe(),{'scene_id':self.scene_id,'delta':self.semantic.delta}

    def _positions(self):return np.stack([s.p for s in self.states])

    def _observe(self):
        p=self._positions();v=np.stack([s.v for s in self.states])
        proprio=np.stack([np.r_[s.pack(),goal-s.p] for s,goal in zip(self.states,self.goals)]).astype(np.float32)
        rays=raycast(p,self.directions,self.shapes)/10.
        tokens=np.concatenate([np.broadcast_to(self.directions,(self.n,*self.directions.shape)),rays[...,None]],-1).astype(np.float32)
        neighbors=np.stack([np.concatenate([p[np.arange(self.n)!=i]-p[i],v[np.arange(self.n)!=i]-v[i]],-1) for i in range(self.n)]).astype(np.float32)
        humans=np.zeros((self.n,4,6),np.float32)
        for j,shape in enumerate([s for s in self.shapes if s.human][:4]):
            humans[:,j,:3]=np.asarray(shape.center)-p;humans[:,j,3:]=[1.,.5,.4]
        obs={'proprio':proprio,'rays':tokens,'neighbors':neighbors,'context':self.context.numpy().copy(),'humans':humans}
        self._observation_history.append(obs)
        return {k:v.copy() for k,v in self._observation_history[0].items()}

    def base_reference(self):
        """No goal autopilot. Only the learned actor commands translation."""
        return np.zeros((self.n,3))

    def acceleration_reference(self,action):
        action=np.asarray(action,float)
        if action.shape not in ((self.n,3),(self.n,6)) or not np.isfinite(action).all():raise ValueError('Expected finite N x3 or N x6 commands')
        if action.shape[1]==6:
            # At deterministic inference these are exactly sigmoid(W_aff z+b_aff).
            # During PPO, logits are deterministic telemetry, excluded from action density.
            omega=1/(1+np.exp(-np.clip(action[:,3:],-40,40)))
            self.semantic_weights=omega.mean(0)
            # Policy density is over physical velocity. Last3 are telemetry only;
            # all omega effects on mean/variance are differentiable in the policy.
            velocity=action[:,:3].copy();norm=np.linalg.norm(velocity,axis=1,keepdims=True)
            velocity*=np.minimum(1.,1.05/np.maximum(norm,1e-12))
            # Smooth ALL nominal physical velocity channels before the existing
            # acceleration governor/QP; no clipping of safe acceleration output.
            delta_v=velocity-self.velocity_reference_filtered
            length=np.linalg.norm(delta_v,axis=1,keepdims=True)
            self.velocity_reference_filtered+=delta_v*np.minimum(1.,.8*self.dt/np.maximum(length,1e-12))
            velocity=self.velocity_reference_filtered.copy()
            desired=1.5*(velocity-np.stack([s.v for s in self.states]))
        else:desired=self.action_gain*self.speed_multiplier*np.tanh(action)
        norms=np.linalg.norm(desired,axis=1,keepdims=True)
        return desired*np.minimum(1.,1.2*self.speed_multiplier/np.maximum(norms,1e-12))

    def motor_reference(self,action):return self.rotors_from_acceleration(self.acceleration_reference(action))

    def rotors_from_acceleration(self,acceleration):
        refs=[]
        for plant,state,desired_acc in zip(self.plants,self.states,acceleration):
            desired_acc=desired_acc+plant.params.drag*state.v/plant.params.mass
            virtual_target=state.p+(desired_acc+1.8*state.v)/1.2
            refs.append(tracking_reference(plant,state,virtual_target,kR=3.,kw=.5))
        # Inverse G shapes the NOMINAL reference into the latent envelope.
        # Never clips or modifies the final OSQP output.
        z=self.semantic.code
        with torch.no_grad():
            omega=torch.sigmoid(self.actuator_hold.weight_head(z)).numpy();mid=.5;half=.5
            ratio=np.clip((np.array(refs)-mid)/(half*omega),-1+1e-7,1-1e-7)
            raw=half*np.arctanh(ratio)
            return self.actuator_hold(z,torch.tensor(raw,dtype=torch.float32)).numpy().astype(float)

    def propose_semantics(self,prompt_id,continuation_check=None):
        """All mid-episode updates go through full Theorem 2/3 guard.
        Without a continuing-feasibility certificate, retain the current hold.
        """
        if self.finished:raise RuntimeError('Episode ended')
        features=self.cache.context(prompt_id,self.scene_id,self.modality,self.no_llm)
        decision=self.semantic.propose(features,self.tick+1,self.solver,self.states,self.obstacles,
            (self.acceleration_reference(np.zeros((5,3))) if self.shield_space=='acceleration' else self.motor_reference(np.zeros((5,3)))),continuation_check=continuation_check)
        if decision.accepted:self.context=features;self.prompt_id=int(prompt_id)
        return decision

    def step(self,action,observe=True):
        if self.finished:raise RuntimeError('reset required after episode end')
        start=perf_counter();old_dist=np.linalg.norm(self.goals-self._positions(),axis=1);a_safe=self.acceleration_reference(action);u=None
        try:
            if self.shield_space=='acceleration':
                if self.shield:
                    answer=self.solver.solve(self.states,self.obstacles,self.semantic.delta,a_safe);a_safe=answer.u;self.qp_times.append(answer.total_ms)
                if not self.shield:a_safe=self.solver.nominal_rate_limit(a_safe)
                u=self.rotors_from_acceleration(a_safe)
            else:
                u=self.rotors_from_acceleration(a_safe)
                if self.shield:
                    answer=self.solver.solve(self.states,self.obstacles,self.semantic.delta,u);u=answer.u;self.qp_times.append(answer.total_ms)
            self.states=[plant.step(state,cmd,self.dt) for plant,state,cmd in zip(self.plants,self.states,u)]
        except QPInfeasible as exc:
            self.shield_failure=True;self.failure_reason=str(exc);self.finished=True
            self.reward_components.append({'QP_failure':-20.});self.rewards.append(-20.);self.step_times.append((perf_counter()-start)*1000)
            # No fake duplicate physics sample is appended on an infeasible solve.
            return self._observe(),-20.,True,False,{'collision':False,'success':False,'shield_failure':True,'agent_rewards':np.full(self.n,-20.),'agent_navigation_rewards':np.full(self.n,-20.),'agent_style_rewards':np.zeros(self.n),'episode':self.episode_metrics()}

        self.tick+=1;p=self._positions();v=np.stack([s.v for s in self.states]);acc=(v-self.velocities[-1])/self.dt
        self.tracking_errors.extend(np.linalg.norm(acc-a_safe,axis=1).tolist())
        self.positions.append(p);self.velocities.append(v)
        shape_dist=clearance(p,self.shapes);pair=np.linalg.norm(p[:,None]-p[None,:],axis=-1);pair[np.eye(5,dtype=bool)]=np.inf
        boundary=(np.abs(p[:,0])>4)|(p[:,1]<-4)|(p[:,1]>5)|(p[:,2]>-.15)|(p[:,2]<-3.5)
        self.collision=bool(np.any(shape_dist<=self.body_radius) or np.min(pair)<=2*self.body_radius or boundary.any())
        self.collision_reason='workspace_boundary' if boundary.any() else 'shape' if np.any(shape_dist<=self.body_radius) else 'swarm' if np.min(pair)<=2*self.body_radius else None
        batch=self.solver.barriers(self.states,self.obstacles,self.semantic.delta);self.h_min=min(self.h_min,float(batch.h.min()))
        self.success=bool(not self.collision and not self.shield_failure and np.all(np.linalg.norm(self.goals-p,axis=1)<=.35) and np.all(np.linalg.norm(v,axis=1)<=.25))
        self.behavior.append([float(np.linalg.norm(v,axis=1).mean()),float(-p[:,2].mean()/3.),float(np.maximum(shape_dist,0).mean()/5),float(np.linalg.norm(acc-self.last_acc,axis=1).mean()/self.dt/10)])
        agent_jerk=np.linalg.norm(acc-self.last_acc,axis=1)/self.dt
        instant_jerk=float(agent_jerk.mean())
        self.last_acc=acc
        # Training-encoder-only task shaping from actual motion/clearance. RoBERTa,
        # W_eval, test outcomes, and recorded AAS NEVER enter the reward.
        w=self.reward_weights
        distance=np.linalg.norm(self.goals-p,axis=1)
        progress=old_dist-distance
        arrived=(distance<=.35)&(np.linalg.norm(v,axis=1)<=.25)
        arrival=arrived&~self.arrival_paid;self.arrival_paid|=arrival
        # NED altitude is -z. Style rewards require actual forward progress.
        height=-p[:,2]
        new_progress=np.maximum(self.best_distance-distance,0.);self.best_distance=np.minimum(self.best_distance,distance)
        semantic=progress_style_reward(new_progress,self.dt,height,shape_dist,agent_jerk,w,self.semantic_weight,distance,speed=np.linalg.norm(v,axis=1))
        altitude_cost=-2.*self.dt*np.maximum(1.2-height,0.)**2
        # Dense near-goal braking cost supplies stopping credit before first arrival.
        braking_cost=-2.*self.dt*np.exp(-(distance/.8)**2)*np.sum(v*v,axis=1)
        # Dense capture credit remains active at rest: a zero command outside the
        # radius is no longer an unpenalized equilibrium. This is reward only.
        capture_cost=-2.*self.dt*np.maximum(np.maximum(progress/self.dt,0.),.2)*distance/(1.+distance)
        terminal_bonus=20.*float(self.success)
        self.agent_rewards=30*progress+10*arrival-.02*self.dt+semantic+altitude_cost+braking_cost+capture_cost+terminal_bonus-20*float(self.collision)
        parts={'goal_progress':float(30*progress.mean()),'arrival':float(10*arrival.mean()),
               'collision':-20*float(self.collision),'capture_cost':float(capture_cost.mean()),'terminal_bonus':terminal_bonus,'semantic_cost':float(semantic.mean()),
               'altitude_cost':float(altitude_cost.mean()),'braking_cost':float(braking_cost.mean()),'time_cost':-.02*self.dt}
        reward=float(self.agent_rewards.mean());self.reward_components.append(parts)
        self.rewards.append(reward);terminated=self.collision or self.success or self.shield_failure;truncated=self.tick>=self.max_steps and not terminated
        self.finished=bool(terminated or truncated);self.step_times.append((perf_counter()-start)*1000)
        info={'collision':self.collision,'success':self.success,'shield_failure':self.shield_failure,'h_min':self.h_min,'delta':self.semantic.delta,'agent_rewards':self.agent_rewards.copy(),
              'agent_navigation_rewards':(self.agent_rewards-semantic).copy(),'agent_style_rewards':semantic.copy()}
        if self.finished:info['episode']=self.episode_metrics()
        return (self._observe() if observe or self.finished or self.sensor_lag>0 else None),reward,bool(terminated),bool(truncated),info

    def episode_metrics(self):
        positions=np.array(self.positions);jerk=float(np.mean([normalized_jerk(positions[:,i],self.dt,10.) for i in range(self.n)])) if len(positions)>=4 else None
        humans=np.array([s.center for s in self.shapes if s.human]);scs=None
        if jerk is not None:
            # Explicit empty-human convention: intrusion=0; smoothness retained.
            if len(humans):
                traj=positions[1:];dist=np.linalg.norm(traj[:,:,None,:]-humans[None,None,:,:],axis=-1);closest=humans[dist.argmin(-1)]
                scs=social_comfort_score(traj,closest,np.diag([1.,.5,.4])**2,jerk)
            else:scs=.4*(1-jerk)+.6
        aas=None
        if self.evaluation_map is not None and len(self.behavior):
            aas=cosine_aas(np.array(self.behavior),self.evaluation_map,self.cache.data['eval_text'][self.prompt_id],zero_norm='zero')
        return {'SR':success_rate(np.array([self.success],bool)),'CR':collision_rate(np.array([self.collision],bool)),
            'a_tracking_mean':float(np.mean(self.tracking_errors)) if self.tracking_errors else None,
            'a_tracking_p95':float(np.percentile(self.tracking_errors,95)) if self.tracking_errors else None,'a_tracking_max':max(self.tracking_errors) if self.tracking_errors else None,
            'a_track_margin':self.a_track_margin,'tracking_bound_violations':sum(x>self.a_track_margin for x in self.tracking_errors),'shield_space':self.shield_space,
            'mean_speed':float(np.linalg.norm(np.array(self.velocities[1:]),axis=-1).mean()) if self.tick else None,
            'vertical_clearance':float(-positions[1:,:,2].mean()) if self.tick else None,'semantic_weights':self.semantic_weights.tolist(),'a_slew_max':self.a_slew_max,
            'normalized_jerk':jerk,'SCS':scs,'AAS':aas,'shield_failure':self.shield_failure,'steps':self.tick,'return':float(sum(self.rewards)),
            'step_latency_ms':float(np.mean(self.step_times)) if self.step_times else None,'qp_latency_ms':float(np.mean(self.qp_times)) if self.qp_times else None,
            'failure_reason':getattr(self,'failure_reason',None),'collision_reason':self.collision_reason,'goal_distance_mean':float(np.linalg.norm(self.goals-self._positions(),axis=1).mean()),
            'per_agent_arrival_rate':float(self.arrival_paid.mean()),'max_agent_dist':float(np.linalg.norm(self.goals-self._positions(),axis=1).max()),'h_min':None if not np.isfinite(self.h_min) else self.h_min,'scene_id':self.scene_id,'prompt_id':self.prompt_id}

if __name__=='__main__':
    print(json.dumps({'manifest_episodes':len(write_eval_manifest()['episodes'])}))
