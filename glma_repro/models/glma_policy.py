import math
import torch
from torch import nn
from torch.distributions import Normal
from core.manifold import CertifiedAdapter,LipschitzMargin,LatentActuatorMap
from models.swarm_attention import SwarmAttention,VolumetricMLP

class GLMAPolicy(nn.Module):
    NAVIGATION_GAIN=5.
    def __init__(self,input_dim,latent_dim=32,encoder_type='attention'):
        super().__init__();self.adapter=CertifiedAdapter(input_dim,latent_dim,hidden_dims=(32,),caps=(.9,.9))
        self.margin=LipschitzMargin(latent_dim,delta_max=.25,L_delta=.3)
        self.actuator=LatentActuatorMap(latent_dim)
        nn.init.normal_(self.actuator.weight_head.weight,std=.01);nn.init.constant_(self.actuator.weight_head.bias,2.2)
        # Margin and motor-envelope heads are fixed control design in this milestone;
        # policy gradient trains actor/critic, volumetric encoder and adapter.
        self.margin.requires_grad_(False);self.actuator.requires_grad_(False)
        if encoder_type not in ('attention','mlp'):raise ValueError(encoder_type)
        self.encoder_type=encoder_type;self.voxel=SwarmAttention() if encoder_type=='attention' else VolumetricMLP()
        self.proprio=nn.Sequential(nn.LayerNorm(24),nn.Linear(24,32),nn.Tanh())
        self.fusion=nn.Sequential(nn.Linear(32+64+latent_dim,64),nn.Tanh())
        self.actor=nn.Linear(64,3);nn.init.orthogonal_(self.actor.weight,gain=.1);nn.init.zeros_(self.actor.bias)
        self.semantic_head=nn.Linear(latent_dim,3);nn.init.zeros_(self.semantic_head.weight);nn.init.zeros_(self.semantic_head.bias)
        # Independent LEARNED signed-goal branch; zero init is not a controller.
        self.goal_actor=nn.Linear(6,3,bias=False);nn.init.zeros_(self.goal_actor.weight)
        self.register_buffer('exploration_scale',torch.tensor(1.))
        self.critic=nn.Sequential(nn.Linear(64+latent_dim,64),nn.Tanh(),nn.Linear(64,1));self.z_condition=nn.LayerNorm(latent_dim)
        self.episode_critic=nn.Sequential(nn.Linear(latent_dim,32),nn.Tanh(),nn.Linear(32,1))
        self._episode_logits=None;self._detach_episode=False
        self.log_std=nn.Parameter(torch.full((3,),-.35))
        nn.init.constant_(self.semantic_head.bias,-1.0)
        self.register_buffer('training_anchor_contexts',torch.empty(0,input_dim))
        # Only frozen TRAINING anchors in a declared training scene, never inputs
        # collected from the current dev/test batch. Re-evaluate with current F.
        if input_dim==1664:
            from encoders.cache import FrozenCache
            cache=FrozenCache()
            assert all(cache.data['splits'][i]=='train' for i in range(3))
            self.training_anchor_contexts=torch.stack([cache.context(i,'hospital_wards_0') for i in range(3)])

    def condition_latent(self,z):
        if not len(self.training_anchor_contexts):return self.z_condition(z)
        anchors=self.adapter(self.training_anchor_contexts);mean=anchors.mean(0)
        # Per-anchor LN rescales unequal residuals and affine beta adds a mean.
        # Center again AFTER LN with the SAME current training anchors/weights.
        normalized_anchors=self.z_condition(anchors-mean)
        return self.z_condition(z-mean)-normalized_anchors.mean(0)

    @staticmethod
    def bounded_velocity(x,limit):
        # Smooth radial map, norm strictly below limit; no finite-input flat region.
        return x*(1+(x.square().sum(-1,keepdim=True)/limit**2)**4).pow(-.125)

    def semantic_logits(self,z):return self.semantic_head(z)

    def episode_distribution(self,context,sigma):
        z=self.condition_latent(self.adapter(context))
        return Normal(self.semantic_head(z),torch.ones_like(self.semantic_head(z))*sigma),30.*self.episode_critic(z).squeeze(-1)

    def begin_semantic_episode(self,context,sigma,epsilon=None):
        with torch.no_grad():
            d,v=self.episode_distribution(context,sigma)
            sample=d.sample() if epsilon is None else d.mean+d.scale*torch.as_tensor(epsilon,dtype=d.mean.dtype,device=d.mean.device)
        self._episode_logits=sample.detach();self._detach_episode=True
        return sample.detach(),d.log_prob(sample).sum(-1).detach(),v.detach()

    def end_semantic_episode(self):
        self._episode_logits=None;self._detach_episode=False

    @staticmethod
    def episode_surrogate(new_logp,old_logp,advantage):
        ratio=(new_logp-old_logp).exp()
        return -torch.minimum(ratio*advantage,ratio.clamp(.8,1.2)*advantage).mean()

    def held_logits(self,z,use_episode=True):
        if use_episode and self._episode_logits is not None:return self._episode_logits.expand(*z.shape[:-1],3)
        return self.semantic_logits(z)

    def modulation(self,z):return torch.sigmoid(self.semantic_logits(self.condition_latent(z)))

    def distribution_value(self,observation,per_agent=False,use_episode=True):
        single=observation['proprio'].ndim==2
        obs={k:v.unsqueeze(0) if single else v for k,v in observation.items()}
        z=self.condition_latent(self.adapter(obs['context']))
        raw=obs['proprio'];goal=raw[...,18:21];distance=torch.linalg.vector_norm(goal,dim=-1,keepdim=True)
        scaled=torch.cat([goal/(distance+.1),raw[...,3:6]/1.1,raw[...,6:15],raw[...,15:18]/5.,torch.log1p(distance)/3.,-raw[...,2:3]/3.,goal[...,2:3]/5.,torch.tanh(goal)],-1)
        phys=self.proprio(scaled);vox=self.voxel(obs['rays'],obs['neighbors'])
        fused=self.fusion(torch.cat([phys,vox,z[:,None,:].expand(-1,phys.shape[1],-1)],-1))
        style=self.held_logits(z,use_episode)[:,None,:].expand(-1,phys.shape[1],-1)
        omega=torch.sigmoid(style)
        if self._detach_episode and use_episode:omega=omega.detach()
        # Bound the context-only branch so a constant semantic embedding cannot
        # swamp signed goal feedback. Both branches are learned from PPO.
        local=self.goal_actor(torch.cat([torch.tanh(goal),raw[...,3:6]/1.1],-1))
        logits=local+.25*torch.tanh(self.actor(fused))*torch.tanh(goal)
        mu=self.modulate_navigation(logits,omega,raw,goal)
        # Speed-only capture governor: no goal-directed vector or autopilot.
        t=((distance-.2)/1.).clamp(0,1);limit=.12+.93*t*t*(3-2*t)
        # Sharper smooth capture bound avoids repeated far-field attenuation while
        # retaining the same strict 1.05 m/s envelope and near-goal speed limit.
        mu=mu*(1+(mu.square().sum(-1,keepdim=True)/limit.square()).pow(16)).pow(-1/32)
        near_scale=.35+.65*torch.tanh(distance)
        std=self.log_std.clamp(-1.8,.2).exp().expand_as(mu)*self.exploration_scale*near_scale
        critic_input=torch.cat([fused,z[:,None,:].expand(-1,fused.shape[1],-1)],-1)
        value=self.critic(critic_input).squeeze(-1) if per_agent else self.critic(critic_input.mean(1)).squeeze(-1)
        if single:return Normal(mu[0],std[0]),value[0]
        return Normal(mu,std),value

    @staticmethod
    def modulation_parameters(omega,raw,goal):
        distance=goal.norm(dim=-1,keepdim=True)
        t=((distance-.35)/.85).clamp(0,1);taper=t*t*(3-2*t)
        cruise=1.42+.36*omega[...,1:2]
        goal_height=-(raw[...,2:3]+goal[...,2:3])
        target_height=goal_height+(cruise-goal_height)*taper
        # Offset fades near 3-D capture; height regulation itself never fades.
        bias=.2*torch.tanh(-2.*(target_height+raw[...,2:3]))
        # Calibrated nominal drive; W1 has no horizontal speed coupling.
        # The final smooth velocity bounds still enforce 1.05 m/s.
        cap=.628+.70*omega[...,0:1]-.155*omega[...,2:3]
        return cap,bias,.25*omega[...,2:3]

    def modulate_navigation(self,logits,omega,raw,goal):
        cap,bias,persistence=self.modulation_parameters(omega,raw,goal)
        mu=cap*torch.tanh(self.NAVIGATION_GAIN*logits)
        mu=(1-persistence)*mu+persistence*raw[...,3:6]
        distance=goal.norm(dim=-1,keepdim=True)
        t=((distance-.35)/.85).clamp(0,1);taper=t*t*(3-2*t)
        # Smooth assistance aligned with regulation; no sign gate or clamp.
        assistance=.25*(1-taper)*torch.sigmoid(10.*mu[...,2:3]*bias)
        vertical=bias*(1+assistance)
        mu=torch.cat([mu[...,:2],vertical],-1)
        return self.bounded_velocity(mu,1.05)

    def act(self,observation,deterministic=False):
        distribution,value=self.distribution_value(observation,use_episode=not deterministic);action=distribution.mean if deterministic else distribution.sample()
        raw_z=self.adapter(observation['context']);style=self.held_logits(self.condition_latent(raw_z),not deterministic)
        style=style[None,:].expand(action.shape[0],-1) if action.ndim==2 else style[:,None,:].expand(-1,action.shape[1],-1)
        return torch.cat([action,style.detach()],-1),distribution.log_prob(action).sum((-1,-2)),value

    def evaluate(self,observation,action):
        distribution,value=self.distribution_value(observation)
        return distribution.log_prob(action[...,:3]).sum((-1,-2)),distribution.entropy().sum((-1,-2)),value

    def act_agents(self,observation,deterministic=False):
        """One independent 3-D likelihood/value per shared actor; no joint ratio."""
        d,v=self.distribution_value(observation,per_agent=True,use_episode=not deterministic)
        a=d.mean if deterministic else d.sample()
        z=self.adapter(observation['context']);style=self.held_logits(self.condition_latent(z),not deterministic)
        style=style[None,:].expand(a.shape[0],-1) if a.ndim==2 else style[:,None,:].expand(-1,a.shape[1],-1)
        return torch.cat([a,style.detach()],-1),d.log_prob(a).sum(-1),v

    def evaluate_agents(self,observation,action):
        # A merged navigation batch may contain BOTH held semantic samples.
        # Condition each row on its recorded high-level action, never prompt IDs.
        previous,detach=self._episode_logits,self._detach_episode
        self._episode_logits=(action[...,0,3:] if action.ndim==3 else action[0,3:]).detach()
        self._detach_episode=True
        try:
            d,v=self.distribution_value(observation,per_agent=True)
            return d.log_prob(action[...,:3]).sum(-1),d.entropy().sum(-1),v
        finally:self._episode_logits,self._detach_episode=previous,detach
