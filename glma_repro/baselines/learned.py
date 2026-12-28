"""Shared decentralized actors, MAPPO centralized critic, IPPO-style PPO+CBF,
and a HEIGHT-family graph-attention interaction actor. Local reimplementations.
No semantic manifold is passed into these actors or critics.
"""
import torch
from torch import nn
from torch.distributions import Normal
from core.manifold import CertifiedAdapter,LipschitzMargin,LatentActuatorMap

class InteractionGraph(nn.Module):
    def __init__(self):
        super().__init__();self.neighbor=nn.Linear(6,32);self.obstacle=nn.Linear(4,32);self.human=nn.Linear(6,32)
        self.query=nn.Linear(21,32);self.attention=nn.MultiheadAttention(32,4,batch_first=True);self.out=nn.Sequential(nn.Linear(64,64),nn.Tanh())
    def forward(self,obs):
        p=obs['proprio'];shape=p.shape[:-1];r=obs['rays'];n=obs['neighbors'];h=obs['humans']
        tokens=torch.cat([self.neighbor(n),self.obstacle(r),self.human(h)],dim=-2).reshape(-1,56,32)
        query=self.query(p).reshape(-1,1,32);a,_=self.attention(query,tokens,tokens,need_weights=False)
        return self.out(torch.cat([query[:,0],a[:,0]],-1)).reshape(*shape,64)

class BaselinePolicy(nn.Module):
    def __init__(self,input_dim,kind='MAPPO',latent_dim=32,encoder_type=None):
        super().__init__();self.kind=kind
        if kind not in ('MAPPO','PPO+CBF','HEIGHT'):raise ValueError(kind)
        # These fixed modules are ONLY the external common motor/shield interface.
        self.adapter=CertifiedAdapter(input_dim,latent_dim);self.margin=LipschitzMargin(latent_dim,.25,.3);self.actuator=LatentActuatorMap(latent_dim)
        self.adapter.requires_grad_(False);self.margin.requires_grad_(False);self.actuator.requires_grad_(False)
        nn.init.normal_(self.actuator.weight_head.weight,std=.01);nn.init.constant_(self.actuator.weight_head.bias,2.2)
        self.local=InteractionGraph() if kind=='HEIGHT' else nn.Sequential(nn.Linear(21+48*4+4*6,64),nn.Tanh(),nn.Linear(64,64),nn.Tanh())
        self.actor=nn.Linear(64,3);nn.init.orthogonal_(self.actor.weight,gain=.01);nn.init.zeros_(self.actor.bias)
        self.central=kind in ('MAPPO','HEIGHT')
        self.critic=nn.Sequential(nn.Linear(5*64 if self.central else 64,128),nn.Tanh(),nn.Linear(128,1))
        self.log_std=nn.Parameter(torch.full((3,),-1.))
    def distribution_value(self,observation):
        single=observation['proprio'].ndim==2;obs={k:v.unsqueeze(0) if single else v for k,v in observation.items()}
        if self.kind=='HEIGHT':local=self.local(obs)
        else:local=self.local(torch.cat([obs['proprio'],obs['rays'].flatten(-2),obs['neighbors'].flatten(-2)],-1))
        mu=self.actor(local);std=self.log_std.exp().expand_as(mu)
        value=self.critic(local.flatten(-2)).squeeze(-1) if self.central else self.critic(local).mean(-2).squeeze(-1)
        if single:return Normal(mu[0],std[0]),value[0]
        return Normal(mu,std),value
    def act(self,observation,deterministic=False):
        d,v=self.distribution_value(observation);a=d.mean if deterministic else d.sample();return a,d.log_prob(a).sum((-1,-2)),v
    def evaluate(self,obs,action):
        d,v=self.distribution_value(obs);return d.log_prob(action).sum((-1,-2)),d.entropy().sum((-1,-2)),v
