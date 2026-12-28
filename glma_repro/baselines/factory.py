"""Common method adapter. The env owns the SAME HOCBFQP for every method."""
import torch
from baselines.reactive import Reactive
from baselines.semantic import SemanticWaypoint
from baselines.learned import BaselinePolicy
from models.glma_policy import GLMAPolicy
METHODS=('SFM','ORCA','APF','MAPPO','PPO+CBF','VLM-Social-Nav','HEIGHT','GLMA-Full')
LEARNED=('MAPPO','PPO+CBF','HEIGHT','GLMA-Full')

def build_policy(cache,method='GLMA-Full',latent_dim=32,encoder_type='attention'):
    if method=='GLMA-Full':return GLMAPolicy(cache.input_dim,latent_dim,encoder_type)
    if method in LEARNED:return BaselinePolicy(cache.input_dim,method,latent_dim)
    raise ValueError(method)

def planner(cache,method):
    if method in ('SFM','ORCA','APF'):return Reactive(method)
    if method=='VLM-Social-Nav':return SemanticWaypoint(cache)
    return None

def choose_action(method,controller,policy,obs,env,deterministic=True):
    if controller is not None:return controller.act(obs,env)
    tensors={k:torch.as_tensor(v,dtype=torch.float32) for k,v in obs.items()}
    with torch.no_grad():return policy.act(tensors,deterministic=deterministic)[0].numpy()
