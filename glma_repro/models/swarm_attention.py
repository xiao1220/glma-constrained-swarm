import torch
from torch import nn

class SwarmAttention(nn.Module):
    """Multi-head QK^T/sqrt(d) attention on 3D ray and neighbor tokens."""
    def __init__(self,width=32,heads=4,output_dim=64):
        super().__init__();self.ray=nn.Linear(4,width);self.neighbor=nn.Linear(6,width)
        self.token_type=nn.Parameter(torch.zeros(2,width));self.attention=nn.MultiheadAttention(width,heads,batch_first=True,dropout=0.)
        self.norm=nn.LayerNorm(width);self.ff=nn.Sequential(nn.Linear(width,64),nn.GELU(),nn.Linear(64,width));self.norm2=nn.LayerNorm(width)
        self.output=nn.Linear(width,output_dim)
    def forward(self,rays,neighbors):
        shape=rays.shape[:-2];r=rays.reshape(-1,*rays.shape[-2:]);n=neighbors.reshape(-1,*neighbors.shape[-2:])
        tokens=torch.cat([self.ray(r)+self.token_type[0],self.neighbor(n)+self.token_type[1]],dim=1)
        attended,_=self.attention(tokens,tokens,tokens,need_weights=False)
        h=self.norm(tokens+attended);h=self.norm2(h+self.ff(h))
        return self.output(h.mean(1)).reshape(*shape,-1)

class VolumetricMLP(nn.Module):
    def __init__(self,rays=48,neighbors=4,output_dim=64):
        super().__init__();self.net=nn.Sequential(nn.Linear(rays*4+neighbors*6,64),nn.Tanh(),nn.Linear(64,output_dim))
    def forward(self,rays,neighbors):return self.net(torch.cat([rays.flatten(-2),neighbors.flatten(-2)],-1))
