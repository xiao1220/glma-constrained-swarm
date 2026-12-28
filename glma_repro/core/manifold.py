"""Assumption 1 / Eq. 1, with conservative certified spectral-norm upper caps.
No pretrained encoders are replaced by synthetic features in experimental use.
Random tensors in tests are mathematical fixtures only.
"""
import math
import numpy as np
import torch
from torch import nn


def outward_norm_bound(weight):
    """||W||2 <= sqrt(||W||1 ||W||inf), with outward scalar rounding.
    Unlike power iteration, this is an analytical upper bound, not an underestimate.
    A dtype/dimension guard additionally covers floating multiplication rounding.
    """
    a=weight.detach().to(device='cpu',dtype=torch.float64).numpy()
    if not np.isfinite(a).all():raise ValueError('Nonfinite weights')
    rows=[math.nextafter(math.fsum(abs(float(v)) for v in row),math.inf) for row in a]
    cols=[math.nextafter(math.fsum(abs(float(v)) for v in col),math.inf) for col in a.T]
    product=math.nextafter(max(rows)*max(cols),math.inf)
    return math.nextafter(math.sqrt(product),math.inf)


class SpectralCapLinear(nn.Module):
    def __init__(self,input_dim,output_dim,cap):
        super().__init__()
        if not 0<cap<1:raise ValueError('Each spectral cap must be strictly between 0 and 1')
        self.cap=float(cap)
        self.weight=nn.Parameter(torch.empty(output_dim,input_dim))
        self.bias=nn.Parameter(torch.zeros(output_dim))
        nn.init.xavier_uniform_(self.weight)

    def effective_weight(self):
        guard=1+32*max(self.weight.shape)*torch.finfo(self.weight.dtype).eps
        # Exact outward certificate is unchanged until this parameter changes.
        # Keep the differentiable estimate below live on every forward/backward.
        key=(id(self.weight),self.weight._version,self.weight.dtype,self.weight.device)
        if getattr(self,'_bound_key',None)!=key:
            self._bound_value=max(outward_norm_bound(self.weight),torch.finfo(self.weight.dtype).eps)
            self._bound_key=key
        bound=self._bound_value
        # Forward uses the outward certificate; gradients follow the analytical
        # induced-norm upper bound, rather than ignoring normalization entirely.
        estimate=(self.weight.abs().sum(0).max()*self.weight.abs().sum(1).max()).clamp_min(torch.finfo(self.weight.dtype).eps**2).sqrt()
        certified=self.weight.new_tensor(bound)+(estimate-estimate.detach())
        return self.weight*(self.cap/(certified*guard))

    def forward(self,x):return torch.nn.functional.linear(x,self.effective_weight(),self.bias)

    def certificate(self):
        bound=outward_norm_bound(self.effective_weight())
        if bound>self.cap:raise ArithmeticError('Floating spectral cap certificate failed')
        return {'cap':self.cap,'certified_norm_upper':bound}


class CertifiedAdapter(nn.Module):
    def __init__(self,input_dim,latent_dim,hidden_dims=(32,),caps=None):
        super().__init__()
        if input_dim<=0 or latent_dim<=0:raise ValueError('Positive dimensions required')
        dims=[int(input_dim),*[int(h) for h in hidden_dims],int(latent_dim)]
        caps=tuple(caps) if caps is not None else (.9,)*(len(dims)-1)
        if len(caps)!=len(dims)-1:raise ValueError('One cap per affine layer required')
        self.layers=nn.ModuleList([SpectralCapLinear(a,b,c) for a,b,c in zip(dims[:-1],dims[1:],caps)])
        self.latent_dim=int(latent_dim);self.L_F=math.prod(caps)
        if not 0<self.L_F<1:raise ValueError('Product bound must be <1')

    def forward(self,x):
        for i,layer in enumerate(self.layers):
            x=layer(x)
            if i+1<len(self.layers):x=torch.tanh(x)
        return x

    def certificate(self):
        return {'L_F':self.L_F,'layers':[l.certificate() for l in self.layers]}


def paired_topology_loss(z_a,z_b,e_a,e_b,beta=1.):
    """Exact paired expectation in Eq. 1; beta scales distance, not loss weight."""
    if beta<0:raise ValueError('beta must be nonnegative')
    if z_a.shape!=z_b.shape or e_a.shape!=e_b.shape:raise ValueError('Mismatched pair shapes')
    if torch.any(torch.linalg.vector_norm(e_a,dim=-1)==0) or torch.any(torch.linalg.vector_norm(e_b,dim=-1)==0):
        raise ValueError('Cosine reference requires nonzero embeddings')
    distance=torch.linalg.vector_norm(z_a-z_b,dim=-1)
    dissimilarity=1-torch.nn.functional.cosine_similarity(e_a,e_b,dim=-1,eps=torch.finfo(e_a.dtype).tiny)
    return torch.mean((distance-beta*dissimilarity)**2)


def topology_loss(z,reference,beta=1.):
    """Uniform all-ordered-pairs version, including the zero diagonal."""
    b=z.shape[0]
    return paired_topology_loss(z[:,None,:].expand(b,b,-1),z[None,:,:].expand(b,b,-1),
                               reference[:,None,:].expand(b,b,-1),reference[None,:,:].expand(b,b,-1),beta)


class LipschitzMargin(nn.Module):
    def __init__(self,latent_dim,delta_max,L_delta):
        super().__init__()
        if latent_dim<=0 or delta_max<=0 or L_delta<0:raise ValueError('Invalid margin limits')
        self.delta_max=float(delta_max);self.L_delta=float(L_delta)
        self.weight=nn.Parameter(torch.ones(1,latent_dim));self.bias=nn.Parameter(torch.zeros(1))

    def forward(self,z):
        # Treat a row vector as a matrix; its certified norm upper also bounds l2.
        upper=max(outward_norm_bound(self.weight),torch.finfo(self.weight.dtype).eps)
        guard=1+32*self.weight.numel()*torch.finfo(self.weight.dtype).eps
        estimate=(self.weight.abs().sum(0).max()*self.weight.abs().sum(1).max()).clamp_min(torch.finfo(self.weight.dtype).eps**2).sqrt()
        certified=self.weight.new_tensor(upper)+(estimate-estimate.detach())
        weight=self.weight*((4*self.L_delta/self.delta_max)/(certified*guard))
        return self.delta_max*torch.sigmoid(torch.nn.functional.linear(z,weight,self.bias)).squeeze(-1)


class LatentActuatorMap(nn.Module):
    """Full G(z,u_raw), with omega(z)=sigmoid(W_aff z+b_aff)."""
    def __init__(self,latent_dim,u_min=0.,u_max=1.):
        super().__init__()
        if not u_min<u_max:raise ValueError('Invalid motor envelope')
        self.weight_head=nn.Linear(latent_dim,4)
        self.u_min=float(u_min);self.u_max=float(u_max)

    def forward(self,z,u_raw):
        if not torch.isfinite(z).all() or not torch.isfinite(u_raw).all():raise ValueError('Finite inputs required')
        omega=torch.sigmoid(self.weight_head(z))
        a=(self.u_max-self.u_min)/2;mid=(self.u_max+self.u_min)/2
        return mid+a*omega*torch.tanh(u_raw/a)
