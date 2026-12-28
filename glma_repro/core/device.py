"""Probe device correctness before choosing MPS, CUDA, then CPU."""
import torch


def sync(device):
    if str(device).startswith('mps'):torch.mps.synchronize()
    elif str(device).startswith('cuda'):torch.cuda.synchronize()


def detect_device():
    checks={}
    for name,available in [('mps',torch.backends.mps.is_available()),('cuda',torch.cuda.is_available()),('cpu',True)]:
        if not available:
            checks[name]='not available';continue
        try:
            base=torch.arange(64,dtype=torch.float32).reshape(8,8)/64
            x=base.to(name).requires_grad_();loss=(x@x.T).square().mean();loss.backward();sync(name)
            expected=(base@base.T).square().mean()
            if not torch.allclose(loss.detach().cpu(),expected,rtol=1e-5,atol=1e-6):raise ArithmeticError('device/CPU mismatch')
            if not torch.isfinite(x.grad).all():raise ArithmeticError('nonfinite gradient')
            checks[name]='forward/backward smoke passed'
            return name,checks
        except Exception as exc:checks[name]=type(exc).__name__+': '+str(exc)[:180]
    raise RuntimeError('No usable torch device')
