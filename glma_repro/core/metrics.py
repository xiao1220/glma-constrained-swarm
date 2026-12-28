"""Direct, outcome-unbiased metrics. Calibration and normalization are explicit.
No offsets, mode-specific bonuses, synthetic noise, or inferred collision rates.
"""
import numpy as np


def _flags(values):
    a=np.asarray(values)
    if a.size==0 or a.dtype!=np.bool_:raise ValueError('Nonempty observed boolean flags required')
    return a


def success_rate(success_flags):return float(_flags(success_flags).mean())


def collision_rate(collision_flags):return float(_flags(collision_flags).mean())


def normalized_jerk(positions,dt,reference_scale):
    """RMS Euclidean third finite difference / explicit positive reference scale.
    No clipping: a normalized value above one is retained, not cosmetically hidden.
    """
    p=np.asarray(positions,float)
    if p.ndim!=2 or p.shape[1]!=3 or len(p)<4 or not np.isfinite(p).all() or not np.isfinite(dt) or not np.isfinite(reference_scale) or dt<=0 or reference_scale<=0:raise ValueError('Need >=4 3D samples and explicit positive scales')
    jerk=np.diff(p,n=3,axis=0)/dt**3
    return float(np.sqrt(np.mean(np.sum(jerk**2,axis=1)))/reference_scale)


def social_comfort_score(positions,human_positions,Sigma,jerk_norm,omega1=.4,omega2=.6):
    p=np.asarray(positions,float);ph=np.asarray(human_positions,float);sigma=np.asarray(Sigma,float)
    if sigma.shape!=(3,3) or not np.allclose(sigma,sigma.T) or np.linalg.eigvalsh(sigma).min()<=0:raise ValueError('Sigma must be SPD 3x3')
    if p.shape[-1]!=3 or ph.shape[-1]!=3 or omega1<0 or omega2<0:raise ValueError('Invalid SCS inputs')
    if not np.isfinite(p).all() or not np.isfinite(ph).all() or not np.isfinite(jerk_norm).all() or np.any(np.asarray(jerk_norm)<0):raise ValueError('Finite positions and nonnegative normalized jerk required')
    diff=p-ph;mahal=np.einsum('...i,ij,...j->...',diff,np.linalg.inv(sigma),diff)
    score=omega1*(1-np.asarray(jerk_norm))+omega2*(-np.expm1(-.5*mahal))
    return float(np.mean(score))


def cosine_aas(behavior_features,W_eval,reference,zero_norm='raise'):
    """Episode cosine for episode-calibrated maps; legacy raw matrices retain step cosines."""
    b=np.asarray(behavior_features,float);ref=np.asarray(reference,float)
    if isinstance(W_eval,AASCalibration):
        # The fitted samples are episode means: aggregate BEFORE the nonlinear cosine.
        b=b.mean(axis=0,keepdims=True)
        b=(b-W_eval.behavior_mean)/W_eval.behavior_scale;ref=ref-W_eval.reference_mean
        w=W_eval.weights
    else:w=np.asarray(W_eval,float)
    if b.ndim!=2 or w.ndim!=2 or b.shape[1]!=w.shape[1] or ref.shape!=(w.shape[0],):raise ValueError('AAS dimension mismatch')
    if not all(np.isfinite(x).all() for x in (b,w,ref)):raise ValueError('Finite AAS inputs required')
    x=b@w.T;norm=np.linalg.norm(x,axis=1)*np.linalg.norm(ref)
    zeros=norm==0
    if np.any(zeros) and zero_norm=='raise':raise ValueError('Undefined cosine; specify zero-vector convention explicitly')
    if zero_norm not in ('raise','zero'):raise ValueError('Unknown zero-vector convention')
    score=np.divide(x@ref,norm,out=np.zeros(len(b)),where=norm>0)
    return float(np.mean(score))


class AASCalibration:
    """Training-statistics-only affine preprocessing, followed by cosine."""
    def __init__(self,weights,behavior_mean,behavior_scale,reference_mean):
        self.weights=np.asarray(weights);self.behavior_mean=np.asarray(behavior_mean)
        self.behavior_scale=np.asarray(behavior_scale);self.reference_mean=np.asarray(reference_mean)
    @property
    def shape(self):return self.weights.shape


def load_aas(path):
    with np.load(path,allow_pickle=False) as f:
        if 'behavior_mean' in f:return AASCalibration(f['W_eval'],f['behavior_mean'],f['behavior_scale'],f['reference_mean'])
        return f['W_eval'].copy()


def aas_projection_ceiling(reference,anchor_references):
    """Rank<=2 theoretical anchor-span ceiling in centered evaluation space.
    Does not replace raw AAS; normalization is reported as a separate metric.
    """
    anchors=np.asarray(anchor_references,np.float64);ref=np.asarray(reference,np.float64)
    center=anchors.mean(0);x=anchors-center;r=ref-center
    _,sing,vh=np.linalg.svd(x,full_matrices=False)
    rank=min(2,int(np.sum(sing>max(sing[0]*1e-10,1e-14))))
    projection=vh[:rank].T@(vh[:rank]@r);norm=np.linalg.norm(r)
    return float(np.linalg.norm(projection)/norm) if norm>1e-14 else 0.
