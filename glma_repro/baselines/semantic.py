"""VLM-Social-Nav-family candidate-waypoint scoring using genuine CLIP outputs.
Explicit local adaptation, not an official VLM-Social-Nav checkpoint or code.
"""
import os
for k in ('HF_HUB_OFFLINE','TRANSFORMERS_OFFLINE','OPENBLAS_NUM_THREADS','OMP_NUM_THREADS'):os.environ[k]='1'
import json,itertools,hashlib
from pathlib import Path
import numpy as np
import torch
from baselines.reactive import acceleration_action,normalized
ROOT=Path(__file__).resolve().parents[1]

def prepare_clip_candidates(cache):
    path=ROOT/'assets'/'clip_direction_features.npz';meta=path.with_suffix('.json')
    if path.exists() and meta.exists():
        m=json.loads(meta.read_text())
        if hashlib.sha256(path.read_bytes()).hexdigest()!=m['sha256']:raise ValueError('CLIP direction cache checksum failed')
        return path
    from transformers import CLIPModel,AutoTokenizer
    local=ROOT/'assets'/'pretrained'/'visual';model=CLIPModel.from_pretrained(local,local_files_only=True).eval().requires_grad_(False)
    tok=AutoTokenizer.from_pretrained(local,local_files_only=True);directions=np.array([d for d in itertools.product((-1,0,1),repeat=3) if any(d)],float);directions=normalized(directions)
    def caption(d):
        return 'An aerial robot moving '+', '.join(label for value,label in zip(d,('right' if d[0]>0 else 'left','forward' if d[1]>0 else 'backward','down' if d[2]>0 else 'up')) if value!=0)+' through a three-dimensional scene.'
    captions=[caption(d) for d in directions]
    with torch.inference_mode():f=model.get_text_features(**tok(captions,padding=True,return_tensors='pt'));f=torch.nn.functional.normalize(f,dim=-1).numpy()
    np.savez_compressed(path,directions=directions,embeddings=f,captions=np.array(captions));meta.write_text(json.dumps({'model_id':'openai/clip-vit-base-patch16','local_path':str(local),'local_files_only':True,'frozen':True,'executed':True,'sha256':hashlib.sha256(path.read_bytes()).hexdigest()},indent=2)+'\n');return path

class SemanticWaypoint:
    def __init__(self,cache):
        self.cache=cache
        with np.load(prepare_clip_candidates(cache),allow_pickle=False) as f:self.dirs=f['directions'];self.clip_text=f['embeddings']
    def act(self,observation,env):
        image=self.cache.data['visual'][self.cache.scene_ids.index(env.scene_id)]
        text=self.cache.data['text'][env.prompt_id];weights=np.exp(5*(self.cache.data['text'][:3]@text));weights/=weights.sum()
        nearest=(self.dirs@observation['rays'][0,:,:3].T).argmax(1)
        ranges=observation['rays'][:,nearest,3]*10
        goal_delta=observation['proprio'][:,18:21]
        goal=normalized(goal_delta);vision=self.clip_text@image
        score=2*goal@self.dirs.T+.15*vision[None,:]+(.3+.7*weights[1])*np.minimum(ranges,3)/3
        score-=np.maximum(1-ranges,0)*4
        command=self.dirs[score.argmax(1)]*(.7+.5*weights[0])
        speed=np.minimum(np.linalg.norm(goal_delta,axis=1),1.)
        command*=speed[:,None]
        return acceleration_action(env,1.5*(command-observation['proprio'][:,3:6]))
