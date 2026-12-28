"""Verified cache access. No fallback embeddings or downloads."""
import hashlib,json
from pathlib import Path
import numpy as np
import torch
ROOT=Path(__file__).resolve().parents[1]
class FrozenCache:
    def __init__(self,assets=None):
        self.assets=Path(assets) if assets else ROOT/'assets';self.manifest=json.loads((self.assets/'encoder_manifest.json').read_text());p=self.assets/'frozen_embeddings.npz'
        if self.manifest.get('status')!='ok' or hashlib.sha256(p.read_bytes()).hexdigest()!=self.manifest['cache_sha256']:raise ValueError('Unverified frozen cache')
        with np.load(p,allow_pickle=False) as f:self.data={key:f[key].copy() for key in f.files}
        self.input_dim=sum(self.data[k].shape[1] for k in ('text','acoustic','visual'));self.train_ids=np.flatnonzero(self.data['splits']=='train');self.eval_ids=np.flatnonzero(self.data['splits']=='heldout');self.scene_ids=list(self.data['scene_ids']);self.acoustic_override=None
    def context(self,prompt_id,scene_id,modality='full',no_llm=False):
        i=int(prompt_id);anchor=int(self.data['anchor_ids'][i]);scene=self.scene_ids.index(scene_id)
        parts=[self.data['text'][i].copy(),(self.acoustic_override if self.acoustic_override is not None else self.data['acoustic'])[anchor].copy(),self.data['visual'][scene].copy()]
        if no_llm:parts[0].fill(0)
        if modality not in ('text_acoustic','full'):parts[1].fill(0)
        if modality not in ('text_visual','full'):parts[2].fill(0)
        if modality not in ('text','text_visual','text_acoustic','full'):raise ValueError(modality)
        return torch.from_numpy(np.concatenate(parts)*self.manifest['context_scale']).float()
    def topology_batch(self,scene_id,modality='full',no_llm=False,data_fraction=1.):
        if not 0<data_fraction<=1:raise ValueError('data_fraction must be in (0,1]')
        count=max(3,int(np.ceil(len(self.train_ids)*data_fraction)));ids=self.train_ids[:count]
        return torch.stack([self.context(i,scene_id,modality,no_llm) for i in ids]),torch.from_numpy(self.data['text'][ids]).float()
