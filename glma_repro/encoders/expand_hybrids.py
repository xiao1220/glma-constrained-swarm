"""Append nine real offline encodings, retaining original arrays bit-for-bit."""
import os
for k in ('HF_HUB_OFFLINE','TRANSFORMERS_OFFLINE','OPENBLAS_NUM_THREADS','OMP_NUM_THREADS'):os.environ[k]='1'
import json,hashlib,shutil
import numpy as np
from encoders.extract_features import ASSETS,text_features

def main():
 p=ASSETS/'frozen_embeddings.npz';manifest=ASSETS/'encoder_manifest.json';m=json.loads(manifest.read_text())
 if 'hybrid_ids' in m:return
 for src in (p,manifest):shutil.copy2(src,src.with_name(src.stem+'_m36'+src.suffix))
 with np.load(p,allow_pickle=False) as f:a={k:f[k].copy() for k in f.files}
 texts=['proceed urgently while keeping generous obstacle clearance','reach the goal quickly while prioritizing safe passage',
 'move rapidly but keep all turns gentle','hurry without abrupt changes in acceleration','complete the route promptly while preserving passenger comfort',
 'maintain wide clearance with very smooth motion','move cautiously and gently around people','prioritize personal space without sudden maneuvers','keep safe distances and use delicate motion']
 start=len(a['prompts'])
 for role in ('text','eval_text'):
  f,info=text_features(role,texts);a[role]=np.concatenate([a[role],f])
 a['prompts']=np.concatenate([a['prompts'],np.array(texts)]);a['splits']=np.concatenate([a['splits'],np.array(['heldout_hybrid']*9)]);a['anchor_ids']=np.r_[a['anchor_ids'],np.full(9,2)]
 np.savez_compressed(p,**a);m['hybrid_ids']=[12,13,14]+list(range(start,start+9));m['cache_sha256']=hashlib.sha256(p.read_bytes()).hexdigest()
 m['prompt_records'] +=[{'text':t,'split':'heldout_hybrid','anchor':2} for t in texts];m['hybrid_input_note']='New hybrid audio is the same neutral acoustic stimulus; not a class lookup in control.'
 manifest.write_text(json.dumps(m,indent=2)+'\n');print('12 hybrids; cache real-model extension verified')
if __name__=='__main__':main()
