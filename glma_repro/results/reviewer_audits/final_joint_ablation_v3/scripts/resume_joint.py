"""Resume the saved one-phase experiment without changing its update code.
Restore diagnostic counters obtainable exactly from serialized episode history.
The trainer itself restores policy, Adam, partial pair/batches and RNG states.
"""
import os
for k in ('HF_HUB_OFFLINE','TRANSFORMERS_OFFLINE','OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','PYTHONDONTWRITEBYTECODE'):os.environ[k]='1'
import importlib.util,json,hashlib,sys
from pathlib import Path
import torch
O=Path(__file__).resolve().parents[1];p=O/'scripts/run_joint.py'
spec=importlib.util.spec_from_file_location('saved_joint_v3',p);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
saved=torch.load(m.FOLDER/'last.pt',map_location='cpu',weights_only=False);h=saved['history']
assert saved['next_episode']==len(h) and len(h)>=85 and len(h)<320
m.TRACE['nav_update_pairs']=sum(bool(r['joint_navigation_update']) for r in h)
m.TRACE['projection_calls']=h[-1]['joint_projection_calls']
m.TRACE['semantic_updates']=[{'collection_age':int(r['semantic_age']),'epochs':r['semantic_update_epochs'],'kl':r['semantic_update_kl'],'step_scales':r['semantic_step_scales']} for r in h if r['semantic_update_epochs']>0]
# Per-step rank/maximum-residual diagnostics were not checkpointed before the
# interruption; their later values explicitly cover only the resumed process.
m.TRACE['projection_ranks']=set();m.TRACE['max_postprojection_null_norm']=0.
print(json.dumps({'resuming_from_episode':saved['next_episode'],'pending_pair':saved['pending_pair'] is not None,'pending_navigation':saved['pending_navigation'] is not None,'semantic_records':len(saved['semantic_buffer']),'restored_head_update_diagnostics':len(m.TRACE['semantic_updates'])}),flush=True)
sys.argv=[str(p),'--resume'];m.main()
