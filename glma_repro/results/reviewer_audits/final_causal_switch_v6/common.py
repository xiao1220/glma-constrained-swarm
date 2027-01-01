"""Shared strict I/O for V6; no original experiment or manuscript writes."""
import os
for key in ('HF_HUB_OFFLINE','TRANSFORMERS_OFFLINE','OPENBLAS_NUM_THREADS',
            'OMP_NUM_THREADS','MKL_NUM_THREADS','VECLIB_MAXIMUM_THREADS','PYTHONDONTWRITEBYTECODE'):
    os.environ[key]='1'
import sys,json,hashlib,csv
from pathlib import Path
import numpy as np
O=Path(__file__).resolve().parent
G=O.parents[2]
R=G.parent
sys.path.insert(0,str(G))
from bench.run_m13_early_switch import threads,evaluate50,load_policy,CALIBRATION
def read(p):return json.loads(Path(p).read_text())
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def write(p,d):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
    with p.open('x') as f:json.dump(d,f,indent=2,sort_keys=True,allow_nan=False);f.write('\n')
def stats(x):
    a=np.asarray(x,float);assert len(a) and np.isfinite(a).all()
    return {'mean':float(a.mean()),'SD':float(a.std(ddof=1)) if len(a)>1 else 0.,'n':len(a)}
def csv_write(p,rows):
    with Path(p).open('x',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def old_results():
    return {str(p.relative_to(G)):[p.stat().st_size,p.stat().st_mtime_ns]
            for p in (G/'results').rglob('*') if p.is_file() and O not in p.parents}
