"""Single-family CLI; shared paired-seed runner supplies training and shielding."""
import os
for k in ('HF_HUB_OFFLINE','TRANSFORMERS_OFFLINE','OPENBLAS_NUM_THREADS','OMP_NUM_THREADS'):os.environ[k]='1'
import argparse
from baselines.factory import METHODS
from bench.run_m3 import parser,finalize,main
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--method',choices=METHODS,required=True);p.add_argument('--shield',choices=['off','hocbf'],required=True)
    p.add_argument('--preset',choices=['pilot','full'],default='pilot');p.add_argument('--workers',type=int,default=1);p.add_argument('--output',required=True);p.add_argument('--resume',action='store_true')
    a=p.parse_args();args=finalize(parser().parse_args(['--methods',a.method,'--shield',a.shield,'--preset',a.preset,'--workers',str(a.workers),'--output',a.output]+(['--resume'] if a.resume else [])));main(args)
