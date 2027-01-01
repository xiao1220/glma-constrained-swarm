"""Read the matched V2 trunk7 arms; add only their canonical inference probes."""
from common import *
import torch
from argparse import Namespace
from encoders.cache import FrozenCache
from bench.run_m3 import interpolation_sweep

def main():
    threads();cache=FrozenCache();out={}
    for seed in [7,19]:
        source=G/('results/reviewer_audits/interface_switch_projection_20261229_104424/B_projected_seed7' if seed==7 else 'results/reviewer_audits/final_3traps_v2/B_projected_seed19')
        checkpoint=source/'checkpoint.pt';rows=[read(p) for p in sorted((source/'evaluation50/episodes').glob('*.json'))]
        assert len(rows)==50 and {r['seed'] for r in rows}==set(range(42000,42050))
        protocol=read(source/'ARM_PROTOCOL.json');training=read(source/'TRAINING_AUDIT.json')
        assert training['new_training_episodes']==190
        target=O/f'trunk7_rng{seed}_INTERPOLATION400.json'
        if target.exists():interp=read(target)
        else:
            model,cfg=load_policy(cache,checkpoint);model.requires_grad_(False)
            with torch.no_grad():interp=interpolation_sweep(cache,model,None,model,{'method':'GLMA-Full','shield':'hocbf'},cfg,Namespace(action_gain=1.1,a_slew_max=.8,a_track_margin=.5,latent_semantics=True,action_repeat=4))
            write(target,interp)
        out[str(seed)]={'status':'complete','source_folder':str(source.relative_to(G)),
            'source_checkpoint_sha256':sha(checkpoint),'source_protocol':protocol,
            'source_training_audit':training,'evaluation':{**{k:stats([r['metrics'][k] for r in rows]) for k in ['SR','CR','AAS','SCS']},
                'QP_terminations':sum(int(r['metrics']['shield_failure']) for r in rows),
                'tracking_violations':sum(r['metrics']['tracking_bound_violations'] for r in rows)},
            'interpolation':interp}
        print(json.dumps({'trunk7_rng':seed,'AAS':out[str(seed)]['evaluation']['AAS'],'rho':interp['interp_sweep_rho'],'span':interp['interp_sweep_speed_span']}),flush=True)
    write(O/'ARCHIVED_TRUNK7_CELLS.json',out)

if __name__=='__main__':main()
