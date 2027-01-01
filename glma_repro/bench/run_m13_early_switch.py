"""Read-only checkpoint audits and canonical 50-seed early semantic-switch test.
Writes only to a caller-supplied fresh audit directory. No source/manuscript edits.
"""
import os
for k in ('HF_HUB_OFFLINE','TRANSFORMERS_OFFLINE','OPENBLAS_NUM_THREADS','OMP_NUM_THREADS'):os.environ[k]='1'
import argparse,csv,hashlib,inspect,json,math,time
from pathlib import Path
from collections import Counter
import numpy as np
import torch
from encoders.cache import FrozenCache
from baselines.factory import build_policy,choose_action
from core.metrics import load_aas
from core.hocbf_qp import SemanticZOH,guarded_update
from env.swarm_env import SwarmEnv
from models.glma_policy import GLMAPolicy
from train.train_ppo import configure_training_stage,paired_semantic_ppo_update
ROOT=Path(__file__).resolve().parents[1]
BASE=ROOT/'results/m3_full'
CALIBRATION=ROOT/'results/m36/calibration/aas_calibration.npz'

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p):return json.loads(Path(p).read_text())
def write(p,obj):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
    with p.open('x') as f:json.dump(obj,f,indent=2,sort_keys=True,allow_nan=False);f.write('\n')
def threads():
    torch.set_num_threads(1)
    try:torch.set_num_interop_threads(1)
    except RuntimeError:pass
    if torch.__version__.split('+')[0]!='2.5.1':raise RuntimeError('Expected PyTorch 2.5.1')
def load_policy(cache,path):
    saved=torch.load(path,map_location='cpu',weights_only=False);cfg=saved.get('config',{})
    model=build_policy(cache,'GLMA-Full',cfg.get('latent_dim',32),cfg.get('encoder_type','attention'))
    model.load_state_dict(saved['policy']);model.eval();return model,cfg

def summarize(rows):
    result={}
    for name in ('SR','CR','AAS','SCS'):
        a=np.array([r['metrics'][name] for r in rows],float)
        if len(a)!=50 or not np.isfinite(a).all():raise ValueError('Nonfinite or incomplete '+name)
        result[name]={'mean':float(a.mean()),'SD':float(a.std(ddof=1)),'n':len(a)}
    result['QP_terminations']=sum(int(r['metrics']['shield_failure']) for r in rows)
    result['tracking_violations']=sum(int(r['metrics']['tracking_bound_violations']) for r in rows)
    result['triggered_episodes']=sum(bool(r.get('proposals')) for r in rows)
    proposals=[q for r in rows for q in r.get('proposals',[])]
    result.update(total_proposals=len(proposals),accepted=sum(q['accepted'] for q in proposals),rejected=sum(not q['accepted'] for q in proposals),rejection_reasons=dict(Counter(q['reason'] for q in proposals if not q['accepted'])))
    return result

def evaluate50(checkpoint,out,trigger_step=None):
    out=Path(out);out.mkdir(parents=True,exist_ok=False);cache=FrozenCache();policy,cfg=load_policy(cache,checkpoint)
    plan=read(BASE/'plan.json');W=load_aas(CALIBRATION)
    expected=read(BASE/'M4A_AUDIT_REPORT.json')['protected_hashes']['results/m36/calibration/aas_calibration.npz']
    assert sha(CALIBRATION)==expected
    specs=read(ROOT/'assets/eval_manifest.json')['episodes'];assert [s['seed'] for s in specs]==list(range(42000,42050))
    rows=[];start=time.perf_counter()
    for spec in specs:
        env=SwarmEnv(cache,policy.adapter,policy.margin,policy.actuator,spec['scene_id'],spec['prompt_id'],cfg.get('modality','full'),cfg.get('no_llm',False),True,plan['max_steps'],evaluation_map=W,action_gain=plan['action_gain'],a_slew_max=plan['a_slew_max'],a_track_margin=plan['a_track_margin'],latent_semantics=plan['latent_semantics'])
        obs,_=env.reset(seed=spec['seed']);proposals=[];done=False
        with torch.no_grad():expected_delta=float(policy.margin(policy.adapter(torch.as_tensor(obs['context']))))
        assert abs(env.semantic.delta-expected_delta)<1e-12
        while not env.finished:
            # Proposal comes before computing the next policy action at a decision boundary.
            if trigger_step is not None and env.tick>=trigger_step and not done:
                old_prompt=env.prompt_id;old_delta=env.semantic.delta
                decision=env.propose_semantics(15)
                proposals.append({'physics_step':env.tick,'time_seconds':env.tick*env.dt,'old_prompt_id':old_prompt,'proposed_prompt_id':15,'accepted':bool(decision.accepted),'reason':decision.reason,'jump_bound':float(decision.bound),'old_delta':old_delta,'result_delta':env.semantic.delta,'continuation_certificate_supplied':False});done=True
                if decision.accepted:obs=env._observe()
            action=choose_action('GLMA-Full',None,policy,obs,env,True)
            for j in range(plan['action_repeat']):
                obs,_,term,trunc,_=env.step(action,observe=j==plan['action_repeat']-1)
                if term or trunc:break
        metrics=env.episode_metrics()
        row={**spec,'final_prompt_id':env.prompt_id,'metrics':metrics,'proposals':proposals,'checkpoint_sha256':sha(checkpoint),'calibration_sha256':expected,'pre_LayerNorm_margin_runtime_verified':True}
        write(out/'episodes'/f"seed{spec['seed']}.json",row);rows.append(row)
        if len(rows)%10==0:print(f'eval {out.name}: {len(rows)}/50',flush=True)
    flat=[]
    for r in rows:
        flat.append({'seed':r['seed'],'scene_id':r['scene_id'],'initial_prompt':r['prompt_id'],'final_prompt':r['final_prompt_id'],**{k:r['metrics'][k] for k in ['SR','CR','AAS','SCS','steps','mean_speed','shield_failure','tracking_bound_violations']},'triggered':bool(r['proposals']),'accepted':sum(q['accepted'] for q in r['proposals']),'rejected':sum(not q['accepted'] for q in r['proposals'])})
    with (out/'episodes.csv').open('x',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(flat[0]));w.writeheader();w.writerows(flat)
    result={**summarize(rows),'checkpoint':str(Path(checkpoint).relative_to(ROOT)),'checkpoint_sha256':sha(checkpoint),'calibration_sha256':expected,'trigger_step':trigger_step,'action_repeat':plan['action_repeat'],'max_physics_steps':plan['max_steps'],'dt':.02,'wall_seconds':time.perf_counter()-start,'AAS_definition':'Canonical complete-episode AAS with locked M36 map and final accepted prompt; no recalibration.','guard_semantics':'Original API and continuation checks unchanged; rejected candidate-QP proposals are not episode QP terminations.'}
    write(out/'SUMMARY.json',result);return result

def source_ref(fn):return {'file':str(Path(inspect.getsourcefile(fn)).relative_to(ROOT)),'line':inspect.getsourcelines(fn)[1],'source':inspect.getsource(fn)}
def audits(out):
    cache=FrozenCache();specs=read(ROOT/'assets/eval_manifest.json')['episodes'];table={};all_rows=[]
    paths={'default_beta1_d32':'GLMA-Full__hocbf','beta_0.5':'beta_0.5','beta_2.0':'beta_2.0','d8':'latent_8','d16':'latent_16','d64':'latent_64'}
    default=None
    for label,folder in paths.items():
        cp=BASE/'training'/folder/'checkpoint.pt'
        if not cp.exists():table[label]={'available':False};continue
        model,cfg=load_policy(cache,cp)
        with torch.no_grad():
            x=torch.stack([cache.context(s['prompt_id'],s['scene_id']) for s in specs]);z=model.adapter(x);norm=z.norm(dim=-1);std=z.std(dim=-1,unbiased=False);center=model.adapter(model.training_anchor_contexts).mean(0);cstd=(z-center).std(dim=-1,unbiased=False);post=model.condition_latent(z)
        table[label]={'available':True,'latent_dim':int(z.shape[1]),'beta':cfg.get('beta',1.),'mean_raw_norm':float(norm.mean()),'SD_raw_norm':float(norm.std(unbiased=True)),'mean_norm_over_sqrt_dim':float((norm/math.sqrt(z.shape[1])).mean()),'raw_feature_std_min':float(std.min()),'raw_feature_std_max':float(std.max()),'centered_feature_std_min':float(cstd.min()),'centered_feature_std_max':float(cstd.max()),'mean_conditioned_norm':float(post.norm(dim=-1).mean()),'checkpoint_sha256':sha(cp),'contexts':'Same 50 paired held-out seed/prompt/scene contexts'}
        for i,s in enumerate(specs):all_rows.append({'model':label,'seed':s['seed'],'prompt_id':s['prompt_id'],'scene_id':s['scene_id'],'norm_z_aff':float(norm[i]),'std_z_aff':float(std[i]),'std_centered_z':float(cstd[i])})
        if label=='default_beta1_d32':default=model
    assert default is not None
    # Broad cache diagnostic is descriptive, not a global Lipschitz certificate.
    testids=[i for i,v in enumerate(cache.data['splits']) if v!='train'];contexts=[(int(i),str(scene)) for i in testids for scene in cache.scene_ids]
    with torch.no_grad():
        z=default.adapter(torch.stack([cache.context(i,scene) for i,scene in contexts]));std=z.std(dim=-1,unbiased=False)
    interface={'margin_input':'PRE-LayerNorm z_aff = F(s)','LayerNorm_in_margin_path':False,'runtime_margin_check':'All 50 switch rollouts verify SemanticZOH delta against margin(adapter(context)).','empirical_std_diagnostic':{'nontraining_cached_contexts':len(contexts),'min':float(std.min()),'max':float(std.max()),'scope':'Empirical feature std only; no LayerNorm multiplier is required for the implemented barrier interface.'},'source_references':{'initial_hold':source_ref(SemanticZOH.__init__),'proposed_hold':source_ref(SemanticZOH.propose),'policy_only_normalization':source_ref(GLMAPolicy.condition_latent),'environment_reset':source_ref(SwarmEnv.reset),'margin':source_ref(__import__('core.manifold',fromlist=['LipschitzMargin']).LipschitzMargin.forward)}}
    refs={'semantic_update':source_ref(paired_semantic_ppo_update),'training_stage':source_ref(configure_training_stage),'guard':source_ref(guarded_update)}
    write(out/'INTERFACE_AUDIT.json',interface);write(out/'LATENT_SCALE_AUDIT.json',table);write(out/'SOURCE_REFERENCES.json',refs)
    with (out/'latent_features.csv').open('x',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(all_rows[0]));w.writeheader();w.writerows(all_rows)
    old=[read(p) for p in sorted((BASE/'configs/semantic_switch_guard/episodes').glob('*.json'))];lengths=np.array([r['metrics']['steps'] for r in old]);plan=read(BASE/'plan.json');median=float(np.median(lengths));old_step=plan['max_steps']//2;repeat=plan['action_repeat'];new_step=max(repeat,int(.25*median)//repeat*repeat)
    timing={'n':len(old),'old_trigger_step':old_step,'old_trigger_seconds':old_step*.02,'median_episode_steps':median,'median_episode_seconds':median*.02,'min_steps':int(lengths.min()),'max_steps':int(lengths.max()),'old_triggered':sum(bool(r['semantic_updates']) for r in old),'new_trigger_step':new_step,'new_trigger_seconds':new_step*.02,'rule':'floor to a policy boundary of 25% of the archived 50-episode median; fixed before this test.'};write(out/'SWITCH_TIMING_AUDIT.json',timing)
    cp=BASE/'training/GLMA-Full__hocbf/checkpoint.pt';result=evaluate50(cp,out/'A_early_switch',new_step);write(out/'A_RESULT.json',{'timing':timing,'result':result})
    print(json.dumps({'interface':'pre-LayerNorm','switch':result,'latent_means':{k:v.get('mean_raw_norm') for k,v in table.items()}},sort_keys=True),flush=True)

if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--output',type=Path,required=True);args=ap.parse_args();threads();audits(args.output)
