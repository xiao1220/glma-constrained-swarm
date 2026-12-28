"""Read-only saved-result/checkpoint inspection. No model construction or training."""
import os
for k in ('HF_HUB_OFFLINE','TRANSFORMERS_OFFLINE','OPENBLAS_NUM_THREADS','OMP_NUM_THREADS'):os.environ[k]='1'
import json,hashlib
from pathlib import Path
import torch
ROOT=Path(__file__).resolve().parents[1];D=ROOT/'results/m3_full'

def main():
 audit=json.loads((D/'M4A_AUDIT_REPORT.json').read_text());stats=json.loads((D/'tables/statistics_complete.json').read_text())['statistics'];pilot=json.loads((ROOT/'results/m333/pilot/REPORT_M39.json').read_text())
 choices={'GLMA-Full':'GLMA-Full__hocbf','MAPPO':'MAPPO__off','PPO+CBF':'PPO+CBF__hocbf','VLM-Social-Nav':'VLM-Social-Nav__off','HEIGHT':'HEIGHT__off','ORCA':'ORCA__off','SFM':'SFM__off','APF':'APF__off','MLP':'ablation_mlp','w/o L_topo':'ablation_no_ltopo'}
 keys={'GLMA-Full':'GLMA-Full__hocbf','MLP':'ablation_mlp','w/o L_topo':'ablation_no_ltopo','MAPPO':'MAPPO__trained','PPO+CBF':'PPO+CBF__trained','HEIGHT':'HEIGHT__trained'};out={'methods':{},'source':'Saved checkpoint tensors/optimizer state, audited paired test statistics. No new timing or inference.','frozen_pretrained_encoder_count':None,'encoder_count_note':'Pretrained encoder weights are not stored in policy checkpoints; no guessed encoder parameter count.','M333_GO':pilot['GO']}
 for name,config in choices.items():
  out['methods'][name]={'config':config,**{metric:stats[config][metric] for metric in ('step_latency_ms','qp_latency_ms')}}
  # Inference-only action selection was not part of the M4A paired test family;
  # saved summaries contain it but are outside this inspector's allowed sources.
  out['methods'][name]['inference_latency_ms']=None
  out['methods'][name]['inference_note']='Not present in permitted audit/statistics inputs; step time is physics/shield computation, not policy-only inference.'
 for name,key in keys.items():
  path=D/'training'/key/'last.pt';s=torch.load(path,weights_only=False,map_location='cpu');state=s['policy'];buffers={'exploration_scale','training_anchor_contexts'}
  params={k:v.numel() for k,v in state.items() if k not in buffers};total=sum(params.values());assert total==s['config']['parameter_count'],(name,total,s['config']['parameter_count'])
  head=sum(v for k,v in params.items() if k.startswith('semantic_head.'));adapter=sum(v for k,v in params.items() if k.startswith('adapter.'));control=sum(v for k,v in params.items() if k.startswith(('margin.','actuator.')))
  has_head=head>0;fixed=control if has_head else control+adapter
  p={'policy_parameters_total':total,'adapter_parameters':adapter,'stage1_trainable_parameters':total-fixed-head,'stage1_fixed_control_parameters':fixed,'stage1_fixed_semantic_head_parameters':head,'stage2_trainable_head_parameters':head if has_head else None,'stage2_frozen_policy_parameters':total-head if has_head else None,'parameter_tensors':len(params),'optimizer_initialized_moment_parameters':sum(v['exp_avg'].numel() for v in s['optimizer']['state'].values() if 'exp_avg' in v),'counting_note':'Buffers excluded. Total checked against saved parameter_count. Frozen control heads excluded; baseline adapters fixed. Stage1 counts include value networks. Head99 counts all 3x32+3 stored parameters, before rank2 projection.'}
  out['methods'][name].update(parameters=p,episodes_completed=s['next_episode'],training_wall_seconds=s['training_wall'],final_L_topo=s['topo_values'][-1],checkpoint_sha256=hashlib.sha256(path.read_bytes()).hexdigest())
 path=D/'M5_EFFICIENCY_AUDIT.json';path.write_text(json.dumps(out,indent=2,sort_keys=True,allow_nan=False)+'\n')
 print(json.dumps(out['methods'],indent=2))
if __name__=='__main__':main()
