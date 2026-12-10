"""Training-only reveal-condition and signed correction heads; inference P/V unchanged."""
import importlib.util,math
from pathlib import Path
import sys
import torch
from torch import nn
from torch.nn import functional as F
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'search/tools'))
spec=importlib.util.spec_from_file_location('abj_extended_aux_parent',ROOT/'maintenance/20261129_aux_supervision/model.py')
parent=importlib.util.module_from_spec(spec);spec.loader.exec_module(parent)

class RevealProbeHead(nn.Module):
 def __init__(self,channels,actions,width=32):
  super().__init__();self.width=width
  self.query=nn.Linear(channels,6*width,bias=False);self.key=nn.Linear(channels,width,bias=False)
  self.source_bias=nn.Linear(channels,6,bias=False);self.target_bias=nn.Linear(channels,6,bias=False)
  self.register_buffer('source',actions//90,persistent=False);self.register_buffer('target',actions%90,persistent=False)
 def forward(self,x):
  b,n,_=x.shape;q=self.query(x).reshape(b,n,6,self.width).permute(0,2,1,3);k=self.key(x)[:,None]
  score=q@k.transpose(-1,-2)/math.sqrt(self.width)
  score=score+self.source_bias(x).transpose(1,2)[:,:,:,None]+self.target_bias(x).transpose(1,2)[:,:,None,:]
  return score[:,:,self.source,self.target].transpose(1,2).tanh()

class ExtendedAuxiliaryNBT3(parent.AuxiliaryNBT3):
 def __init__(self,base):
  super().__init__(base);c=base.model_config['channels']
  self.reveal_probe_value=RevealProbeHead(c,base.compact_to_full.clone())
  self.search_correction=nn.Linear(c*3,2)
  self.see_exchange=parent.PairHead(c,base.compact_to_full.clone(),width=16)
  self.dark_threat_loss=nn.Linear(c,1)
 def forward(self,board,global_input):
  # Keep the original operation order and precision for deployed P/V.
  b=self.base;g=b.global_encoder(global_input)
  x=b.stem(board).flatten(2).transpose(1,2)+g[:,None];relations=b.relations(board)
  for block in b.blocks:x=block(x,relations)
  x=F.silu(b.final_norm(x))
  with torch.autocast(device_type=board.device.type,enabled=False):
   x,g=x.float(),g.float();pooled=torch.cat((x.mean(1),x.amax(1),g),-1)
   value=b.value_head(pooled).squeeze(1).sigmoid();q,k=b.policy_query(x),b.policy_key(x)
   logits=q@k.transpose(-1,-2)/math.sqrt(b.model_config['policy_dim'])
   logits=logits+b.policy_from_bias(x)+b.policy_to_bias(x).transpose(1,2)
   policy=logits.reshape(-1,8100).index_select(1,b.compact_to_full)
   return dict(value=value,policy=policy,wdl=self.wdl(pooled),short_value=self.short(pooled).sigmoid(),
    value_error=F.softplus(self.error(pooled)),soft_policy=self.soft_policy(x),action_q=self.action_q(x).tanh(),
    future_board=self.future(x).reshape(-1,90,2,17).permute(0,2,3,1),moves_left=F.softplus(self.moves_left(pooled).squeeze(1)),
    reveal_probe_value=self.reveal_probe_value(x),search_correction=self.search_correction(pooled).tanh(),
    see_exchange=self.see_exchange(x),dark_threat_loss=F.softplus(self.dark_threat_loss(x).squeeze(-1)))
 def training_checkpoint(self,config,**metadata):
  return dict(schema='nbt3_aux_teacher_tactics_v3',config=config,state_dict=self.state_dict(),**metadata)
 def freeze_for_head_calibration(self,q_labels=False):
  super().freeze_for_head_calibration(q_labels=q_labels)
  self.reveal_probe_value.requires_grad_(True);self.search_correction.requires_grad_(True)
  self.see_exchange.requires_grad_(True);self.dark_threat_loss.requires_grad_(True)
  return [p for p in self.parameters() if p.requires_grad]

def load_extended_checkpoint(path,device='cpu'):
 """Load a pinned base NBT3 or resume an explicitly versioned auxiliary model."""
 from jieqi_nbt3_network import JieqiNBT3,ARCHITECTURE,CONFIG
 state=torch.load(path,map_location='cpu',weights_only=False)
 base=JieqiNBT3(CONFIG)
 if state.get('schema')=='nbt3_aux_teacher_tactics_v3':
  model=ExtendedAuxiliaryNBT3(base);model.load_state_dict(state['state_dict'],strict=True)
 elif state.get('schema')=='nbt3_aux_teacher_extensions_v2':
  model=ExtendedAuxiliaryNBT3(base);missing,unexpected=model.load_state_dict(state['state_dict'],strict=False)
  if unexpected or not missing or any(not k.startswith(('see_exchange.','dark_threat_loss.')) for k in missing):
   raise ValueError('V2 auxiliary checkpoint does not match the pinned NBT3')
 elif state.get('architecture')==ARCHITECTURE and state.get('model_config')==CONFIG:
  base.load_state_dict(state['state_dict'],strict=True);model=ExtendedAuxiliaryNBT3(base)
 elif state.get('schema')=='nbt3_aux_supervision_v1':
  model=ExtendedAuxiliaryNBT3(base);missing,unexpected=model.load_state_dict(state['state_dict'],strict=False)
  if unexpected or not missing or any(not k.startswith(('reveal_probe_value.','search_correction.','see_exchange.','dark_threat_loss.')) for k in missing):
   raise ValueError('Old auxiliary checkpoint does not match the pinned NBT3')
 else:raise ValueError('Unknown network architecture or auxiliary checkpoint schema')
 return model.to(device)
