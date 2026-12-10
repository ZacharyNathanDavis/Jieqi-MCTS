"""Observer-only teacher dataset and masked losses for existing auxiliary heads.

No training job or optimizer is created here. ABJ node costs never masquerade
as MCTS visits. Candidate-relative policy has its own mask and normalizer.
"""
from functools import lru_cache
from pathlib import Path
import hashlib
import numpy as np
from tactical_targets import validate_saved,LOSS_WEIGHTS
from trace_data import read,sha,need
from make_dataset import load_lines,split
from root_label_sources import DATASET as DATASET_V4,ROW as ROW_V4,INDEX as INDEX_V4,HEADER as HEADER_V4,apply_overlay,validate_root
from action_table import action_map
FULL_TO_COMPACT=np.full(8100,-1,dtype='i8');FULL_TO_COMPACT[action_map()]=np.arange(2550)
DUMMY_ACTION=int(action_map()[0])

def mirror_actions(a):
 a=np.asarray(a,dtype='i8');f=a//90;t=a%90
 return (f//9*9+8-f%9)*90+t//9*9+8-t%9

def unpack(raw):
 raw=bytes.fromhex(raw);need(len(raw)==260,'Wrong observer input size')
 b=np.zeros((18,10,9),dtype='f4');b[:16]=np.unpackbits(np.frombuffer(raw[:180],dtype='u1'),bitorder='little').reshape(16,10,9)
 b[16]=np.linspace(-1,1,10)[:,None];b[17]=np.linspace(-1,1,9)[None,:]
 g=np.frombuffer(raw[180:],dtype='<f4').copy();need(np.isfinite(g).all() and (g>=0).all() and (g<=1.00001).all(),'Invalid observer globals')
 return b,g

class TeacherDataset:
 def __init__(self,manifests):
  if isinstance(manifests,(str,Path)):manifests=[manifests]
  self.entries=[];self.sources=[];seeds=set()
  # Explicit index supports lightweight V4 overlays on immutable V3 files.
  expanded=[]
  for path in manifests:
   m=read(path)
   if m['schema']==INDEX_V4:
    need(m.get('complete') is True,'V4 dataset index is incomplete; finish/resume label upgrade first')
    for item in m['manifests']:
     source=Path(path).resolve().parent/item['path'];need(sha(source)==item['sha256'],'V4 index manifest changed');expanded.append(source)
   else:expanded.append(path)
  for path in expanded:
   m=read(path);need(m['schema'] in ['abj_teacher_dataset_tactics_v3',DATASET_V4],'Wrong teacher dataset schema')
   need(m['input_profile']=='abj_v3_legacy120_capture_or_reveal_clock' and m['score_scale']==430.,'Explicit teacher input/score contract differs')
   need(m['hard_bound_loss_enabled'] is False,'Unapproved hard-bound semantics')
   self.sources.append(dict(path=str(path),sha256=sha(path),manifest=m))
   for original in m['entries']:
    e=dict(original);e['path']=str((Path(path).resolve().parent/e['path']).resolve())
    e['effective_schema']=m['schema']
    if e.get('root_overlay'):
     need(m['schema']==DATASET_V4,'V4 overlay attached to unversioned dataset')
     e['root_overlay']=dict(e['root_overlay'],path=str((Path(path).resolve().parent/e['root_overlay']['path']).resolve()))
     need(sha(e['root_overlay']['path'])==e['root_overlay']['sha256'],'V4 root overlay changed')
    need(e['game_seed'] not in seeds and e['split']==split(e['game_seed']),'Repeated game or changed split')
    need(sha(e['path'])==e['sha256'],'Teacher samples file hash mismatch')
    seeds.add(e['game_seed']);self.entries.append(e)
  self.offsets=np.r_[0,np.cumsum([e['rows'] for e in self.entries])]
  self.ids={name:np.concatenate([np.arange(self.offsets[i],self.offsets[i+1]) for i,e in enumerate(self.entries) if e['split']==name])
    if any(e['split']==name for e in self.entries) else np.empty(0,'i8') for name in ['train','validation']}

 @lru_cache(maxsize=4)
 def game(self,i):
  e=self.entries[i];need(sha(e['path'])==e['sha256'],'Teacher sample file changed')
  data=load_lines(e['path']);header,rows=data[0],data[1:]
  need(header['seed']==e['game_seed'] and header['split']==e['split'] and len(rows)==e['rows'],'Teacher group identity differs')
  if e.get('root_overlay'):
   need(header['schema']=='abj_teacher_samples_tactics_v3','Overlay source must remain immutable V3 samples')
   need(sha(e['root_overlay']['path'])==e['root_overlay']['sha256'],'Root overlay changed after dataset initialization')
   overlay=load_lines(Path(e['root_overlay']['path']))
   need(len(overlay)==1 and overlay[0]['source_samples_sha256']==e['sha256'],'Overlay sample binding differs')
   need(overlay[0]['game_seed']==e['game_seed'] and overlay[0]['split']==e['split'],'Overlay seed/split differs')
   need(overlay[0]['actual_trajectory_sha256']==header['original_game_sha256'],'Overlay actual trajectory differs')
   for target in overlay[0]['roots'].values():
    need(target['target']['actual_trajectory_sha256']==header['original_game_sha256'],'Root target origin differs')
   rows=apply_overlay(rows,overlay[0])
  elif e['effective_schema']==DATASET_V4:
   need(header['schema']==HEADER_V4,'Physical V4 sample header differs')
  for r in rows:
   need(r['game_seed']==e['game_seed'] and r['split']==e['split'],'Internal/mirror split leak')
   expected_schema=ROW_V4 if e['effective_schema']==DATASET_V4 else 'abj_branch_teacher_tactics_v3'
   need(r['schema']==expected_schema and not r['proof_verified'],'Teacher schema differs or estimate mislabeled as proof')
   need(r['teacher_engine_sha256']==header['engine_sha256'] and r['teacher_weights_sha256']==header['weights_sha256'],'Teacher provenance differs from bound collection')
   need(hashlib.sha256(bytes.fromhex(r['features_hex'])).hexdigest()==r['observation_sha256'],'Observer hash differs')
   need(r['observer_view_verified'],'Unverified actor observation')
   validate_saved(r)
   if e['effective_schema']==DATASET_V4 and r['sample_kind']=='actual_root':
    validate_root(r);need(r['root_targets']['actual_trajectory_sha256']==header['original_game_sha256'],'Physical V4 root origin differs')
   if r['sample_kind']!='actual_root':
    need(not r['outcome_mask'] and not any(r['future_mask']) and not r['moves_left_mask'],'Hypothetical branch inherits actual outcome')
  return rows

 def row(self,index):
  need(0<=index<self.offsets[-1],'Row index outside dataset')
  gi=int(np.searchsorted(self.offsets,index,side='right')-1)
  return self.game(gi)[int(index-self.offsets[gi])]

 def sample(self,index,mirror=False):
  r=self.row(index);board,g=unpack(r['features_hex']);candidates=r['candidates']
  actions=np.array([c['action'] for c in candidates] or [DUMMY_ACTION],dtype='i8');need(len(set(actions.tolist()))==len(actions),'Repeated candidate action')
  qmask=np.array([c['value_mask'] for c in candidates] or [False]);scores=np.array([c['score'] for c in candidates] or [0],dtype='f4')
  q=(2/(1+np.exp(-np.clip(scores,-10000,10000)/430.))-1).astype('f4')
  probabilities=np.zeros(len(actions),'f4')
  if len(r['policy_probabilities']):
   need(len(r['policy_mask'])==len(r['policy_probabilities']) and len(r['policy_mask'])>=2,'Malformed candidate policy')
   mapping={int(a):float(p) for a,p in zip(r['policy_mask'],r['policy_probabilities'])}
   probabilities=np.array([mapping.get(int(a),0.) for a in actions],'f4')
   need(np.isclose(probabilities.sum(),1) and (probabilities>=0).all(),'Candidate policy probability invalid')
  root_v4=r.get('root_targets') if r['sample_kind']=='actual_root' else None
  best=root_v4['policy_action'] if root_v4 is not None else r.get('teacher_best_supported_action',r.get('played_action',DUMMY_ACTION))
  main_mask=root_v4['policy_mask'] if root_v4 is not None else bool(r.get('main_policy_approved',False) and 'teacher_best_supported_action' in r)
  future=np.array(r['future_board'],dtype='i8')
  if mirror:
   board=board[:,:,::-1].copy();board[17]=np.linspace(-1,1,9)[None,:]
   actions=mirror_actions(actions);best=int(mirror_actions([best])[0]);future=future.reshape(2,10,9)[:,:,::-1].reshape(2,90).copy()
  compact=FULL_TO_COMPACT[actions];need((compact>=0).all(),'Candidate outside network geometry')
  teacher=root_v4['score'] if root_v4 is not None else r.get('teacher_score')
  teacher_valid=root_v4['teacher_value_mask'] if root_v4 is not None else teacher is not None and abs(teacher)<8000
  utility=float(1/(1+np.exp(-teacher/430.))) if teacher_valid else 0.
  outcome=float(r['outcome'])/2
  value=(.7*utility+.3*outcome) if teacher_valid and r['outcome_mask'] else utility if teacher_valid else outcome
  reveal=[c['reveal_supervision'] for c in candidates]
  probabilities_reveal=np.asarray([x['probability'] for x in reveal] or [[0.]*6],dtype='f4')
  target_reveal=np.asarray([x['target'] for x in reveal] or [[0.]*6],dtype='f4')
  mask_reveal=np.asarray([x['mask'] for x in reveal] or [[False]*6],dtype=bool)
  complete=np.asarray([x['mean_mask'] for x in reveal] or [False],dtype=bool)
  correction=r['search_correction']
  tactics=r['tactical_supervision']
  see_target=np.zeros(2550,'f4');see_mask=np.zeros(2550,bool);see_group=np.ones(2550,'i8')
  for label in tactics['see']:
   a=int(mirror_actions([label['action']])[0]) if mirror else label['action']
   index=FULL_TO_COMPACT[a];need(index>=0,'SEE action outside compact geometry')
   see_target[index]=label['target'];see_mask[index]=label['mask'];see_group[index]=int(np.sign(label['cp']))+1
  threat_target=np.zeros(90,'f4');threat_mask=np.zeros(90,bool);threat_attacked=np.zeros(90,bool)
  for label in tactics['dark_threat']:
   sq=label['square'];sq=sq//9*9+8-sq%9 if mirror else sq
   threat_target[sq]=label['target'];threat_mask[sq]=label['mask'];threat_attacked[sq]=label['attacked']
  sample=dict(board=board,globals=g,actions=compact,candidate_mask=np.array([True]*len(candidates) or [False]),
   q=q,q_mask=qmask,teacher_scores=scores,candidate_policy=probabilities,candidate_policy_mask=bool(probabilities.sum()>0),
   main_action=np.int64(FULL_TO_COMPACT[best]),main_policy_mask=main_mask,
   value=np.float32(value),value_mask=bool(teacher_valid or r['outcome_mask']),outcome=np.int64(r['outcome']),outcome_mask=bool(r['outcome_mask']),
   short_value=np.array(r['short_value'],'f4'),short_mask=np.array(r['short_mask'],bool),
   future_board=future,future_mask=np.array(r['future_mask'],bool),moves_left=np.float32(r['moves_left']),moves_left_mask=bool(r['moves_left_mask']),
   weight=np.float32(r['root_normalized_weight']),
   refutation_action=np.int64(FULL_TO_COMPACT[best]),refutation_mask=bool(r['strong_response'] and 'teacher_best_supported_action' in r),
   reveal_probability=probabilities_reveal,reveal_target=target_reveal,reveal_mask=mask_reveal,reveal_mean_mask=complete,
   correction_target=np.array(correction['target'],'f4'),correction_mask=np.array(correction['mask'],bool),
   see_target=see_target,see_mask=see_mask,see_group=see_group,
   dark_threat_target=threat_target,dark_threat_mask=threat_mask,dark_threat_attacked=threat_attacked)
  return sample

 def batch(self,ids,*,mirror=False,seed=0,device='cpu'):
  import torch
  rng=np.random.default_rng(seed);samples=[self.sample(int(i),bool(mirror and rng.random()<.5)) for i in ids]
  need(samples,'Empty batch');n=max(len(s['actions']) for s in samples)
  variable={'actions','candidate_mask','q','q_mask','teacher_scores','candidate_policy','reveal_mean_mask'}
  matrices={'reveal_probability','reveal_target','reveal_mask'};result={}
  for key in samples[0]:
   values=[np.pad(s[key],(0,n-len(s[key]))) if key in variable else
     np.pad(s[key],((0,n-len(s[key])),(0,0))) if key in matrices else s[key] for s in samples]
   result[key]=torch.from_numpy(np.asarray(values)).to(device)
  return result

def teacher_loss(output,batch):
 import torch
 from torch.nn import functional as F
 w=batch['weight'];actions=batch['actions'];mask=batch['candidate_mask'];qm=batch['q_mask']&mask
 def avg(v,m):
  weights=w*m.to(w.dtype);return (v*weights).sum()/weights.sum().clamp_min(1e-12)
 value=avg((output['value']-batch['value']).square(),batch['value_mask'])
 policy=avg(F.cross_entropy(output['policy'],batch['main_action'],reduction='none'),batch['main_policy_mask'])
 wdl=avg(F.cross_entropy(output['wdl'],batch['outcome'],reduction='none'),batch['outcome_mask'])
 short_w=w[:,None]*batch['short_mask'];short=((output['short_value']-batch['short_value']).square()*short_w).sum()/short_w.sum().clamp_min(1e-12)
 residual=(output['short_value'].detach()-batch['short_value']).square()
 error=((output['value_error']-residual).square()*short_w).sum()/short_w.sum().clamp_min(1e-12)
 prediction=output['action_q'].gather(1,actions);qweights=qm.to(w.dtype);qweights/=qweights.sum(-1,keepdim=True).clamp_min(1)
 q=avg((qweights*(prediction-batch['q']).square()).sum(-1),qm.any(-1))
 delta=batch['teacher_scores'][:,:,None]-batch['teacher_scores'][:,None,:]
 pairs=qm[:,:,None]&qm[:,None,:]&(delta>=100)
 pw=pairs.to(w.dtype);pw/=pw.sum((1,2),keepdim=True).clamp_min(1)
 ranking=avg((pw*F.softplus(-4*(prediction[:,:,None]-prediction[:,None,:]))).sum((1,2)),pairs.any(-1).any(-1))
 soft_logits=output['soft_policy'].gather(1,actions).masked_fill(~qm,-1e9)
 soft=avg(-(batch['candidate_policy']*soft_logits.log_softmax(-1)).sum(-1),batch['candidate_policy_mask'])
 future_ce=F.cross_entropy(output['future_board'].flatten(0,1),batch['future_board'].flatten(0,1),reduction='none').reshape(len(w),2,90).mean(-1)
 fw=w[:,None]*batch['future_mask'];future=(fw*future_ce).sum()/fw.sum().clamp_min(1e-12)
 left=avg(F.huber_loss(output['moves_left'],batch['moves_left'],reduction='none'),batch['moves_left_mask'])
 losses=dict(value=value,policy=policy,wdl=wdl,short_value=short,value_error=error,action_q=q,q_pair=ranking,soft_policy=soft,future_board=future,moves_left=left)
 # Kept equal to the existing auxiliary-weight starting point, not tuned on
 # the preflight results. Original deployment heads remain P/V only.
 weights=dict(value=1.,policy=.01,wdl=.1,short_value=.1,value_error=.01,action_q=.05,q_pair=.01,soft_policy=.05,future_board=.02,moves_left=.01)
 total=sum(losses[k]*weights[k] for k in losses)
 metrics=dict(rows=len(w),q_actions=int(qm.sum()),q_pairs=int(pairs.sum()),candidate_policy_rows=int(batch['candidate_policy_mask'].sum()),
              actual_WDL_rows=int(batch['outcome_mask'].sum()),hypothetical_outcome_rows=0,hard_bound_loss=False)
 return total,losses,metrics


def extended_teacher_loss_v2(output,batch):
 import torch
 from torch.nn import functional as F
 total,losses,metrics=teacher_loss(output,batch);w=batch['weight'];actions=batch['actions'];cm=batch['candidate_mask']
 def avg_rows(value,valid):
  ww=w*valid.to(w.dtype);return (ww*value).sum()/ww.sum().clamp_min(1e-12)
 ref=avg_rows(F.cross_entropy(output['policy'],batch['refutation_action'],reduction='none'),batch['refutation_mask'])
 pred=output['reveal_probe_value'].gather(1,actions[:,:,None].expand(-1,-1,6))
 mask=batch['reveal_mask']&cm[:,:,None];prob=batch['reveal_probability'];mass=(prob*mask).sum(-1)
 condition=((pred-batch['reveal_target']).square()*prob*mask).sum(-1)/mass.clamp_min(1e-12)
 active=mass>0;row=condition.sum(-1)/active.sum(-1).clamp_min(1)
 condition_loss=avg_rows(row,active.any(-1))
 mean_mask=batch['reveal_mean_mask']&cm
 mean_target=(prob*batch['reveal_target']).sum(-1);mean_pred=(prob*pred).sum(-1)
 mean_rows=((mean_pred-mean_target).square()*mean_mask).sum(-1)/mean_mask.sum(-1).clamp_min(1)
 mean_loss=avg_rows(mean_rows,mean_mask.any(-1))
 mask_c=batch['correction_mask'];wc=w[:,None]*mask_c
 correction=((output['search_correction']-batch['correction_target']).square()*wc).sum()/wc.sum().clamp_min(1e-12)
 additions=dict(refutation_policy=ref,reveal_condition=condition_loss,reveal_expectation=mean_loss,search_correction=correction)
 for k,v in additions.items():losses[k]=v
 total=total+.01*ref+.03*condition_loss+.01*mean_loss+.02*correction
 metrics.update(refutation_rows=int(batch['refutation_mask'].sum()),reveal_conditions=int(mask.sum()),
   reveal_complete_expectations=int(mean_mask.sum()),correction_labels=int(mask_c.sum()))
 return total,losses,metrics


def weak_tactical_losses(output,batch):
 """Weak material targets, normalized per row and per present label group.

 SEE negative/zero/positive groups have equal mass within each root.
 Attacked/unattacked dark-piece groups have equal mass within each root.
 Missing labels produce exactly zero gradient; group masks never use NN values.
 """
 import torch
 from torch.nn import functional as F
 w=batch['weight']
 def grouped(pred,target,mask,groups,count):
  error=F.huber_loss(pred,target,reduction='none',delta=.5)
  numerator=error.sum(-1)*0;denominator=w*0
  for group in range(count):
   valid=mask&(groups==group);n=valid.sum(-1)
   numerator=numerator+(error*valid).sum(-1)/n.clamp_min(1)
   denominator=denominator+(n>0).to(w.dtype)
  row=numerator/denominator.clamp_min(1);weight=w*(denominator>0)
  return (row*weight).sum()/weight.sum().clamp_min(1e-12)
 see=grouped(output['see_exchange'],batch['see_target'],batch['see_mask'],batch['see_group'],3)
 threat=grouped(output['dark_threat_loss'],batch['dark_threat_target'],batch['dark_threat_mask'],batch['dark_threat_attacked'].long(),2)
 return dict(see=see,dark_threat_loss=threat)


def extended_teacher_loss(output,batch):
 total,losses,metrics=extended_teacher_loss_v2(output,batch)
 added=weak_tactical_losses(output,batch);losses.update(added)
 total=total+sum(LOSS_WEIGHTS[k]*v for k,v in added.items())
 metrics.update(see_labels=int(batch['see_mask'].sum()),
   see_negative=int((batch['see_mask']&(batch['see_target']<0)).sum()),
   dark_threat_labels=int(batch['dark_threat_mask'].sum()),
   dark_attacked_labels=int((batch['dark_threat_mask']&batch['dark_threat_attacked']).sum()))
 return total,losses,metrics
