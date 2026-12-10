"""Streaming trace validation, branch replay, provenance and training reduction.

No alpha-beta node count is converted into MCTS visits. Every returned value
remains a selective-search teacher estimate, including nominal exact values.
"""
import argparse,copy,gzip,hashlib,json,math,struct,sys,time
from pathlib import Path
from collections import Counter,defaultdict
from targets import correction_targets,reveal_targets
import numpy as np
import zstandard as zstd

HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1]
HEADER=struct.Struct('<IIQQQQ6i')
NAMES={1:'root',2:'history',3:'parameters',4:'sky_history',10:'enter',11:'exit',12:'return_point',20:'move',21:'undo',22:'null',23:'null_undo',
 30:'evaluation',31:'tt_probe',32:'tt_store',33:'iteration',34:'move_order',35:'skip',36:'candidate',40:'chance',
 41:'chance_value',50:'root_extra',51:'root_features',52:'root_hidden',53:'rule_result',54:'root_legal',90:'search_end'}
TYPES={'K':1,'R':2,'N':3,'B':4,'A':5,'C':6,'P':7,'X':8}
SLOT_ORDER='RNBACP'
def read(p):return json.loads(Path(p).read_text(encoding='utf-8'))
def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for b in iter(lambda:f.read(1048576),b''):h.update(b)
 return h.hexdigest()
def save(p,x):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);q=p.with_name(p.name+'.tmp')
 q.write_text(json.dumps(x,ensure_ascii=False,allow_nan=False,indent=2)+'\n',encoding='utf-8')
 for attempt in range(20):
  try:q.replace(p);break
  except PermissionError:
   if attempt==19:raise
   time.sleep(.02)
def fail(message):raise ValueError(message)
def need(condition,message):
 if not condition:fail(message)

def parse_fen(fen):
 parts=fen.split();need(len(parts)==5,'FEN field count')
 board=[0]*90
 for j,rank in enumerate(parts[0].split('/')):
  c=0
  for x in rank:
   if x.isdigit():c+=int(x)
   else:board[(9-j)*9+c]=TYPES[x.upper()]|int(x.islower())*16;c+=1
  need(c==9,'FEN rank size')
 urn=np.zeros((2,6),dtype='i8');text=parts[2];i=0
 if text!='-':
  while i<len(text):
   x=text[i];i+=1;a=i
   while i<len(text) and text[i].isdigit():i+=1
   need(i>a and x.upper() in SLOT_ORDER,'FEN inventory')
   urn[int(x.islower()),SLOT_ORDER.index(x.upper())]=int(text[a:i])
 side=int(parts[1]=='b');ply=(int(parts[4])-1)*2+side
 return dict(board=board,urn=urn.tolist(),side=side,no_capture=int(parts[3]),ply=ply)

def move_text(m):
 a=m&127;b=(m>>7)&127
 return chr(97+a%9)+str(a//9)+chr(97+b%9)+str(b//9)
def action(m,side):
 a=m&127;b=(m>>7)&127
 if side==0:a=(9-a//9)*9+a%9;b=(9-b//9)*9+b%9
 return a*90+b

def feature_hex(state,no_progress):
 """Exact historical ABJ-v3 encoding (reveal/capture-reset clock /120).

 The raw native noCapture/80 and rule identity remain separate metadata.
 Counter input must be derived from the actual game, never guessed from a FEN.
 """
 sys.path.insert(0,str(ROOT/'search/tools'))
 from convert_abj_records_to_network_v2 import AbjRecord,build_input
 r=AbjRecord(tuple(state['board']),state['side'],tuple(sum(state['urn'],[])),0,0,0,state['ply'],128, state['no_capture'])
 board,g,_=build_input(r,no_progress)
 return (np.packbits(np.asarray(board[:1440],dtype='u1'),bitorder='little').tobytes()+np.asarray(g,dtype='<f4').tobytes()).hex()

def events(path):
 path=Path(path);need(not path.name.endswith(('.partial','.tmp')),'Incomplete trace file')
 source=path.open('rb');stream=zstd.ZstdDecompressor().stream_reader(source) if path.suffix=='.zst' else source
 try:
  need(stream.read(8)==b'JQTRC001','Unknown trace header')
  while True:
   raw=stream.read(64)
   if not raw:break
   need(len(raw)==64,'Truncated event header');v=HEADER.unpack(raw)
   need(v[0] in NAMES and v[1]<16*1024*1024,'Unknown event/invalid payload size')
   payload=stream.read(v[1]);need(len(payload)==v[1],'Truncated event payload')
   yield dict(kind=v[0],id=v[2],parent=v[3],key=v[4],nodes=v[5],v=list(v[6:]),payload=payload)
 finally:
  stream.close()
  if stream is not source:source.close()

def compress(path,*,remove_raw=False):
 path=Path(path);out=path.with_name(path.name+'.zst')
 need(path.is_file() and not out.exists(),'Compression input missing or destination exists')
 tmp=out.with_name(out.name+'.tmp');raw_hash=sha(path)
 with path.open('rb') as source,tmp.open('wb') as target:
  zstd.ZstdCompressor(level=3,write_checksum=True,threads=0).copy_stream(source,target)
 h=hashlib.sha256()
 with tmp.open('rb') as source,zstd.ZstdDecompressor().stream_reader(source) as stream:
  for chunk in iter(lambda:stream.read(1048576),b''):h.update(chunk)
 need(h.hexdigest()==raw_hash,'Compression roundtrip mismatch');tmp.replace(out)
 receipt=dict(raw_sha256=raw_hash,compressed_sha256=sha(out),raw_bytes=path.stat().st_size,compressed_bytes=out.stat().st_size)
 if remove_raw:
  # Only the exact successfully compressed raw file may be removed; both files
  # stay in the same explicitly selected collection folder.
  need(path.resolve().parent==out.resolve().parent and sha(path)==raw_hash,'Raw path/hash changed')
  path.unlink()
 return out,receipt

def decode(path,*,root_no_progress=None,collect_samples=True,context=None,max_internal=64,root_views=None):
 """Validate all events; restore every move/undo, call and iteration boundary.

 Internal rows require an explicit, known actor ledger matching the native
 search state. Unknown hypothetical private captures and NULL/excluded
 contexts are masked; all original branches remain preserved for diagnostics.
 """
 counts=Counter();frames={};stack=[];moves=[];state=None;root=None;footer=None;root_history=None
 sites={};estimates={};tt={};tt_sources=[];extras=[];chance_count=0;chance_by_call=defaultdict(list);params={};samples=[];iterations=[];sky_history=None
 raw_events=0;last_id=0;node_budget=0;original=None;root_searches=[];restricted=False;null_depth=0;root_legal=None;known_key=None
 no_progress=root_no_progress;safe_root=False;context=context or {};observer_views=None;observer_valid=[False,False]
 ledger_rejections=Counter()
 provenance=read(HERE/'identity.json');build=read(HERE/'build.json')
 for e in events(path):
  raw_events+=1;k=e['kind'];v=e['v'];payload=e['payload'];counts[NAMES[k]]+=1
  need(footer is None,'Trailing event after footer')
  if k not in [31,32]:
   if known_key is not None:need(e['key']==known_key,'Branch key changed without a recorded move/undo')
   known_key=e['key']
  if k==1:
   need(state is None,'Repeated root');root=payload.decode('utf-8');state=parse_fen(root);original=copy.deepcopy(state)
   need(state['side']==v[0] and state['no_capture']==v[1] and state['ply']==v[2],'Root metadata mismatch')
   safe_root=not any(p and p&15==8 for p in state['board'])
   if root_views is not None:
    need(len(root_views)==2 and root_views[state['side']]==state,'Root acting observer differs from supplied real ledgers')
    observer_views=copy.deepcopy(root_views);observer_valid=[True,True]
   else:
    observer_views=[copy.deepcopy(state),copy.deepcopy(state)];observer_valid[state['side']]=True
  elif k==2:
   need(root_history is None and len(payload)>=4,'Invalid root history')
   n=struct.unpack_from('<I',payload)[0];need(len(payload)==4+8*n+v[2]+2*v[1],'Root history lengths differ')
   keys=list(struct.unpack_from('<'+'Q'*n,payload,4));checks=list(payload[4+8*n:4+8*n+v[2]])
   base_moves=list(struct.unpack_from('<'+'H'*v[1],payload,4+8*n+v[2]))
   root_history=dict(keys=keys,checks=checks,moves=base_moves,chase_rule=v[3],natural_limit=v[4],last_irreversible=v[0])
   need(len(keys)==len(checks) and len(base_moves)==len(keys)-1 and keys[-1]==e['key'],'Invalid complete history')
  elif k==3:
   if v[5]==0:
    params=dict(line.split('=',1) for line in payload.decode('utf-8').splitlines());node_budget=(v[2]&0xffffffff)<<32|(v[1]&0xffffffff)
    restricted=bool(v[4])
  elif k==4:
   need(len(payload)==180+30*v[0]+90*v[1],'SkyRule root history length mismatch')
   sky_history=dict(entries=v[0],boards=v[1],check_limit=v[2],chase_limit=v[3],payload_hex=payload.hex())
  elif k==10:
   need(state is not None and root_history is not None and e['id']>last_id,'Call id/root invalid');last_id=e['id']
   need(e['parent']==(stack[-1] if stack else 0),'Parent call mismatch')
   stm,nocap,ply,check,aux,flags=struct.unpack('<6i',payload)
   need((stm,nocap,ply)==(state['side'],state['no_capture'],state['ply']),f"Replayed observation differs at call {e['id']}")
   inherited=frames[e['parent']]['hypothesis'] if stack else False
   # Excluded-move verification is marked by a same-ply SEARCH call nested in
   # a SEARCH frame. Descendants inherit its restricted-game assumption.
   parent=frames.get(e['parent']);excluded=bool(parent and parent['mode']==1 and v[0]==1 and parent['ply']==v[4])
   hypothesis=inherited or excluded or bool(null_depth) or restricted
   ledger_matches=bool(observer_valid[stm] and observer_views[stm]==state)
   if not observer_valid[stm]:ledger_rejections['unknown_private_capture_or_unsupplied_root_view']+=1
   elif observer_views[stm]!=state:ledger_rejections['different_actual_actor_inventory']+=1
   if hypothesis:ledger_rejections['hypothetical_game_context']+=1
   admit_state=collect_samples and ledger_matches and not hypothesis and v[0] in [1,2]
   key=(tuple(state['board']),tuple(sum(state['urn'],[])),stm,nocap,ply,tuple(m['m'] for m in moves),v[0]) if admit_state else None
   frame=dict(id=e['id'],parent=e['parent'],mode=v[0],alpha=v[1],beta=v[2],depth=v[3],ply=v[4],
              edge=v[5],qply=aux,flags=flags,side=stm,start_nodes=e['nodes'],key=e['key'],context_key=key,
              state=copy.deepcopy(state) if admit_state else None,
              moves_length=len(moves),hypothesis=hypothesis,no_progress=no_progress,children=[],evals=[],site=None,
              observer_verified=ledger_matches,incoming_reveal=((moves[-1]['m']>>14)&15) if moves else 0)
   if parent:parent['children'].append(e['id'])
   frames[e['id']]=frame;stack.append(e['id'])
  elif k==11:
   need(stack and stack[-1]==e['id'],'Unbalanced call exit');frame=frames[e['id']]
   need(len(moves)==frame['moves_length'] and state['side']==frame['side'],'Unrestored branch at exit')
   need(e['nodes']>=frame['start_nodes'],'Node count reversed')
   need(v[1]==(0 if v[3] else 1 if v[0]<=frame['alpha'] else 2 if v[0]>=frame['beta'] else 3),'Nominal bound mismatch')
   frame.update(score=v[0],bound=v[1],site=v[2],aborted=bool(v[3]),actual_depth=v[4],nodes=e['nodes']-frame['start_nodes'])
   stack.pop()
   if not frame['parent'] and frame['mode']==1:root_searches.append(frame['id'])
   if not frame['aborted'] and frame['mode'] in [1,2] and not frame['hypothesis'] and frame['state'] is not None:
    estimates.setdefault(frame['context_key'],[]).append(frame['id'])
  elif k==12:
   need(stack and e['id']==stack[-1],'Return event outside active call');sites[v[0]]=sites.get(v[0],0)+1
  elif k in [20,22]:
   need(state is not None,'Move outside root')
   saved=dict(state=copy.deepcopy(state),progress=no_progress,m=v[0] if k==20 else 0x3fff,null=k==22,key=known_key,
              observer_views=copy.deepcopy(observer_views),observer_valid=observer_valid.copy())
   need((v[2],v[3],v[4])==(state['no_capture'],state['ply'],state['side']),'Move clock/side mismatch')
   moves.append(saved)
   if k==22:null_depth+=1;state['no_capture']+=1;no_progress=None if no_progress is None else no_progress+1
   else:
    m=v[0];a=m&127;b=(m>>7)&127;reveal=(m>>14)&15;piece=state['board'][a];victim=state['board'][b]
    need(a<90 and b<90 and a!=b and piece and piece>>4==state['side'],'Move actor/source invalid')
    need(victim==v[1] and piece==v[5],'Move board mismatch')
    if piece&15==8:
     need(2<=reveal<=7 and state['urn'][state['side']][reveal-2]>0,'Invalid hypothetical reveal')
     state['urn'][state['side']][reveal-2]-=1
     piece=reveal|state['side']*16
    else:need(reveal==0,'Reveal on a face-up piece')
    state['board'][b]=piece;state['board'][a]=0;state['no_capture']=0 if victim else state['no_capture']+1
    if no_progress is not None:no_progress=0 if victim or reveal else no_progress+1
    actor=state['side']
    for viewer in [0,1]:
     view=observer_views[viewer]
     view['board'][a]=0;view['board'][b]=piece
     if reveal:
      if view['urn'][actor][reveal-2]<=0:observer_valid[viewer]=False
      else:view['urn'][actor][reveal-2]-=1
     # The hypothetical captured identity is not supplied by ABJ's search.
     # Its capturer's next information set cannot be invented from a future
     # real deal. The other player's ledger remains defined.
     if victim and victim&15==8 and viewer==actor:observer_valid[viewer]=False
     view['no_capture']=0 if victim else view['no_capture']+1
   for view in observer_views:
    view['side']^=1;view['ply']+=1
   if k==22:
    for view in observer_views:view['no_capture']+=1
   state['side']^=1;state['ply']+=1
   known_key=None
  elif k in [21,23]:
   need(moves,'Unbalanced undo');old=moves.pop()
   need(old['null']==(k==23),'Wrong undo mode')
   if k==21:need(old['m']==v[0] and old['state']['board'][(v[0]>>7)&127]==v[1],'Undo move/victim mismatch')
   if k==23:null_depth-=1
   state=old['state'];no_progress=old['progress'];known_key=old['key'];observer_views=old['observer_views'];observer_valid=old['observer_valid']
  elif k==30:
   if stack:frames[stack[-1]]['evals'].append(v)
  elif k in [31,32]:
   if k==32:tt[(e['key'],tuple(v[1:]),payload)]=dict(call=e['id'],generation=payload[0]>>2 if payload else None)
   elif v[0]:
    entry=tt.get((e['key'],tuple(v[1:]),payload))
    tt_sources.append(dict(call=e['id'],key=e['key'],depth=v[1],bound=v[2],value=v[3],eval=v[4],move=v[5],
                           source_call=entry['call'] if entry else None,external_or_overwritten=entry is None))
  elif k==33:iterations.append(v)
  elif k in [40,41]:
   if k==40:need(v[2]>0 and v[3]>=v[2],'Invalid chance probability')
   chance_count+=1
   active=frames.get(e['id']);parent=frames.get(active['parent']) if active else None
   if parent and parent['state'] is not None:
    chance_by_call[e['id']].append(dict(kind=k,values=v,
      expected_score=struct.unpack('<d',payload)[0] if len(payload)==8 else None,
      coefficients=list(struct.unpack('<5d',payload)) if len(payload)==40 else None))
  elif k in [50,51,52]:extras.append(dict(kind=k,values=v,payload_hex=payload.hex()))
  elif k==54:
   need(len(payload)==v[0]*4,'Root legal move vector malformed')
   root_legal=list(struct.unpack('<'+'I'*v[0],payload));need(len(set(root_legal))==len(root_legal),'Duplicate root geometry moves')
  elif k==90:
   need(not stack and not moves and state==original,'Final state/call stack differs')
   need(v[5]==raw_events-1,'Event count/footer differs')
   footer=dict(best=v[0],score=v[1],completed_depth=v[2],elapsed_ms=v[3],stop_flag=bool(v[4]),nodes=e['nodes'],pv=list(struct.unpack('<'+'I'*(len(payload)//4),payload)))
 need(footer is not None and root_history is not None,'Missing completed footer/history')
 # Return-site map provides exact source context; no heuristic bound is promoted
 # to a proof. An explicit null ancestor is excluded even when evals look normal.
 sites_map={r['line']:r for r in read(HERE/'return_sites.json')}
 if collect_samples and root_no_progress is not None:
  need(params.get('TraceSourceIdentity')==build['source_identity'],'Trace source identity differs from selected exporter build')
  groups=list(estimates.items())
  roots=[item for item in groups if any(frames[i]['parent']==0 for i in item[1])]
  internal=[item for item in groups if not any(frames[i]['parent']==0 for i in item[1])]
  # Give genuine opponent-response decision contexts priority within a bounded
  # root sample budget; all raw events remain available regardless of sampling.
  def priority(item):
   eligible=[frames[i] for i in item[1] if frames[i]['bound']==3 and abs(frames[i]['score'])<8000]
   frame=max(eligible,key=lambda f:(f['actual_depth'],f['id'])) if eligible else frames[item[1][-1]]
   response=frame['mode']==1 and frame['side']!=original['side'] and frame['depth']>=1
   return (not response,hashlib.sha256(repr(item[0]).encode()).hexdigest())
  internal.sort(key=priority)
  for key,ids in roots+internal[:max_internal]:
   eligible=[frames[i] for i in ids if frames[i]['bound']==3 and abs(frames[i]['score'])<8000 and frames[i]['state'] is not None]
   if not eligible:continue
   frame=max(eligible,key=lambda f:(f['actual_depth'],f['id']))
   candidates={}
   for cid in frame['children']:
    child=frames[cid]
    if child['mode']!=3 or child.get('aborted',True) or not child['edge']:continue
    move=child['edge']&0x3fff
    # Keep the actual window/reduction status of every candidate. The final
    # result for the action replaces its earlier probes; N is never a policy.
    candidates[move]=dict(move=move,action=action(move,frame['side']),score=child['score'],
       nominal_bound=child['bound'],depth=child['actual_depth'],call=cid,nodes_cost=child['nodes'],
       full_depth=child['actual_depth']>=max(0,frame['actual_depth']-1),proof_verified=False,
       chance_trace=chance_by_call.get(cid,[]),reveal_supervision=reveal_targets(chance_by_call.get(cid,[])))
   values=list(candidates.values())
   # Completed value-only/quiet leaves remain useful teacher examples even
   # when no candidate gets an exact estimate. Their policy/Q masks stay off.
   for x in values:x['value_mask']=bool(x['nominal_bound']==3 and x['full_depth'] and abs(x['score'])<8000)
   for candidate in values:
    branch=frames[candidate['call']];evidence=[]
    for continuation_id in branch['children']:
     continuation=frames[continuation_id]
     if continuation['mode'] not in [1,2] or continuation.get('aborted',True):continue
     replies=[]
     for reply_id in continuation['children']:
      reply=frames[reply_id]
      if reply['mode']==3 and not reply.get('aborted',True):
       replies.append(dict(call=reply_id,move=reply['edge']&0x3fff,actor=reply['side'],score=reply['score'],
          depth=reply['actual_depth'],nominal_bound=reply['bound']))
     evidence.append(dict(continuation_call=continuation_id,actor=continuation['side'],
        outcome_context_call=continuation['id'],score=continuation['score'],replies=replies,
        standalone_actor_sample_approved=False))
    candidate['response_evidence']=evidence
   masks=[x for x in values if x['value_mask']]
   best=max(masks,key=lambda x:x['score']) if masks else None
   pairs=[]
   for a in masks:
    for b in masks:
     if a['score']-b['score']>=100:pairs.append([a['action'],b['action'],a['score']-b['score']])
   npg=frame['no_progress'];need(npg is not None,'Missing known observation counter')
   encoded=feature_hex(frame['state'],npg)
   sample=dict(schema='abj_branch_teacher_tactics_v3',input_profile='abj_v3_legacy120_capture_or_reveal_clock',
     features_hex=encoded,observation_sha256=hashlib.sha256(bytes.fromhex(encoded)).hexdigest(),
     root_observer=original['side'],side=frame['side'],root_or_public_internal='root' if not frame['parent'] else 'observer_verified_internal',
     observer_view_verified=frame['observer_verified'],
     hypothetical_game=False,
     observer_verification='dual_actual_root_ledgers_then_public_branch_updates; unknown_private_capture_recipient_masked',
     strong_response=bool(frame['parent'] and frame['mode']==1 and frame['side']!=original['side'] and best is not None),
     reveal_successor=bool(frame['parent'] and frame['incoming_reveal']),
     search_correction=correction_targets(frame,[frames[i] for i in ids]),
     search_mode='decision' if frame['mode']==1 else 'quiescence_capture_evasion',qply=frame['qply'],
     search_window=[frame['alpha'],frame['beta']],
     full_context_sha256=hashlib.sha256((json.dumps(root_history,sort_keys=True)+repr(key)).encode()).hexdigest(),source_call=frame['id'],
     teacher_score=frame['score'],teacher_depth=frame['actual_depth'],nominal_bound=frame['bound'],
     return_site=frame['site'],return_context=sites_map.get(frame['site']),
     static_scores=frame['evals'],candidates=values,pairs=pairs,
     evaluation_trajectory=[dict(call=frames[i]['id'],depth=frames[i]['actual_depth'],score=frames[i]['score'],
        nominal_bound=frames[i]['bound'],nodes_cost=frames[i]['nodes'],return_site=frames[i]['site']) for i in ids],
     quiescence_at_same_context=[dict(call=frames[i]['id'],score=frames[i]['score'],nominal_bound=frames[i]['bound'])
        for i in estimates.get(key[:-1]+(2,),[]) if frame['mode']==1],
     policy_kind='candidate_set_relative_only',policy_mask=[x['action'] for x in masks],
     policy_temperature_cp=100.0,policy_probabilities=[],main_policy_approved=False,
     proof_verified=False,confidence_calibrated=False,terminal_outcome_mask=False,
     nominal_constraints=[dict(action=c['action'],score=c['score'],bound=c['nominal_bound'],enabled_for_loss=False)
       for c in values if c['nominal_bound'] in [1,2]],
     trace_exporter_source_identity=build['source_identity'],
     native_chase_rule=root_history['chase_rule'],native_natural_limit=root_history['natural_limit'],
     root_history_sha256=hashlib.sha256(json.dumps(root_history,sort_keys=True).encode()).hexdigest(),**context)
   sample.setdefault('teacher_engine_sha256',None);sample.setdefault('teacher_weights_sha256',None)
   if len(masks)>=2:
    s=np.asarray([x['score'] for x in masks],dtype='f8')/100;s=np.exp(s-s.max());s/=s.sum();sample['policy_probabilities']=s.tolist()
   if best:sample['teacher_best_supported_action']=best['action']
   samples.append(sample)
  # Uniform per-root weight prevents dense/expensive trees dominating the loss.
  internal_count=sum(s['root_or_public_internal']!='root' for s in samples)
  for sample in samples:sample['root_normalized_weight']=1. if sample['root_or_public_internal']=='root' else 1/max(1,internal_count)
 result=dict(schema='abj_trace_summary_v1',trace_sha256=sha(path),root_fen=root,root_history=root_history,parameters=params,
  root_observer=original['side'],all_public_root=safe_root,root_legal_moves_before_native_chase_filter=root_legal,
  root_sky_history=sky_history,events=raw_events,event_counts=dict(counts),calls=len(frames),
  internal_training_row_cap=max_internal,raw_trace_sampling=False,
  deepest_ply=max((f['ply'] for f in frames.values()),default=0),search_end=footer,node_budget=node_budget,
  complete_trace=True,all_calls_closed=True,all_branches_restored=True,
  admitted_samples=len(samples),internal_admission='verified_actual_actor_ledger; private_unknown_recipient_or_hypothetical_game_masked',
  internal_rows=sum(x['root_or_public_internal']!='root' for x in samples),
  observer_rejected_calls=dict(ledger_rejections),strong_response_rows=sum(x['strong_response'] for x in samples),
  correction_labels=sum(sum(x['search_correction']['mask']) for x in samples),
  reveal_condition_labels=sum(sum(c['reveal_supervision']['mask']) for x in samples for c in x['candidates']),
  reveal_complete_means=sum(c['reveal_supervision']['mean_mask'] for x in samples for c in x['candidates']),
  actual_candidate_estimates=sum(len(x['candidates']) for x in samples),actual_value_masks=sum(sum(c['value_mask'] for c in x['candidates']) for x in samples),
  ranking_pairs=sum(len(x['pairs']) for x in samples),root_extras=extras,return_sites=sites,
  TT_hits=len(tt_sources),TT_external_or_overwritten=sum(x['external_or_overwritten'] for x in tt_sources),
  chance_records=chance_count,model_identity_requires_external_manifest=True,samples=samples)
 return result


def main():
 p=argparse.ArgumentParser();p.add_argument('trace',type=Path);p.add_argument('--output',type=Path);p.add_argument('--root-no-progress',type=int)
 p.add_argument('--compress',action='store_true');a=p.parse_args()
 path=a.trace
 if a.compress:path,receipt=compress(path);save(path.with_name(path.name+'.compression.json'),receipt)
 result=decode(path,root_no_progress=a.root_no_progress)
 if a.output:save(a.output,result)
 print(json.dumps({k:v for k,v in result.items() if k not in ['samples','root_extras','root_history','parameters','return_sites']},ensure_ascii=False))


if __name__=='__main__':main()
