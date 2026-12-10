"""Convert complete ABJ trajectories and traces into observer-only examples."""
import argparse,copy,hashlib,json,struct
from pathlib import Path
import numpy as np
import zstandard as zstd
from tactical_targets import tactical_targets,counters
from native_adapter import compact_decode as decode
from trace_data import HERE,ROOT,read,save,sha,parse_fen,feature_hex,action,need
from root_label_sources import DATASET as DATASET_V4,ROW as ROW_V4,HEADER as HEADER_V4,root_target,short_targets,apply_root

def load_lines(path):
 with Path(path).open('rb') as f,zstd.ZstdDecompressor().stream_reader(f) as stream:
  return [json.loads(s) for s in stream.read().decode('utf-8').splitlines()]
def write_lines(path,rows):
 path=Path(path);tmp=path.with_name(path.name+'.tmp')
 with tmp.open('wb') as f,zstd.ZstdCompressor(level=3,write_checksum=True).stream_writer(f) as stream:
  for row in rows:stream.write((json.dumps(row,ensure_ascii=False,allow_nan=False,separators=(',',':'))+'\n').encode())
 tmp.replace(path)

def advance(view,event,private):
 state=copy.deepcopy(view);m=event['move'];a=m&127;b=(m>>7)&127;piece=state['board'][a];victim=state['board'][b];side=state['side']
 need(piece and piece>>4==side,'Actual move source/actor mismatch')
 reveal=event['reveal'];capture=event['captured_identity_for_capturer']
 if piece&15==8:
  need(2<=reveal<=7 and state['urn'][side][reveal-2]>0,'Actual reveal outside observer inventory')
  state['urn'][side][reveal-2]-=1;piece=side*16+reveal
 else:need(reveal==0,'Actual face-up reveal')
 if private and capture:
  need(victim and victim&15==8 and state['urn'][side^1][capture-2]>0,'Private captured identity not in observer inventory')
  state['urn'][side^1][capture-2]-=1
 state['board'][a]=0;state['board'][b]=piece;state['side']^=1;state['ply']+=1
 state['no_capture']=0 if victim else state['no_capture']+1
 return state,bool(victim)

def split(seed):return 'validation' if int(hashlib.sha256(seed.encode()).hexdigest(),16)%10==0 else 'train'

def verify_legacy(collection,worker_id=None):
 record=struct.Struct('<90BB12bhbBHHB')
 checked=0
 for folder in collection.glob('worker_*'):
  if worker_id is not None and folder.name!=f'worker_{worker_id:02d}':continue
  info=load_lines(folder/'data.games.jsonl.zst')
  with (folder/'data.records.bin.zst').open('rb') as f,(folder/'data.policy.bin.zst').open('rb') as q:
   with zstd.ZstdDecompressor().stream_reader(f) as stream,zstd.ZstdDecompressor().stream_reader(q) as policy:
    offset=0
    for meta in info:
     game=load_lines(folder/'traces'/f"game_{meta['game_seed']}.jsonl.zst");end=game[-1]
     selected=[r for r in game[1:-1] if not r['random']]
     need(meta['record_start']==offset and meta['records']==len(selected),'Legacy game offset differs')
     for row in selected:
      raw=stream.read(112);sidecar=policy.read(17);need(len(raw)==112 and len(sidecar)==17,'Truncated legacy export')
      values=record.unpack(raw);s=parse_fen(row['fen']);side=s['side']
      need(tuple(s['board'])==values[:90] and side==values[90] and tuple(sum(s['urn'],[]))==values[91:103],'Legacy observer differs')
      expected_result=end['result_red'] if side==0 else -end['result_red']
      need(values[103]==max(-32000,min(32000,row['score'])) and values[104]==expected_result,'Legacy score/outcome differs')
      need(values[106]==row['ply'] and values[107]==row['move'] and values[108]==s['no_capture'],'Legacy ply/move/clock differs')
      need(sidecar[0]==1 and struct.unpack_from('<Hh',sidecar,1)==(row['move'],values[103]),'Legacy policy sidecar differs')
      checked+=1
     offset+=len(selected)
    need(not stream.read(1) and not policy.read(1),'Trailing legacy records')
 return checked

def convert(collection,output,max_internal=64,worker_id=None):
 collection=Path(collection).resolve();output=Path(output).resolve();manifest=read(collection/'manifest.json');plan=read(collection/'plan.json')
 need(manifest['state']=='COMPLETE' and sha(collection/'plan.json')==manifest['plan_sha256'],'Incomplete/changed collection plan')
 build=read(HERE/'build.json');need(plan['engine_sha256']==build['executable_sha256'],'Collection exporter identity differs')
 need(not output.exists(),'Dataset output exists');output.mkdir(parents=True)
 for relative,proof in manifest['files'].items():
  if worker_id is None or Path(relative).parts[0]==f'worker_{worker_id:02d}':need(sha(collection/relative)==proof['compressed_sha256'],'Archive file hash mismatch: '+relative)
 legacy_checked=verify_legacy(collection,worker_id)
 entries=[];summary_counts={};teacher_q=0;pairs=0;internal_total=0;searches=0;all_events=0
 extra_totals=dict(strong_response_rows=0,reveal_successor_rows=0,reveal_condition_labels=0,reveal_complete_means=0,correction_labels=0,see_labels=0,see_nonzero=0,see_negative=0,dark_threat_labels=0,dark_attacked_labels=0,dark_positive_loss_labels=0,tactical_roots=0)
 for game_path in sorted(collection.glob('worker_*/traces/game_*.jsonl.zst')):
  if worker_id is not None and game_path.parent.parent.name!=f'worker_{worker_id:02d}':continue
  game=load_lines(game_path);header=game[0];end=game[-1]
  need(header['type']=='game_start' and end['type']=='game_end','Missing game boundaries')
  rows=game[1:-1];need(rows and all(r['type']=='ply' and r['ply']==i for i,r in enumerate(rows)),'Truncated/gapped actual game')
  seed=header['seed'];partition=split(seed);views=[parse_fen(rows[0]['fen']) for _ in range(2)]
  no_progress=0;features=[];states=[];traces=[];rawbytes=[]
  for i,r in enumerate(rows):
   side=i%2;expected=parse_fen(r['fen']);need(side==r['side'] and expected==views[side],'Acting observer differs from independent dual-view replay')
   features.append(feature_hex(expected,no_progress));states.append(copy.deepcopy(expected))
   if r['trace']:
    trace_path=game_path.parent/(r['trace']+'.zst')
    result=decode(trace_path,root_no_progress=no_progress,root_views=views,context=dict(game_seed=seed,split=partition,actual_ply=i,
       teacher_engine_sha256=plan['engine_sha256'],teacher_weights_sha256=plan['weights_sha256']),max_internal=max_internal)
    need(result['root_fen']==r['fen'],'Trace and actual observer root differ')
    need(result['search_end']['best']&0x3fff==r['move'] and result['search_end']['nodes']==r['nodes'],'Trace actual decision differs')
    need(result['parameters'].get('TraceSourceIdentity')==build['source_identity'],'Trace build identity differs')
    result['trace_path']=str(trace_path);traces.append(result);searches+=1;all_events+=result['events']
   else:need(r['random'],'Missing non-random search');traces.append(None)
   first,capture=advance(views[side],r,True);other,_=advance(views[side^1],r,False)
   views[side]=first;views[side^1]=other
   no_progress=0 if capture or r['reveal'] else no_progress+1
  need(views[0]==parse_fen(end['final_red_fen']) and views[1]==parse_fen(end['final_black_fen']),'Final dual observations differ')
  valid=bool(end['valid_terminal']);n=len(rows);z=np.array([1 if end['result_red']==0 else 2 if end['result_red']==(1 if i%2==0 else -1) else 0 for i in range(n)])
  short,short_mask,short_source=short_targets(rows,end['result_red'],valid)
  # Future public board is expressed in the ORIGINAL actor's orientation. Only
  # visible pieces/placeholders are used; private capture identities stay out.
  def public_cells(s,actor):
   cells=np.zeros((10,9),dtype='u1');mapping={1:5,2:0,3:1,4:3,5:4,6:2,7:6}
   for q,p in enumerate(s['board']):
    if not p:continue
    relative=int(p>>4!=actor);t=p&15;rr=9-q//9 if actor==0 else q//9
    cells[rr,q%9]=15+relative if t==8 else 1+relative*7+mapping[t]
   return cells.reshape(90).tolist()
  examples=[]
  for i,(r,t) in enumerate(zip(rows,traces)):
   roots=[x for x in (t['samples'] if t else []) if x['root_or_public_internal']=='root']
   base=max(roots,key=lambda x:x['teacher_depth']) if roots else dict(schema='abj_branch_teacher_tactics_v3',features_hex=features[i],
       candidates=[],pairs=[],policy_mask=[],policy_probabilities=[],teacher_score=None,teacher_depth=0,static_scores=[],
       nominal_constraints=[],proof_verified=False,confidence_calibrated=False,strong_response=False,reveal_successor=False,
       observer_view_verified=True,search_correction=dict(target=[0.,0.],mask=[False,False],evidence=[None,None]))
   need(base['features_hex']==features[i],'Network input differs from actual observer encoding')
   extras=t['root_extras'] if t else []
   future=[public_cells(states[i+gap],r['side']) if i+gap<n else [0]*90 for gap in [4,12]]
   row=dict(base,game_seed=seed,split=partition,actual_ply=i,side=r['side'],root_observer=r['side'],
      observation_sha256=hashlib.sha256(bytes.fromhex(features[i])).hexdigest(),sample_kind='actual_root',played_action=action(r['move'],r['side']),
      main_policy_kind='best_completed_search_choice_or_missing',main_policy_approved=bool(roots),
      outcome=int(z[i]),outcome_mask=valid,short_value=short[i],short_mask=short_mask[i],
      future_board=future,future_mask=[i+gap<n for gap in [4,12]],moves_left=float(np.log1p(n-i)),moves_left_mask=valid,
      root_normalized_weight=1.,root_extras=extras,
      input_profile='abj_v3_legacy120_capture_or_reveal_clock',
      native_no_capture=states[i]['no_capture'],native_natural_limit=header['natural_limit'],native_chase_rule=header['chase_rule'],
      actual_terminal_reason=end['reason'],trace_path=t['trace_path'] if t else None,
      trace_sha256=t['trace_sha256'] if t else None,
      teacher_engine_sha256=plan['engine_sha256'],teacher_weights_sha256=plan['weights_sha256'])
   # Final native action and completed root score have explicit independent
   # sources; old completed-frame candidates/corrections retain their context.
   target=root_target(r,features[i],sha(game_path))
   row=apply_root(row,target,short[i],short_mask[i],short_source[i])
   # No scalar-WDL fabrication: game outcome is the only WDL label.
   examples.append(row)
   if t:
    candidates=[x for x in t['samples'] if x['root_or_public_internal']!='root']
    candidates.sort(key=lambda x:(not x['strong_response'],hashlib.sha256((seed+':'+str(i)+':'+x['full_context_sha256']).encode()).hexdigest()))
    candidates=candidates[:max_internal]
    for x in candidates:
     examples.append(dict(x,schema=ROW_V4,sample_kind='observer_verified_internal',outcome=0,outcome_mask=False,
       short_value=[0.,0.],short_mask=[False,False],future_board=[[0]*90,[0]*90],future_mask=[False,False],
       moves_left=0.,moves_left_mask=False,main_policy_approved=False,
       root_normalized_weight=1/max(1,len(candidates)),native_chase_rule=header['chase_rule'],native_natural_limit=header['natural_limit'],
       teacher_engine_sha256=plan['engine_sha256'],teacher_weights_sha256=plan['weights_sha256'],trace_path=t['trace_path'],trace_sha256=t['trace_sha256']))
   if t:
    out=output/'trace_summaries'/f"g{seed}_p{i:03d}.json"
    summary={k:v for k,v in t.items() if k not in ['samples','root_sky_history']};save(out,summary)
  for x in examples:
   x['tactical_supervision']=tactical_targets(x.get('root_extras',[]),x['features_hex'],x['side'],actual_root=x['sample_kind']=='actual_root')
  for k,v in counters(examples).items():extra_totals[k]+=v
  file=output/f'game_{seed}.jsonl.zst'
  write_lines(file,[dict(type='training_game',schema=HEADER_V4,seed=seed,split=partition,
     original_game_sha256=sha(game_path),engine_sha256=plan['engine_sha256'],weights_sha256=plan['weights_sha256'],
     actual_plies=n,valid_terminal=valid,rows=len(examples)),*examples])
  for x in examples:
   teacher_q+=sum(c['value_mask'] for c in x['candidates']);pairs+=len(x['pairs']);internal_total+=x['sample_kind']!='actual_root'
   extra_totals['strong_response_rows']+=x['strong_response'];extra_totals['reveal_successor_rows']+=x['reveal_successor']
   extra_totals['correction_labels']+=sum(x['search_correction']['mask'])
   for c in x['candidates']:
    extra_totals['reveal_condition_labels']+=sum(c['reveal_supervision']['mask'])
    extra_totals['reveal_complete_means']+=c['reveal_supervision']['mean_mask']
  entries.append(dict(path=file.name,sha256=sha(file),game_seed=seed,split=partition,rows=len(examples),actual_roots=n,valid_terminal=valid))
  save(output/'progress.json',dict(games=len(entries),searches=searches,events_checked=all_events,internal_rows=internal_total))
  print('CONVERTED',seed,n,'actual roots;',len(examples)-n,'observer-verified internal rows',flush=True)
 result=dict(schema=DATASET_V4,root_label_version='abj_root_labels_v4',short_value_version='abj_short_returns_v4',collection=str(collection),collection_manifest_sha256=sha(collection/'manifest.json'),
  plan_sha256=sha(collection/'plan.json'),source_identity=build['source_identity'],entries=entries,
  games=len(entries),rows=sum(e['rows'] for e in entries),actual_roots=sum(e['actual_roots'] for e in entries),internal_rows=internal_total,
  searches_validated=searches,legacy_records_cross_checked=legacy_checked,events_validated=all_events,Q_labels=teacher_q,pair_labels=pairs,
  input_profile='abj_v3_legacy120_capture_or_reveal_clock',score_scale=430.,score_semantics='ABJ expected-score utility, not calibrated win probability',
  native_rules='ABJ2 native with explicit per-game metadata; not relabeled as project RuleSpec',
  partial_policy_semantics='candidate-relative only; actual main policy is best completed choice, not a full probability distribution',
  storage=plan.get('storage','full'),audit_percent=plan.get('audit_percent',100),data_contract_status='validated',strength_validated=False,training_started=False,
  whole_deal_split_preserved=True,hard_bound_loss_enabled=False,hidden_identity_prediction=False,inventory_prediction=False,
  added_supervision=['strong_response_policy','reveal_depth0_condition_values_and_inventory_mean','signed_deep_static_and_shallow_correction','weak_SEE_exchange','weak_dark_expected_loss'],**extra_totals)
 save(output/'manifest.json',result);return result

if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('collection',type=Path);p.add_argument('output',type=Path);p.add_argument('--max-internal-per-root',type=int,default=64);p.add_argument('--worker-id',type=int);a=p.parse_args()
 print(json.dumps(convert(a.collection,a.output,a.max_internal_per_root,a.worker_id),ensure_ascii=False))
