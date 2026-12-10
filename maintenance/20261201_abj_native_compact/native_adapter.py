"""Native event reduction with unchanged Python selected-row materialization."""
from collections import defaultdict
from pathlib import Path
import hashlib,json,subprocess,tempfile,time,os
import numpy as np
import zstandard as zstd
import trace_data as reference
from trace_data import HERE,ROOT,read,sha,need,feature_hex,action
from targets import correction_targets,reveal_targets

def tuples(x):return tuple(tuples(v) if isinstance(v,list) else v for v in x)

class Estimates(dict):
 def __init__(self,*args,selected=(),**kwargs):super().__init__(*args,**kwargs);self.selected=selected
 def items(self):return [(k,self[k]) for k in self.selected]

def materialize(raw,path,context=None):
 # Reuse only the original row construction, after its event loop. This code
 # handles at most 65 selected contexts; no per-event Python state copies.
 text=(HERE/'trace_data.py').read_text(encoding='utf-8')
 start=text.index(' sites_map={');end=text.index('\n return result',start)
 source='def selected_rows():\n'+text[start:end+len('\n return result')]+'\n'
 frames={int(k):v for k,v in raw['frames'].items()};entries={};selected=[]
 for group in raw['groups']:
  key=tuples(group['key']);entries[key]=group['ids']
  if not group.get('provenance_only',False):selected.append(key)
 estimates=Estimates(entries,selected=selected)
 counts=raw['event_counts'];original=raw['original'];safe_root=not any(p and p&15==8 for p in original['board'])
 env=dict(globals(),frames=frames,estimates=estimates,collect_samples=True,root_no_progress=0,
  params=raw['parameters'],build=dict(source_identity=raw['parameters']['TraceSourceIdentity']),original=original,safe_root=safe_root,
  root_history=raw['root_history'],sky_history=raw['root_sky_history'],root=raw['root_fen'],footer=raw['search_end'],root_legal=raw['root_legal'],
  raw_events=raw['events'],counts=counts,node_budget=raw['node_budget'],max_internal=raw['internal_training_row_cap'],
  samples=[],context=context or {},chance_by_call={int(k):v for k,v in raw['chance_by_call'].items()},
  ledger_rejections=raw['observer_rejected_calls'],extras=raw['root_extras'],sites=raw['return_sites'],tt_sources=[],
  chance_count=counts.get('chance',0)+counts.get('chance_value',0),path=Path(path))
 exec(compile(source,'<original_selected_row_materialization>','exec'),env)
 result=env['selected_rows']();result['calls']=raw['calls'];return result

def reduce(path,*,root_no_progress=0,root_views=None,max_internal=64,context=None,raw_output=None):
 path=Path(path);exe=HERE/'build'/('reduce_trace.exe' if os.name=='nt' else 'reduce_trace')
 with tempfile.TemporaryDirectory(prefix='abj_reduce_') as directory:
  folder=Path(directory);ctx=folder/'context.json';out=folder/'raw.json'
  ctx.write_text(json.dumps(dict(root_no_progress=root_no_progress,root_views=root_views,max_internal=max_internal)),encoding='utf-8')
  with (folder/'stderr.txt').open('wb') as err:
   proc=subprocess.Popen([str(exe),str(ctx),str(out)],stdin=subprocess.PIPE,stderr=err)
   try:
    with path.open('rb') as stream:
     if path.suffix=='.zst':zstd.ZstdDecompressor().copy_stream(stream,proc.stdin)
     else:__import__('shutil').copyfileobj(stream,proc.stdin)
    proc.stdin.close();rc=proc.wait(timeout=60)
   except BaseException:
    proc.kill();proc.wait();raise
  if rc:raise ValueError((folder/'stderr.txt').read_text(encoding='utf-8'))
  raw=read(out)
  raw['native_timing_text']=(folder/'stderr.txt').read_text(encoding='utf-8')
  if raw_output is not None:Path(raw_output).write_text(json.dumps(raw),encoding='utf-8')
  return materialize(raw,path,context)

def compact_decode(path,*,root_no_progress=0,root_views=None,max_internal=64,context=None,**kwargs):
 path=Path(path)
 if '.jqc' not in path.name:return reduce(path,root_no_progress=root_no_progress,root_views=root_views,max_internal=max_internal,context=context)
 with path.open('rb') as f:
  if path.suffix=='.zst':
   with zstd.ZstdDecompressor().stream_reader(f) as stream:raw=json.loads(stream.read())
  else:raw=json.load(f)
 need(raw['schema']=='abj_native_reduction_v1' and raw['complete_trace'],'Incomplete compact root')
 need(raw['internal_training_row_cap']==max_internal,'Compact root sampling cap differs')
 if root_views is not None:need(raw['original']==root_views[raw['original']['side']] and raw['actual_root_views']==root_views,'Compact actor/private ledger differs')
 need(raw['root_no_progress']==root_no_progress,'Compact actual progress clock differs')
 need(raw['parameters']['TraceSourceIdentity']==read(HERE/'build.json')['source_identity'],'Compact build identity differs')
 return materialize(raw,path,context)
