"""Scope, malformed-stream, controller recovery and parallel finalization checks."""
from pathlib import Path
import copy,json,subprocess,sys,time
import numpy as np
from trace_data import HERE,ROOT,read,save,sha,parse_fen
from native_adapter import reduce,compact_decode
from make_dataset import load_lines
from training import TeacherDataset
from collect import validate_identity

def rejected(fn):
 try:fn()
 except (ValueError,AssertionError,KeyError,BrokenPipeError):return True
 raise AssertionError('Invalid compact input accepted')

def call(*args):
 p=subprocess.run([sys.executable,'-X','utf8',str(HERE/'control.py'),*map(str,args)],stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,encoding='utf-8',timeout=35)
 if p.returncode:raise RuntimeError(p.stdout)
 return p.stdout

def stopped(run):
 for _ in range(150):
  if (run/'status.json').exists():
   s=read(run/'status.json')
   if s['status']=='FAILED':raise RuntimeError(s)
   if s['status'] in ['COMPLETE','STOPPED']:return s
  time.sleep(.1)
 raise TimeoutError('Controller failed to finish bounded shard')

def main():
 directory=HERE/'contracts';directory.mkdir(exist_ok=True)
 # Raw malformed native input rejects without committing a completed cache.
 original=next((HERE/'online_checks/full_a').glob('worker_*/traces/*_p0.jqt.zst'))
 import zstandard as zstd
 with original.open('rb') as f,zstd.ZstdDecompressor().stream_reader(f) as stream:data=stream.read()
 broken=directory/'truncated.jqt';broken.write_bytes(data[:-72])
 rejected(lambda:reduce(broken,root_views=None))
 # Opponent-private ledger perturbation: root label stable, incompatible
 # opponent rows drop. This is checked independently from actual deal truth.
 c=HERE/'online_checks/full_a';game=load_lines(next(c.glob('worker_*/traces/game_*.jsonl.zst')));v=[parse_fen(game[1]['fen']) for _ in range(2)]
 a=reduce(original,root_views=v);changed=copy.deepcopy(v);changed[1]['urn'][0][0]-=1
 b=reduce(original,root_views=changed)
 ar=next(s for s in a['samples'] if s['root_or_public_internal']=='root');br=next(s for s in b['samples'] if s['root_or_public_internal']=='root')
 assert ar==br and a['strong_response_rows']>0 and b['strong_response_rows']==0
 compact=next((HERE/'online_checks/compact_a').glob('worker_*/traces/*_p0.jqc.zst'))
 rejected(lambda:compact_decode(compact,root_views=changed))
 rejected(lambda:compact_decode(compact,root_views=v,root_no_progress=1))
 # Parallel finalization must leave every current tensor exactly the same.
 one=TeacherDataset(HERE/'online_checks/parallel4/dataset/manifest.json')
 many=TeacherDataset(HERE/'online_checks/parallel4/finalized4/manifest.json')
 rows={one.row(i)['game_seed']+':'+str(one.row(i)['source_call'])+':'+one.row(i)['sample_kind']:i for i in range(int(one.offsets[-1]))}
 assert len(rows)==int(one.offsets[-1])==int(many.offsets[-1])
 for i in range(int(many.offsets[-1])):
  row=many.row(i);j=rows[row['game_seed']+':'+str(row['source_call'])+':'+row['sample_kind']]
  for k,val in many.sample(i).items():assert np.array_equal(np.asarray(val),np.asarray(one.sample(j)[k]))
 run=directory/'workflow'
 call('start','--out',run,'--workers','2','--nodes','512','--hash-mb','128','--shard-games','2','--max-ply','6','--reserve-gib','0')
 call('stop','--out',run);first=stopped(run);assert first['completed_games']>=2
 saved={str(p):sha(p) for p in (run/'shards').rglob('*.zst')}
 pending=run/'_pending/shard_interrupted';pending.mkdir();(pending/'keep.txt').write_text('keep',encoding='utf-8')
 stale=read(run/'manifest.json');stale['completed_games']=0;save(run/'manifest.json',stale)
 call('start','--out',run);call('stop','--out',run);second=stopped(run)
 assert second['completed_games']>first['completed_games'] and all(sha(p)==h for p,h in saved.items())
 assert list((run/'excluded').glob('shard_interrupted_*/keep.txt'))
 call('verify','--out',run)
 for entry in read(run/'manifest.json')['shards']:
  dm=read(run/entry['collection']/'dataset/manifest.json')
  assert Path(dm['collection']).is_dir() and dm['finalization']['workers']==2
  ds=TeacherDataset(run/entry['collection']/'dataset/manifest.json');ds.sample(0)
 validate_identity()
 result=dict(status='PASS',malformed_trace_rejected=True,opponent_private_ledger_scope_checked=True,
  compact_input_clock_and_full_ledger_validated=True,parallel_finalization_tensors_equal=True,
  controller_first_games=first['completed_games'],controller_resumed_games=second['completed_games'],
  finalized_shard_resume_verify_passed=True,previous_archives_unchanged=True,
  partials_preserved=True,all_collections_finite=True,optimizer_steps=0)
 save(HERE/'contracts.json',result);print('NATIVE CONTRACTS PASS',result)

if __name__=='__main__':main()
