"""Native sink parity, real terminal targets, timing and bounded concurrency."""
from pathlib import Path
from types import SimpleNamespace
from collections import defaultdict
import copy,json,sys,time
import numpy as np
from collect import produce,validate_identity
from make_dataset import convert,load_lines
from training import TeacherDataset
from trace_data import HERE,ROOT,read,save,sha,events


def collect_case(name,*,storage,nodes=100000,plies=4,games=1,workers=1,seed=20261201032,audit=5):
 folder=HERE/'online_checks'/name
 if not (folder/'manifest.json').exists():
  start=time.perf_counter()
  produce(SimpleNamespace(output=folder,games=games,workers=workers,nodes=nodes,max_ply=plies,random_plies=0,
   extras=1,trace_max_bytes=0,seed=seed,hash_mb=128,cpu_list=None,seed_input_first=None,reserve_gib=1,storage=storage,audit_percent=audit))
  save(folder/'collection_timing.json',dict(seconds=time.perf_counter()-start,storage=storage,nodes=nodes,workers=workers,audit=audit))
 dataset=folder/'dataset'
 if not (dataset/'manifest.json').exists():
  start=time.perf_counter();convert(folder,dataset);save(folder/'finalize_timing.json',dict(seconds=time.perf_counter()-start))
 return folder,dataset


def compare(a,b):
 da,db=TeacherDataset(a),TeacherDataset(b)
 assert len(da.entries)==len(db.entries) and da.offsets.tolist()==db.offsets.tolist()
 assert [e['game_seed'] for e in da.entries]==[e['game_seed'] for e in db.entries]
 for i in range(int(da.offsets[-1])):
  for mirrored in [False,True]:
   first,second=da.sample(i,mirrored),db.sample(i,mirrored)
   assert first.keys()==second.keys()
   for key in first:
    if not np.array_equal(np.asarray(first[key]),np.asarray(second[key])):raise AssertionError(f'Training tensor differs row{i} {key}')
 # Search statistics and every real observed move/reveal/private capture.
 for ea,eb in zip(da.entries,db.entries):
  aa=load_lines(Path(ea['path']))[1:];bb=load_lines(Path(eb['path']))[1:]
  for r,s in zip(aa,bb):
   for key in ['features_hex','teacher_score','source_call','search_correction','tactical_supervision','strong_response',
     'outcome_mask','future_mask','moves_left_mask','root_normalized_weight']:
    assert r.get(key)==s.get(key),(key,r.get('source_call'),s.get('source_call'))
 return dict(rows=int(da.offsets[-1]),all_training_tensors_bitwise_equal=True,mirrors_equal=True)


def paths(folder):
 return {p.name:p for p in folder.glob('worker_*/traces/*') if p.name.startswith('game_')}


def main():
 (HERE/'online_checks').mkdir(exist_ok=True)
 measured=[]
 # Alternate modes across repeated fixed-node runs, keeping initialization
 # and one complete end-to-end finalization in the measurement.
 for name,storage,audit in [('full_a','full',100),('compact_a','compact',5),('compact_b','compact',5),('full_b','full',100),('compact_noaudit','compact',0)]:
  folder,dataset=collect_case(name,storage=storage,audit=audit)
  m=read(folder/'manifest.json');dm=read(dataset/'manifest.json')
  measured.append(dict(name=name,storage=storage,audit_percent=audit,
   collection_seconds=read(folder/'collection_timing.json')['seconds'],finalize_seconds=read(folder/'finalize_timing.json')['seconds'],
   archive_bytes=m['compressed_bytes'],training_bytes=sum((dataset/e['path']).stat().st_size for e in dm['entries']),
   raw_written_bytes=m['raw_bytes'],plies=m['plies'],rows=dm['rows']))
  if name!='full_a':compare(HERE/'online_checks/full_a/dataset/manifest.json',dataset/'manifest.json')
  # Actual old-format byte streams must be identical to full mode, despite
  # different timing, source signatures and retained trace filenames.
  if name!='full_a':
   for filename in ['data.records.bin.zst','data.policy.bin.zst','data.games.jsonl.zst']:
    from make_dataset import load_lines
    import zstandard as zstd
    def raw(path):
     with path.open('rb') as f,zstd.ZstdDecompressor().stream_reader(f) as stream:return stream.read()
    assert raw(folder/'worker_00'/filename)==raw(HERE/'online_checks/full_a/worker_00'/filename)
  print('MODE PASS',name,measured[-1],flush=True)
 # Full real terminal games exercise WDL, future public board and remaining
 # moves; previous 4-ply trials alone cannot verify these targets.
 full,fd=collect_case('terminal_full',storage='full',nodes=1024,plies=240,games=2,seed=202612011010,audit=100)
 compact,cd=collect_case('terminal_compact',storage='compact',nodes=1024,plies=240,games=2,seed=202612011010,audit=5)
 fm,cm=read(full/'manifest.json'),read(compact/'manifest.json')
 assert fm['valid_terminal_games']==cm['valid_terminal_games']==2
 terminal=compare(fd/'manifest.json',cd/'manifest.json')
 # Compare audit trace event stream (elapsed footer milliseconds excepted)
 # against full stream for every sampled root; they are the exact same sink.
 checked=0
 for p in compact.glob('worker_*/traces/*.audit.jqt.zst'):
  expected=full/p.relative_to(compact).with_name(p.name.replace('.jqc.audit.jqt.zst','.jqt.zst'))
  for a,b in zip(events(expected),events(p)):
   if a['kind']==90:a['v'][3]=b['v'][3]=0
   assert a==b
  checked+=1
 assert checked>0
 # Four independent games only, limited to four plies to check bounded
 # throughput and released native resources; never launch 8/12/32 locally.
 concurrent,concurrent_data=collect_case('parallel4',storage='compact',nodes=100000,plies=4,games=4,workers=4,seed=202612011011,audit=5)
 assert read(concurrent/'manifest.json')['games']==4
 validate_identity()
 result=dict(status='PASS',measured_modes=measured,terminal=terminal,complete_terminal_games=2,
  audit_roots_full_event_parity=checked,all_compared_training_targets_bitwise_equal=True,
  old_binary_record_sidecar_game_metadata_byte_equal=True,max_local_game_concurrency=4,
  parallel4_collection_seconds=read(concurrent/'collection_timing.json')['seconds'],parallel4_finalize_seconds=read(concurrent/'finalize_timing.json')['seconds'],
  production_started=False,training_started=False,linux_execution_verified=False)
 save(HERE/'online_validation.json',result);print('ONLINE VALIDATION PASS',flush=True)

if __name__=='__main__':main()
