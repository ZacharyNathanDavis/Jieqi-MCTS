"""Pinned CPU cloud production with transactional full-trace shards and resume."""
import argparse
from datetime import datetime, timezone
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time
import uuid

from collect import validate_identity
from runtime_support import host, lock_file, read, reserve_seeds, save
from trace_data import HERE, sha


def now():return datetime.now(timezone.utc).isoformat()

def resolve(value):
 if value:return Path(value).expanduser().resolve()
 pointer=HERE/'runtime/current_run.json'
 if pointer.exists():return Path(read(pointer)['run'])
 for directory in ['/root/autodl-tmp','/localdisk-tmp','/data/default']:
  if Path(directory).is_dir():return Path(directory)/'abj_fulltrace_h128'
 return HERE/'data/abj_fulltrace_h128'

def alive(pid):
 if not pid or pid<1:return False
 if os.name=='nt':
  try:
   import psutil
   return any('control.py' in a for a in psutil.Process(pid).cmdline())
  except Exception:return False
 try:
  data=Path(f'/proc/{pid}/cmdline').read_bytes()
  return b'control.py' in data and b'_serve' in data
 except OSError:return False

def unfinished_children(run):
 """Refuse recovery while orphan collector/engine processes still use files."""
 state=read(run/'status.json') if (run/'status.json').exists() else {}
 ids=[]
 if state.get('active',{}).get('pid'):ids.append(state['active']['pid'])
 for path in (run/'_pending').glob('shard_*/status.json'):
  ids.extend(read(path).get('worker_pids',[]))
 live=[]
 for pid in set(ids):
  try:
   if os.name=='nt':
    import psutil
    args=' '.join(psutil.Process(pid).cmdline())
   else:args=Path(f'/proc/{pid}/cmdline').read_bytes().decode(errors='replace')
   if 'collect.py' in args or 'abj-trace' in args:live.append(pid)
  except (OSError,ProcessLookupError):pass
  except Exception:
   if os.name!='nt':raise
 return live

def receipts(run,config,verify=True):
 result=[];seeds=set()
 for path in sorted((run/'shards').glob('shard_*.json')):
  entry=read(path)
  if entry['run_id']!=config['run_id'] or entry['index']!=len(result):raise ValueError('Foreign/noncontiguous shard')
  folder=run/entry['collection']
  manifest=read(folder/'manifest.json');plan=read(folder/'plan.json')
  if manifest['state']!='COMPLETE' or sha(folder/'manifest.json')!=entry['manifest_sha256'] or sha(folder/'plan.json')!=manifest['plan_sha256']:
   raise ValueError('Committed shard identity changed')
  if plan['nodes']!=config['nodes'] or plan['hash_mb']!=config['hash_mb'] or plan['random_plies']!=0:
   raise ValueError('Committed production budget differs')
  actual={s for worker in plan['worker_plan'] for s in worker['actual_game_seeds']}
  if len(actual)!=manifest['games'] or actual&seeds:raise ValueError('Committed seed collision')
  seeds.update(actual)
  if verify:
   for name,proof in manifest['files'].items():
    if sha(folder/name)!=proof['compressed_sha256']:raise ValueError('Committed compressed file changed: '+name)
  dataset=folder/'dataset';dm=read(dataset/'manifest.json')
  if sha(dataset/'manifest.json')!=entry['dataset_manifest_sha256']:raise ValueError('Committed training manifest changed')
  if verify:
   for row in dm['entries']:
    if sha(dataset/row['path'])!=row['sha256']:raise ValueError('Committed training sample changed')
  result.append(entry)
 return result

def summary(config,entries):
 return dict(status='RUNNING',run_id=config['run_id'],nodes=config['nodes'],workers=config['workers'],
  hash_mb=config['hash_mb'],shard_games=config['shard_games'],max_ply=config['max_ply'],random_opening_plies=0,
  policy_topk=1,search_threads_per_game=1,worker_cpus=config['worker_cpus'],
  engine_sha256=config['engine_sha256'],weights_sha256=config['weights_sha256'],
  completed_games=sum(r['games'] for r in entries),completed_positions=sum(r['plies'] for r in entries),
  valid_terminal_games=sum(r['valid_terminal_games'] for r in entries),
  truncated_games=sum(r['truncated_games'] for r in entries),
  compressed_bytes=sum(r['compressed_bytes'] for r in entries),completed_shards=len(entries),
  supervisor_pid=os.getpid(),heartbeat_utc=now(),shards=entries,training_started=False)

def check_config(config):
 _,build=validate_identity();info=host(config['workers'])
 if build['executable_sha256']!=config['engine_sha256']:raise ValueError('Run native build changed')
 if config['worker_cpus'] and not set(config['worker_cpus'])<=set(info['allowed_cpus']):raise ValueError('Previously pinned CPUs unavailable')
 if not config['worker_cpus'] and os.name!='nt':raise ValueError('Cloud CPU binding missing')
 required=config['workers']*config['hash_mb']*4*1024**2+1024**3
 if info['available_memory_bytes'] is not None and info['available_memory_bytes']<required:
  raise ValueError(f'Available memory below four TT tables/game plus 1 GiB minimum margin: need {required/1024**3:.2f} GiB')
 return info

def serve(run):
 config=read(run/'config.json');check_config(config)
 with lock_file(run/'collector.lock',blocking=False):
  entries=receipts(run,config);state=summary(config,entries)
  save(run/'process.json',dict(pid=os.getpid(),run=str(run)))
  for pending in list((run/'_pending').glob('shard_*'))+list((run/'_pending').glob('dataset_*')):
   pending.rename(run/'excluded'/(pending.name+'_'+str(time.time_ns())))
  # A crash after renaming a completed folder but before writing its receipt
  # is not a commit. Preserve it outside the published manifest before retry.
  for folder in (run/'shards').glob('shard_*'):
   if folder.is_dir() and not folder.with_suffix('.json').exists():
    folder.rename(run/'excluded'/(folder.name+'_uncommitted_'+str(time.time_ns())))
  stopped=False
  def stop(*args):
   nonlocal stopped
   stopped=True
  signal.signal(signal.SIGTERM,stop);signal.signal(signal.SIGINT,stop)
  started=time.monotonic();deadline=time.time()+config['hours']*3600 if config.get('hours') else None
  child=None
  try:
   while not stopped and not (run/'STOP').exists() and (deadline is None or time.time()<deadline):
    remaining=config['games']-state['completed_games'] if config.get('games') else config['shard_games']
    if remaining<=0:break
    games=min(remaining,config['shard_games'])
    if shutil.disk_usage(run).free<config['reserve_gib']*1024**3:
     state['stop_reason']='DISK_RESERVE';break
    index=len(entries);pending=run/'_pending'/f'shard_{index:07d}'
    allocation=reserve_seeds(config['seed_registry'],games,config['run_id'],index)
    if allocation['producer_id']!=config['seed_producer_id']:raise ValueError('Seed registry replaced')
    save(run/'allocations'/f'{index:07d}_{allocation["input_first"]}.json',allocation)
    command=[sys.executable,'-u',str(HERE/'collect.py'),'--output',str(pending),'--games',str(games),
     '--workers',str(config['workers']),'--nodes',str(config['nodes']),'--hash-mb',str(config['hash_mb']),
     '--random-plies','0','--max-ply',str(config['max_ply']),'--extras','1','--reserve-gib',str(config['reserve_gib']),
     '--storage',config['storage'],'--audit-percent',str(config['audit_percent']),
     '--seed-input-first',str(allocation['input_first'])]
    if config['worker_cpus']:command+=['--cpu-list',','.join(map(str,config['worker_cpus']))]
    start=time.monotonic()
    with (run/'shards'/f'shard_{index:07d}.log').open('a',encoding='utf-8') as log:
     child=subprocess.Popen(command,cwd=HERE,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,
        creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
     while child.poll() is None:
      state.update(heartbeat_utc=now(),elapsed_seconds=time.monotonic()-started,
       active=dict(index=index,pid=child.pid,games=games,seconds=time.monotonic()-start,
                   input_first=allocation['input_first'],collection=str(pending)))
      save(run/'status.json',state);time.sleep(.5)
     if child.returncode:
      failure=read(pending/'status.json') if (pending/'status.json').exists() else {}
      if 'DISK_RESERVE' in failure.get('error',''):
       state['stop_reason']='DISK_RESERVE';break
      raise RuntimeError('Shard failed; unpublished data retained: '+str(pending))
    child=None
    manifest=read(pending/'manifest.json')
    if manifest['state']!='COMPLETE' or manifest['games']!=games:raise ValueError('Incomplete shard')
    published=run/'shards'/f'shard_{index:07d}'
    pending.rename(published)
    destination=published/'dataset'
    finalized=subprocess.run([sys.executable,str(HERE/'finalize_parallel.py'),str(published),str(destination),'--workers','4'],stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,encoding='utf-8')
    if finalized.returncode:raise RuntimeError('Compact finalization failed: '+finalized.stdout[-2000:])
    data_manifest=read(destination/'manifest.json')
    entry=dict(index=index,run_id=config['run_id'],collection=str(published.relative_to(run)),
     manifest_sha256=sha(published/'manifest.json'),dataset_manifest_sha256=sha(destination/'manifest.json'),training_rows=data_manifest['rows'],seed_allocation=allocation,seconds=time.monotonic()-start,
     **{k:manifest[k] for k in ['games','plies','valid_terminal_games','truncated_games','compressed_bytes']})
    save(run/'shards'/f'shard_{index:07d}.json',entry)
    entries.append(entry);state=summary(config,entries)
    save(run/'manifest.json',state);save(run/'status.json',state)
    print(f"COMMITTED games={state['completed_games']} positions={state['completed_positions']} bytes={state['compressed_bytes']}",flush=True)
   state['status']='STOPPED' if stopped or (run/'STOP').exists() or state.get('stop_reason')=='DISK_RESERVE' else 'COMPLETE'
   state.setdefault('stop_reason','USER_STOP' if state['status']=='STOPPED' else 'LIMIT_REACHED')
  except BaseException as exc:
   state.update(status='FAILED',error=repr(exc))
   raise
  finally:
   if child is not None and child.poll() is None:
    child.terminate()
    try:child.wait(timeout=30)
    except subprocess.TimeoutExpired:child.kill();child.wait()
   state.pop('active',None);state.update(heartbeat_utc=now(),elapsed_seconds=time.monotonic()-started)
   save(run/'status.json',state);save(run/'manifest.json',state)

def start(args):
 run=resolve(args.out);run.mkdir(parents=True,exist_ok=True)
 with lock_file(run/'start.lock',blocking=False):
  if (run/'process.json').exists() and alive(read(run/'process.json')['pid']):raise ValueError('Already running')
  if (run/'config.json').exists():
   config=read(run/'config.json')
   children=unfinished_children(run)
   if children:raise ValueError('Interrupted collector/engine still alive; finish/stop it before resume: '+str(children))
   for name in ['workers','nodes','hash_mb','shard_games','games','hours','reserve_gib','max_ply']:
    if getattr(args,name,None) is not None and getattr(args,name)!=config.get(name):raise ValueError('Resume configuration mismatch: '+name)
   check_config(config);receipts(run,config)
  else:
   profile=read(HERE/'profile.json')
   config={key:(getattr(args,key,None) if getattr(args,key,None) is not None else profile[key])
           for key in ['nodes','workers','hash_mb','shard_games','reserve_gib','max_ply']}
   for key in ['nodes','workers','hash_mb','shard_games','max_ply']:
    if config[key]<1:raise ValueError('Invalid '+key)
   if config['reserve_gib']<0:raise ValueError('Invalid reserve')
   if args.games is not None and args.games<1:raise ValueError('Invalid games')
   if args.hours is not None and args.hours<=0:raise ValueError('Invalid hours')
   info=host(config['workers']);identity,build=validate_identity()
   registry=HERE/'runtime/seed_registry';allocation=reserve_seeds(registry,0,'create',-1)
   config.update(schema='abj_cloud_fulltrace_run_v1',run_id=uuid.uuid4().hex,created=now(),
    games=args.games,hours=args.hours,random_plies=0,extras=1,storage=profile['storage'],audit_percent=profile['audit_percent'],
    worker_cpus=info['worker_cpus'],engine_sha256=build['executable_sha256'],
    weights_sha256=identity['teacher']['weights_sha256'],seed_registry=str(registry),seed_producer_id=allocation['producer_id'],
    tt_preallocated_gib=config['workers']*config['hash_mb']*4/1024)
   check_config(config)
   for name in ['shards','_pending','excluded','allocations']:(run/name).mkdir(exist_ok=True)
   save(run/'host.json',info);save(run/'config.json',config)
  (run/'STOP').unlink(missing_ok=True)
  with (run/'collector.log').open('a',encoding='utf-8') as log:
   kwargs=dict(stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,cwd=HERE)
   if os.name=='nt':kwargs['creationflags']=subprocess.CREATE_NO_WINDOW|subprocess.CREATE_NEW_PROCESS_GROUP
   else:kwargs['start_new_session']=True
   child=subprocess.Popen([sys.executable,'-u',str(HERE/'control.py'),'_serve','--out',str(run)],**kwargs)
  save(run/'process.json',dict(pid=child.pid,run=str(run)));save(HERE/'runtime/current_run.json',dict(run=str(run)))
  time.sleep(1)
  if child.poll() not in [None,0]:raise RuntimeError('Supervisor exited; see collector.log')
  print(dict(state='STARTED' if child.poll() is None else 'COMPLETE',pid=child.pid,out=str(run),workers=config['workers'],nodes=config['nodes'],hash_mb=config['hash_mb'],worker_cpus=config['worker_cpus']))

def smoke():
 # Finite complete-game smoke for the target machine before background launch.
 import tempfile
 from types import SimpleNamespace
 from collect import produce
 folder=HERE/'smoke'/str(time.time_ns());folder.parent.mkdir(exist_ok=True)
 produce(SimpleNamespace(output=folder,games=2,workers=2,nodes=10000,max_ply=400,random_plies=0,extras=1,
  trace_max_bytes=0,seed=202612010128,hash_mb=128,cpu_list=None,seed_input_first=None,reserve_gib=0))
 m=read(folder/'manifest.json')
 if m['valid_terminal_games']!=2:raise ValueError('Target-machine smoke did not reach complete terminals')
 from finalize_parallel import finalize
 finalize(folder,folder/'dataset',workers=2)
 save(HERE/'smoke_verified.json',dict(status='PASS',collection=str(folder),manifest_sha256=sha(folder/'manifest.json'),dataset_manifest_sha256=sha(folder/'dataset/manifest.json')))

def main():
 parser=argparse.ArgumentParser()
 parser.add_argument('command',choices=['start','status','stop','verify','_serve','smoke'])
 parser.add_argument('--out',type=Path)
 for name in ['workers','nodes','hash-mb','shard-games','games','max-ply']:parser.add_argument('--'+name,type=int)
 parser.add_argument('--hours',type=float);parser.add_argument('--reserve-gib',type=float)
 args=parser.parse_args()
 if args.command=='start':start(args)
 elif args.command=='_serve':serve(resolve(args.out))
 elif args.command=='smoke':smoke()
 else:
  run=resolve(args.out)
  if args.command=='stop':
   (run/'STOP').write_text(now(),encoding='utf-8');print('Stop requested; finish and verify current shard, then exit.')
  elif args.command=='verify':
   config=read(run/'config.json');entries=receipts(run,config)
   print(dict(status='PASS',games=sum(e['games'] for e in entries),shards=len(entries)))
  else:
   state=read(run/'status.json');state.pop('shards',None);state['process_alive']=alive(state.get('supervisor_pid'))
   if state['status']=='RUNNING' and not state['process_alive']:state['observed_state']='INTERRUPTED_RESTART_WITH_START'
   print(__import__('json').dumps(state,ensure_ascii=False,indent=2))

if __name__=='__main__':main()
