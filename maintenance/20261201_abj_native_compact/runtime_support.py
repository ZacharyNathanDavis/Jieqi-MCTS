"""Persistent seed ranges and topology selection, adapted from old CPU package."""
from contextlib import contextmanager
from pathlib import Path
import json,os,secrets,time

MASK=2**64-1
MULTIPLIER=0x100000001B3

def read(path):return json.loads(Path(path).read_text(encoding='utf-8'))

def save(path,data):
 path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
 tmp=path.with_name(path.name+f'.{os.getpid()}.tmp')
 with tmp.open('w',encoding='utf-8',newline='\n') as f:
  json.dump(data,f,ensure_ascii=False,indent=2,allow_nan=False);f.write('\n');f.flush();os.fsync(f.fileno())
 for attempt in range(20):
  try:os.replace(tmp,path);break
  except PermissionError:
   if attempt==19:raise
   time.sleep(.02)
 if os.name!='nt':
  fd=os.open(path.parent,os.O_RDONLY)
  try:os.fsync(fd)
  finally:os.close(fd)

@contextmanager
def lock_file(path,blocking=True):
 path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
 with path.open('a+b') as f:
  if os.name=='nt':
   import msvcrt
   if f.tell()==0:f.write(b'0');f.flush()
   f.seek(0)
   if blocking:
    while True:
     try:msvcrt.locking(f.fileno(),msvcrt.LK_NBLCK,1);break
     except OSError:time.sleep(.02)
   else:msvcrt.locking(f.fileno(),msvcrt.LK_NBLCK,1)
   try:yield
   finally:f.seek(0);msvcrt.locking(f.fileno(),msvcrt.LK_UNLCK,1)
  else:
   import fcntl
   fcntl.flock(f,fcntl.LOCK_EX|(0 if blocking else fcntl.LOCK_NB))
   try:yield
   finally:fcntl.flock(f,fcntl.LOCK_UN)

def reserve_seeds(registry,games,run_id,index):
 registry=Path(registry)
 with lock_file(registry/'lock'):
  path=registry/'ledger.json'
  ledger=read(path) if path.exists() else dict(producer_id=secrets.token_hex(16),next_input=secrets.randbits(63))
  first=ledger['next_input']
  if games<0 or first+games>2**64:raise ValueError('Seed input range exhausted')
  ledger['next_input']+=games;save(path,ledger)
  allocation=dict(producer_id=ledger['producer_id'],input_first=first,games=games,run_id=run_id,shard=index)
  if games:
   with (registry/'allocations.jsonl').open('a',encoding='utf-8') as log:
    log.write(json.dumps(allocation)+'\n');log.flush();os.fsync(log.fileno())
  return allocation

def quota():
 limits=[]
 try:
  q,p=Path('/sys/fs/cgroup/cpu.max').read_text().split()
  if q!='max':limits.append(int(q)/int(p))
 except (OSError,ValueError):pass
 try:
  q=int(Path('/sys/fs/cgroup/cpu/cpu.cfs_quota_us').read_text());p=int(Path('/sys/fs/cgroup/cpu/cpu.cfs_period_us').read_text())
  if q>0:limits.append(q/p)
 except (OSError,ValueError):pass
 return min(limits) if limits else None

def topology(allowed,base=Path('/sys/devices/system/cpu')):
 rows=[]
 for cpu in allowed:
  p=base/f'cpu{cpu}'/'topology'
  def field(name,default):
   try:return int((p/name).read_text())
   except (OSError,ValueError):return default
  rows.append(dict(cpu=cpu,package=field('physical_package_id',0),core=field('core_id',cpu)))
 return rows

def choose_cpus(rows,count):
 first=[];siblings=[];seen=set()
 for row in sorted(rows,key=lambda r:(r['package'],r['core'],r['cpu'])):
  key=(row['package'],row['core'])
  if key in seen:siblings.append(row)
  else:first.append(row);seen.add(key)
 selected=[r['cpu'] for r in (first+siblings)[:count]]
 if len(selected)!=count:raise ValueError('Not enough distinct allowed CPUs')
 return selected

def host(workers):
 allowed=sorted(os.sched_getaffinity(0)) if hasattr(os,'sched_getaffinity') else list(range(os.cpu_count() or 1))
 limit=4 if os.name=='nt' else len(allowed);cpu_quota=quota() if os.name!='nt' else None
 if not 1<=workers<=limit or (cpu_quota is not None and workers>cpu_quota+.001):
  raise ValueError(f'workers={workers} exceeds allowed CPUs/local limit={limit}, CPU quota={cpu_quota}; no silent reduction')
 return dict(allowed_cpus=allowed,cpu_quota=cpu_quota,workers=workers,
             worker_cpus=choose_cpus(topology(allowed),workers) if os.name!='nt' else [],available_memory_bytes=available_memory())

def available_memory():
 # cgroup usage includes clean file cache created by SHA validation and data
 # migration. Retain the host/cgroup cap and the caller's four-TT+margin gate.
 from memory_available import available_memory_snapshot
 return available_memory_snapshot()['available_memory_bytes']
