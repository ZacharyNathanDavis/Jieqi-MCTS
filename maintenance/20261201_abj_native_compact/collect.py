"""Finite independent-game producer with immediate checksummed Zstd archiving.

The default is 4 games, 4 single-thread workers and 100k nodes per move.
No process is launched unless this command is explicitly run. Source binaries,
old games, cloud settings and the frozen baseline are never overwritten.
"""
import argparse,hashlib,json,os,shutil,subprocess,sys,time,uuid
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime,timezone,timedelta
from trace_data import HERE,ROOT,read,save,sha,compress,decode
from runtime_support import host,MULTIPLIER

def mix(x):
 mask=2**64-1;x=(x+0x9E3779B97F4A7C15)&mask;x=((x^(x>>30))*0xBF58476D1CE4E5B9)&mask
 x=((x^(x>>27))*0x94D049BB133111EB)&mask;return x^(x>>31)
def now():return datetime.now(timezone(timedelta(hours=8))).isoformat()

def validate_identity():
 p=read(HERE/'identity.json');b=read(HERE/'build.json')
 if (HERE/'bundle.json').exists():
  bundle=read(HERE/'bundle.json')
  for relative,h in bundle['files'].items():
   if sha(ROOT/relative)!=h:raise ValueError('Portable package file changed: '+relative)
 executable=Path(b['executable']);b=dict(b,executable=str(executable if executable.is_absolute() else HERE/executable))
 for name,h in p['protected_sha256'].items():
  if sha(ROOT/name)!=h:raise ValueError('Protected artifact changed: '+name)
 if sha(b['executable'])!=b['executable_sha256']:raise ValueError('Trace engine changed')
 for name,h in b['sources'].items():
  if sha(HERE/'source'/name)!=h:raise ValueError('Exporter source changed: '+name)
 return p,b

def produce(args):
 identity,build=validate_identity()
 info=host(args.workers)
 allowed=info['worker_cpus']
 cpus=getattr(args,'cpu_list',None)
 if cpus is not None:
  cpus=[int(x) for x in cpus.split(',')]
  if os.name=='nt' or len(cpus)!=args.workers or len(set(cpus))!=len(cpus) or not set(cpus)<=set(info['allowed_cpus']):
   raise ValueError('Invalid explicit CPU mapping')
  allowed=cpus
 args.storage=getattr(args,'storage','compact');args.audit_percent=getattr(args,'audit_percent',5)
 if args.storage not in ['compact','full'] or not 0<=args.audit_percent<=100:raise ValueError('Invalid storage/audit mode')
 args.hash_mb=getattr(args,'hash_mb',128)
 args.seed_input_first=getattr(args,'seed_input_first',None)
 args.reserve_gib=getattr(args,'reserve_gib',0)
 if args.hash_mb<1 or args.reserve_gib<0:raise ValueError('Invalid Hash/disk reserve')
 if args.seed_input_first is not None and not 0<=args.seed_input_first<=2**64-args.games:raise ValueError('Invalid seed reservation')
 if args.games<1 or args.nodes<1 or args.max_ply<1 or args.random_plies<0:raise ValueError('Invalid collection budget')
 out=args.output.resolve()
 if out.exists():raise FileExistsError('Collection output must be new')
 out.mkdir(parents=True)
 run_id=uuid.uuid4().hex;seed=args.seed if args.seed is not None else int(run_id[:16],16)
 specs=[];all_seeds=set();cursor=args.seed_input_first
 for worker in range(min(args.games,args.workers)):
  count=(args.games+args.workers-1-worker)//args.workers
  worker_seed=mix(seed+worker) if cursor is None else (cursor*pow(MULTIPLIER,-1,2**64))%(2**64)
  if cursor is not None:cursor+=count
  actual=[mix((worker_seed*0x100000001B3+g)%(2**64)) for g in range(count)]
  if len(set(actual))!=len(actual) or all_seeds.intersection(actual):raise ValueError('Seed collision')
  all_seeds.update(actual);specs.append(dict(worker=worker,games=count,seed=worker_seed,
     pinned_cpu=allowed[worker] if allowed else None,actual_game_seeds=[str(s) for s in actual]))
 plan=dict(schema='abj_fulltrace_collection_v1',created=now(),run_id=run_id,seed_base=str(seed),workers=len(specs),games=args.games,
  storage=args.storage,audit_percent=args.audit_percent,nodes=args.nodes,hash_mb=args.hash_mb,seed_input_first=args.seed_input_first,max_ply=args.max_ply,random_plies=args.random_plies,extras=args.extras,trace_max_bytes=args.trace_max_bytes,
  worker_plan=specs,engine=build['executable'],engine_sha256=build['executable_sha256'],
  weights_sha256=identity['teacher']['weights_sha256'],teacher=identity['teacher'],native_rules='ABJ2 native; explicit ChaseRule skyrule; natural80',
  trace_schema='JQCOMPACT1 + optional JQTRC001 audit' if args.storage=='compact' else 'JQTRC001',raw_record='112-byte legacy record, complete trajectory is authoritative for truncation labels',
  compression='Zstd level3 checksum + full decompressed SHA256; finalized roots compressed while games run',
  original_train_validation_split='SHA256 actual game_seed modulo 10; all root/branch/mirror rows inherit this deal split',
  training_started=False,production_promoted=False)
 save(out/'plan.json',plan)
 procs=[];receipts={};failed=None
 try:
  for spec in specs:
   folder=out/f"worker_{spec['worker']:02d}";folder.mkdir();log=(folder/'engine.log').open('w',encoding='utf-8')
   p=subprocess.Popen([build['executable']],cwd=folder,stdin=subprocess.PIPE,stdout=log,stderr=subprocess.STDOUT,
     text=True,encoding='utf-8',creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
   weights=ROOT/identity['teacher']['weights']
   command=(f"selfplay games {spec['games']} nodes {args.nodes} threads 1 seed {spec['seed']} random {args.random_plies} "
      f"hash {args.hash_mb} maxply {args.max_ply} gameinfo data.games.jsonl policyout data.policy.bin policytopk 1 "
      f"evalfile {weights.as_posix()} out data.records.bin tracedir traces traceextras {args.extras} tracemaxbytes {args.trace_max_bytes}")
   command+=f' compact {int(args.storage=="compact")} auditpercent {args.audit_percent}'
   # EvalFile is an existing UTF-8 absolute path with spaces, which selfplay's
   # historical token parser does not support. Set it via UCI before selfplay.
   command=command.replace(f'evalfile {weights.as_posix()} ','')
   if spec['pinned_cpu'] is not None:command+=' cpus '+str(spec['pinned_cpu'])
   p.stdin.write('setoption name EvalFile value '+str(weights)+'\nsetoption name ChaseRule value skyrule\n'+command+'\nquit\n');p.stdin.flush();p.stdin.close()
   procs.append((p,folder,log))
  while True:
   if shutil.disk_usage(out).free<args.reserve_gib*1024**3:raise RuntimeError('DISK_RESERVE: abort uncommitted shard; previous receipts preserved')
   for p,folder,log in procs:
    for raw in sorted(list((folder/'traces').glob('*.jqt'))+list((folder/'traces').glob('*.jqc'))):
     packed,proof=compress(raw,remove_raw=True)
     relative=str(packed.relative_to(out));receipts[relative]=proof
    for raw in sorted((folder/'traces').glob('game_*.jsonl')):
     packed,proof=compress(raw,remove_raw=True);receipts[str(packed.relative_to(out))]=proof
   states=[p.poll() for p,_,_ in procs]
   save(out/'status.json',dict(state='RUNNING' if any(s is None for s in states) else 'FINISHING',at=now(),
      process_codes=states,worker_pids=[p.pid for p,_,_ in procs],compressed_files=len(receipts),compressed_bytes=sum(x['compressed_bytes'] for x in receipts.values())))
   if any(s not in [None,0] for s in states):raise RuntimeError('A producer failed; partial files are not admitted')
   if all(s is not None for s in states):break
   time.sleep(.25)
  for _,folder,log in procs:
   log.close()
   lines=(folder/'engine.log').read_text(encoding='utf-8',errors='replace').splitlines()
   loads=[i for i,s in enumerate(lines) if s.startswith('info string EvalFile loaded ')]
   if not loads:raise RuntimeError('Producer did not confirm the explicit teacher network load')
   tail=lines[loads[-1]:]
   if allowed:
    spec=next(s for s in specs if s['worker']==int(folder.name.split('_')[-1]))
    if 'selfplay worker 0 cpu '+str(spec['pinned_cpu'])+' affinity ok' not in '\n'.join(tail):
     raise RuntimeError('Native fixed CPU binding unconfirmed')
   if not any('net type big (HNN W 768, JQT1 threat features width 128)' in s for s in tail):
    raise RuntimeError('Wrong teacher network architecture')
   if any('ERROR' in s or 'apply failed' in s for s in tail):raise RuntimeError('Producer reported an error after loading its network')
  # Last roots may have appeared between the scan and process exit.
  for _,folder,_ in procs:
   for raw in list((folder/'traces').glob('*.jqt'))+list((folder/'traces').glob('*.jqc'))+list((folder/'traces').glob('game_*.jsonl')):
    packed,proof=compress(raw,remove_raw=True);receipts[str(packed.relative_to(out))]=proof
  partials=list(out.glob('worker_*/traces/*.partial'))
  if partials:raise RuntimeError('Incomplete trace/trajectory files remain')
  game_files=list(out.glob('worker_*/traces/game_*.jsonl.zst'))
  if len(game_files)!=args.games:raise RuntimeError('Missing complete game trajectories')
  seen=set();terminal=0;rows=0
  import zstandard as zstd
  for path in game_files:
   with path.open('rb') as f:data=zstd.ZstdDecompressor().stream_reader(f).read().decode('utf-8')
   game=[json.loads(line) for line in data.splitlines()]
   if game[0]['type']!='game_start' or game[-1]['type']!='game_end':raise RuntimeError('Incomplete trajectory')
   actual=game[0]['seed']
   if actual in seen:raise RuntimeError('Repeated seed')
   seen.add(actual);terminal+=game[-1]['valid_terminal'];rows+=sum(r['type']=='ply' for r in game)
   for r in game:
    if r['type']=='ply' and r['trace']:
     path=path.parent/(r['trace']+'.zst')
     if not path.is_file():raise RuntimeError('Missing actual root trace')
  if seen!={str(s) for s in all_seeds}:raise RuntimeError('Actual seed plan mismatch')
  for _,folder,_ in procs:
   for raw in [folder/'data.records.bin',folder/'data.policy.bin',folder/'data.games.jsonl']:
    packed,proof=compress(raw,remove_raw=True);receipts[str(packed.relative_to(out))]=proof
  validate_identity()
  manifest=dict(schema='abj_fulltrace_archive_v1',state='COMPLETE',finished=now(),plan_sha256=sha(out/'plan.json'),
    games=len(game_files),plies=rows,valid_terminal_games=terminal,truncated_games=len(game_files)-terminal,
    files=receipts,raw_bytes=sum(x['raw_bytes'] for x in receipts.values()),compressed_bytes=sum(x['compressed_bytes'] for x in receipts.values()),
    seeds_unique=True,training_started=False)
  save(out/'manifest.json',manifest);save(out/'status.json',dict(state='COMPLETE',games=args.games,plies=rows,compressed_bytes=manifest['compressed_bytes']))
  print(json.dumps({k:v for k,v in manifest.items() if k!='files'},ensure_ascii=False),flush=True)
 except BaseException as ex:
  for p,_,_ in procs:
   if p.poll() is None:p.terminate()
  for p,_,log in procs:
   try:p.wait(timeout=5)
   except subprocess.TimeoutExpired:p.kill();p.wait()
   log.close()
  save(out/'status.json',dict(state='FAILED',error=str(ex),at=now(),compressed_files=receipts))
  raise

def main():
 p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);p.add_argument('--games',type=int,default=4)
 p.add_argument('--workers',type=int,default=4);p.add_argument('--nodes',type=int,default=100000);p.add_argument('--max-ply',type=int,default=400)
 p.add_argument('--random-plies',type=int,default=0);p.add_argument('--extras',type=int,choices=[0,1,2],default=1)
 p.add_argument('--trace-max-bytes',type=int,default=0);p.add_argument('--seed',type=int)
 p.add_argument('--storage',choices=['compact','full'],default='compact');p.add_argument('--audit-percent',type=int,default=5)
 p.add_argument('--hash-mb',type=int,default=128);p.add_argument('--cpu-list');p.add_argument('--seed-input-first',type=int)
 p.add_argument('--reserve-gib',type=float,default=0)
 produce(p.parse_args())

if __name__=='__main__':main()
