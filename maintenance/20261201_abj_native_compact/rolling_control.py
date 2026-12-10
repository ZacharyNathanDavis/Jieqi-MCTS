"""Continuous fixed-CPU games, asynchronous per-game commits, durable resume."""
import argparse, json, os, shutil, signal, subprocess, sys, time, uuid
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from threading import Event, Thread
from collect import validate_identity, mix
from runtime_support import host, lock_file, read, reserve_seeds, save, MULTIPLIER
from trace_data import HERE, ROOT, sha, need
from rolling_archive import ArchivePool, seal_collection
from rolling_io import Session
from storage_retention import enabled as retention_enabled,prune_committed,verify_archive_files


def now():return __import__('datetime').datetime.now(__import__('datetime').timezone.utc).isoformat()


def owned_alive(pid,token):
    if not pid:return False
    try:
        if os.name=='nt':
            import psutil
            return any(token in value for value in psutil.Process(pid).cmdline())
        return token.encode() in Path(f'/proc/{pid}/cmdline').read_bytes()
    except (OSError,ProcessLookupError):return False
    except Exception:
        if os.name=='nt':return False
        raise


def no_old_writers():
    from control import alive, unfinished_children
    pointer=HERE/'runtime/current_run.json'
    if pointer.exists():
        old=Path(read(pointer)['run'])
        if (old/'process.json').exists():need(not alive(read(old/'process.json')['pid']),'Old batch supervisor still running: graceful-stop it first')
        need(not unfinished_children(old),'Old collector/native engines still running: preserve files and wait for stop')


def check(config):
    identity,build=validate_identity();info=host(config['workers'])
    need(build['executable_sha256']==config['engine_sha256'] and identity['teacher']['weights_sha256']==config['weights_sha256'],'Run engine/teacher changed')
    need(not config['worker_cpus'] or set(config['worker_cpus'])<=set(info['allowed_cpus']),'Pinned CPUs no longer available')
    need(os.name=='nt' or len(config['worker_cpus'])==config['workers'],'Missing cloud CPU binding')
    memory=config['workers']*config['hash_mb']*4*1024**2+1024**3
    need(info['available_memory_bytes'] is None or info['available_memory_bytes']>=memory,'Insufficient memory for four TT tables/game and margin')
    ledger=reserve_seeds(config['seed_registry'],0,config['run_id'],-1)
    need(ledger['producer_id']==config['seed_producer_id'],'Seed registry identity changed')
    return identity,build


def entries(run,config):
    result=[];seeds=set()
    for path in sorted((run/'receipts').glob('*.json')):
        item=read(path);folder=run/item['collection']
        need(item['run_id']==config['run_id'] and item['game_seed'] not in seeds,'Foreign/duplicate game receipt')
        seeds.add(item['game_seed'])
        need(sha(folder/'manifest.json')==item['manifest_sha256'] and sha(folder/'dataset/manifest.json')==item['dataset_manifest_sha256'],'Committed manifest changed')
        manifest=read(folder/'manifest.json');plan=read(folder/'plan.json')
        need(manifest['plan_sha256']==sha(folder/'plan.json') and plan['engine_sha256']==config['engine_sha256'],'Committed plan changed')
        need(plan['nodes']==config['nodes'] and plan['hash_mb']==config['hash_mb'] and plan['audit_percent']==0 and plan['random_plies']==0,'Committed budget changed')
        verify_archive_files(run,folder,item,manifest)
        for row in read(folder/'dataset/manifest.json')['entries']:need(sha(folder/'dataset'/row['path'])==row['sha256'],'Committed training file changed')
        result.append(item)
    return result


def finish(folder):
    """Run in bounded background pool; never blocks a slot acquiring next game."""
    folder=Path(folder)
    if not (folder/'manifest.json').exists():seal_collection(folder)
    dataset=folder/'dataset'
    if dataset.exists() and not (dataset/'manifest.json').exists():
        dataset.rename(folder/f'dataset_interrupted_{time.time_ns()}')
    if not (dataset/'manifest.json').exists():
        with (folder/'finalize.log').open('a',encoding='utf-8') as log:
            process=subprocess.Popen([sys.executable,'-u',str(HERE/'make_dataset.py'),str(folder),str(dataset)],
                stdout=log,stderr=subprocess.STDOUT,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
            save(folder/'finalizer_process.json',dict(pid=process.pid,folder=str(folder)))
            result=process.wait()
            save(folder/'finalizer_process.json',dict(pid=None,folder=str(folder)))
        need(result==0,'Per-game finalization failed: '+str(folder/'finalize.log'))
    native=read(folder/'manifest.json');data=read(dataset/'manifest.json')
    need(data['games']==1 and data['actual_roots']==native['plies'] and len(data['entries'])==1,'Incomplete per-game dataset')
    for entry in data['entries']:need(sha(dataset/entry['path'])==entry['sha256'],'Finalized sample changed')
    return native,data


def create_job(run,config,identity,build,index,slot):
    allocation=reserve_seeds(config['seed_registry'],1,config['run_id'],index)
    need(allocation['producer_id']==config['seed_producer_id'],'Seed registry changed during run')
    save(run/'allocations'/f'{index:09d}.json',allocation)
    base=(allocation['input_first']*pow(MULTIPLIER,-1,2**64))%(2**64);seed=str(mix(allocation['input_first']))
    folder=run/'_pending'/f'game_{index:09d}';(folder/'worker_00/traces').mkdir(parents=True)
    cpu=config['worker_cpus'][slot] if config['worker_cpus'] else None
    plan=dict(schema='abj_fulltrace_collection_v1',created=now(),run_id=config['run_id'],games=1,workers=1,
        storage='compact',audit_percent=0,nodes=config['nodes'],hash_mb=config['hash_mb'],seed_input_first=allocation['input_first'],
        max_ply=config['max_ply'],random_plies=0,extras=1,trace_max_bytes=0,
        worker_plan=[dict(worker=0,games=1,seed=base,pinned_cpu=cpu,actual_game_seeds=[seed])],
        engine=build['executable'],engine_sha256=config['engine_sha256'],weights_sha256=config['weights_sha256'],teacher=identity['teacher'],
        native_rules='ABJ2 native; explicit ChaseRule skyrule; natural80',training_started=False)
    job=dict(index=index,slot=slot,game_seed=seed,allocation=allocation,started_utc=now(),phase='RUNNING')
    save(folder/'plan.json',plan);save(folder/'job.json',job)
    return folder,job


def serve(run):
    config=read(run/'config.json');identity,build=check(config);no_old_writers()
    with lock_file(HERE/'runtime/rolling_production.lock',blocking=False),lock_file(run/'collector.lock',blocking=False):
        # Refuse to touch incomplete outputs while an orphan native session owns them.
        if (run/'processes.json').exists():
            need(not any(owned_alive(pid,'abj-trace') for pid in read(run/'processes.json')['engine_pids']),'Orphan engines still running; stop only those owned processes before resume')
        for marker in [*(run/'_pending').glob('game_*/finalizer_process.json'),*(run/'games').glob('game_*/finalizer_process.json')]:
            need(not owned_alive(read(marker).get('pid'),str(marker.parent)),'Orphan finalizer still writing; wait for completion before resume')
        committed=entries(run,config);jobs={};sessions=[];slots={};finals={};events=(run/'events.jsonl').open('a',encoding='utf-8',buffering=1)
        archives=ArchivePool(config['compression_workers']);pool=ThreadPoolExecutor(max_workers=config['finalizers'])
        retention_pool=ThreadPoolExecutor(max_workers=1);pruners={};retention_errors=0;retention_freed=0;retention_done=0
        stop=Event();low=Event();watch_end=Event();started=time.monotonic();failure=None
        def event(kind,**data):events.write(json.dumps(dict(event=kind,time_ns=time.time_ns(),**data))+'\n')
        def request_stop(*unused):stop.set()
        signal.signal(signal.SIGTERM,request_stop);signal.signal(signal.SIGINT,request_stop)
        def disk_watch():
            while not watch_end.wait(.1):
                if shutil.disk_usage(run).free<config['reserve_gib']*1024**3:
                    low.set();stop.set()
                    for session in list(sessions):
                        if session.process.poll() is None:
                            try:session.process.terminate()
                            except OSError:pass
                    return
        watcher=Thread(target=disk_watch,daemon=True);watcher.start()
        state={}
        def publish(status):
            nonlocal state
            state=dict(schema='abj_rolling_run_v1',status=status,run_id=config['run_id'],heartbeat_utc=now(),
                workers=config['workers'],worker_cpus=config['worker_cpus'],nodes=config['nodes'],hash_mb=config['hash_mb'],
                supervisor_pid=os.getpid(),engine_sha256=config['engine_sha256'],weights_sha256=config['weights_sha256'],
                completed_games=len(committed),completed_positions=sum(e['plies'] for e in committed),
                valid_terminal_games=sum(e['valid_terminal_games'] for e in committed),truncated_games=sum(e['truncated_games'] for e in committed),
                training_rows=sum(e['training_rows'] for e in committed),compressed_bytes=sum(e['compressed_bytes'] for e in committed),
                native_complete_games=len(committed)+sum(j['meta']['phase']!='RUNNING' for j in jobs.values()),
                active_workers=len(slots),compression_pending_files=len(archives.pending),finalizing_games=len(finals),
                queued_games=sum(j['meta']['phase']=='NATIVE_DONE' for j in jobs.values()),
                backpressure=len(jobs)>=config['max_pending_games'],elapsed_seconds=time.monotonic()-started,
                training_started=False,barrier_per_batch=False,retention_enabled=retention_enabled(run),
                retention_pending_games=len(pruners),retention_pruned_this_session=retention_done,
                retention_released_bytes_this_session=retention_freed,retention_errors_this_session=retention_errors)
            if failure:state['error']=failure
            save(run/'status.json',state)
        try:
            # Completed native games survive a supervisor crash; incomplete games
            # are preserved separately and their already reserved seeds stay burned.
            for folder in sorted([*(run/'_pending').glob('game_*'),*(run/'games').glob('game_*')]):
                meta=read(folder/'job.json')
                if any(e['index']==meta['index'] for e in committed):continue
                complete=(folder/'native_done.json').exists() or (folder/'manifest.json').exists()
                if not complete:
                    paths=[p for p in (folder/'worker_00/traces').glob('game_*.jsonl*') if p.name.endswith(('.jsonl','.jsonl.zst'))]
                    complete=len(paths)==1 and not list((folder/'worker_00/traces').glob('*.partial'))
                if not complete:
                    folder.rename(run/'excluded'/(folder.name+'_'+str(time.time_ns())));event('incomplete_preserved',index=meta['index']);continue
                meta['phase']='NATIVE_DONE';jobs[meta['index']]=dict(folder=folder,meta=meta);event('recover_native_complete',index=meta['index'])
            indices=[int(p.stem) for p in (run/'allocations').glob('*.json')]
            index=max(indices,default=-1)+1
            save(run/'process.json',dict(pid=os.getpid(),run=str(run)))
            deadline=time.time()+config['hours']*3600 if config.get('hours') else None
            last_status=0
            while True:
                if low.is_set():raise RuntimeError('DISK_RESERVE: owned engines stopped; complete and partial outputs preserved')
                if (run/'STOP').exists() or (deadline and time.time()>=deadline):stop.set()
                for slot in list(slots):
                    current=slots[slot];lines=sessions[slot].poll();current['lines'].extend(lines)
                    if 'readyok' not in lines:continue
                    segment=current['lines'];job=jobs[current['index']];folder=job['folder'];meta=job['meta']
                    need(any(s.startswith('info string selfplay done 1 games, ') for s in segment),'Missing successful one-game close marker')
                    need(not any('ERROR' in s or 'apply failed' in s or 'cannot open' in s for s in segment),'Native game reported error')
                    if config['worker_cpus']:need(any('selfplay worker 0 cpu '+str(config['worker_cpus'][slot])+' affinity ok' in s for s in segment),'Native CPU binding unconfirmed')
                    for name in ['data.records.bin','data.policy.bin','data.games.jsonl']:
                        with (folder/'worker_00'/name).open('r+b') as stream:os.fsync(stream.fileno())
                    meta['phase']='NATIVE_DONE';save(folder/'native_done.json',dict(finished=now(),engine_pid=sessions[slot].process.pid));save(folder/'job.json',meta)
                    del slots[slot];event('native_done',index=meta['index'],slot=slot,other_active_slots=sorted(slots))
                # Dispatch before any conversion: the finishing slot never waits
                # for unrelated games or for a batch finalization barrier.
                for slot in range(config['workers']):
                    if slot in slots or stop.is_set() or len(jobs)>=config['max_pending_games']:continue
                    if config.get('games') and len(committed)+len(jobs)>=config['games']:continue
                    if slot==len(sessions):
                        session=Session(build['executable'],ROOT/identity['teacher']['weights'],run/'slots'/f'slot_{slot:02d}',run/'slots'/f'slot_{slot:02d}.log')
                        sessions.append(session);save(run/'processes.json',dict(engine_pids=[s.process.pid for s in sessions]))
                    folder,meta=create_job(run,config,identity,build,index,slot);jobs[index]=dict(folder=folder,meta=meta)
                    relative=os.path.relpath(folder/'worker_00',run/'slots'/f'slot_{slot:02d}').replace('\\','/')
                    need(' ' not in relative,'Native relative output path contains spaces')
                    command=(f"selfplay games 1 nodes {config['nodes']} threads 1 seed {read(folder/'plan.json')['worker_plan'][0]['seed']} "
                        f"random 0 hash {config['hash_mb']} maxply {config['max_ply']} gameinfo {relative}/data.games.jsonl "
                        f"policyout {relative}/data.policy.bin policytopk 1 out {relative}/data.records.bin tracedir {relative}/traces "
                        "traceextras 1 tracemaxbytes 0 compact 1 auditpercent 0")
                    if config['worker_cpus']:command+=' cpus '+str(config['worker_cpus'][slot])
                    sessions[slot].send(command);sessions[slot].send('isready');slots[slot]=dict(index=index,lines=[])
                    event('game_started',index=index,slot=slot,seed=meta['game_seed'],engine_pid=sessions[slot].process.pid,other_active_slots=sorted(s for s in slots if s!=slot));index+=1
                archives.tick([j['folder'] for j in jobs.values() if j['meta']['phase'] in ['RUNNING','NATIVE_DONE']])
                for key,job in list(jobs.items()):
                    if job['meta']['phase']!='NATIVE_DONE' or len(finals)>=config['finalizers']:continue
                    folder=job['folder']
                    if not archives.ready(folder):continue
                    published=run/'games'/folder.name
                    if folder!=published:folder.rename(published);job['folder']=published
                    job['meta']['phase']='FINALIZING';save(published/'job.json',job['meta'])
                    finals[key]=pool.submit(finish,published);event('finalization_started',index=key)
                for key,future in list(finals.items()):
                    if not future.done():continue
                    native,data=future.result();job=jobs[key];folder=job['folder'];meta=job['meta']
                    entry=dict(index=key,run_id=config['run_id'],game_seed=meta['game_seed'],collection=folder.relative_to(run).as_posix(),
                        manifest_sha256=sha(folder/'manifest.json'),dataset_manifest_sha256=sha(folder/'dataset/manifest.json'),
                        training_rows=data['rows'],seed_allocation=meta['allocation'],
                        **{k:native[k] for k in ['games','plies','valid_terminal_games','truncated_games','compressed_bytes']})
                    save(run/'receipts'/f'{key:09d}.json',entry);committed.append(entry);del jobs[key];del finals[key]
                    save(run/'manifest.json',dict(schema='abj_rolling_archive_v1',run_id=config['run_id'],games=len(committed),shards=committed,training_started=False))
                    event('committed',index=key,plies=native['plies']);print('COMMITTED',len(committed),'games',flush=True)
                    if retention_enabled(run) and len(pruners)<4:
                        pruners[key]=retention_pool.submit(prune_committed,run,key)
                for key,future in list(pruners.items()):
                    if not future.done():continue
                    try:
                        result=future.result()
                        if result['state']=='PRUNED':
                            retention_freed+=result['released_bytes'];retention_done+=1
                        event('retention_finished',index=key,state=result['state'])
                    except Exception as exc:
                        retention_errors+=1;event('retention_preserved_or_resumable',index=key,error=repr(exc))
                        print('RETENTION_PRESERVED',key,repr(exc),flush=True)
                    del pruners[key]
                if time.monotonic()-last_status>=.5:
                    publish('DRAINING' if stop.is_set() else 'RUNNING');last_status=time.monotonic()
                if not jobs and not pruners and (stop.is_set() or (config.get('games') and len(committed)>=config['games'])):break
                time.sleep(.03)
            publish('STOPPED' if stop.is_set() else 'COMPLETE')
        except BaseException as exc:
            failure=repr(exc)
            try:publish('FAILED')
            except OSError:
                save(HERE/'runtime/rolling_failure.json',dict(run=str(run),error=failure,time=now()))
            raise
        finally:
            watch_end.set();watcher.join(timeout=1)
            for session in sessions:session.close(abort=bool(failure))
            archives.close();pool.shutdown(wait=True);retention_pool.shutdown(wait=True);events.close()


def resolve(value):
    if value:return Path(value).expanduser().resolve()
    return Path(read(HERE/'runtime/rolling_current_run.json')['run'])


def start(args):
    run=resolve(args.out);run.mkdir(parents=True,exist_ok=True)
    with lock_file(HERE/'runtime/rolling_start.lock',blocking=False):
        no_old_writers()
        pointer=HERE/'runtime/rolling_current_run.json'
        if pointer.exists():
            previous=Path(read(pointer)['run'])
            if (previous/'process.json').exists():need(not owned_alive(read(previous/'process.json')['pid'],'rolling_control.py'),'Another rolling supervisor is active')
        if (run/'config.json').exists():
            config=read(run/'config.json')
            for name in ['workers','nodes','hash_mb','games','max_ply','finalizers','reserve_gib','max_pending_games','hours']:
                need(getattr(args,name,None) is None or getattr(args,name)==config.get(name),'Resume configuration mismatch: '+name)
            check(config);entries(run,config)
        else:
            info=host(args.workers or 32);identity,build=validate_identity();registry=HERE/'runtime/seed_registry'
            allocation=reserve_seeds(registry,0,'create_rolling',-1)
            config=dict(schema='abj_rolling_config_v1',run_id=uuid.uuid4().hex,workers=args.workers or 32,nodes=args.nodes or 400000,
                hash_mb=args.hash_mb or 128,max_ply=args.max_ply or 400,games=args.games,hours=args.hours,
                finalizers=args.finalizers or 2,compression_workers=4,max_pending_games=args.max_pending_games or max(8,(args.workers or 32)*2),
                reserve_gib=args.reserve_gib if args.reserve_gib is not None else 5,worker_cpus=info['worker_cpus'],
                engine_sha256=build['executable_sha256'],weights_sha256=identity['teacher']['weights_sha256'],
                seed_registry=str(registry),seed_producer_id=allocation['producer_id'])
            for key in ['workers','nodes','hash_mb','max_ply','max_pending_games']:need(config[key]>0,'Invalid '+key)
            need(1<=config['finalizers']<=4 and config['reserve_gib']>=0,'Invalid finalizers/disk reserve')
            need(config['games'] is None or config['games']>=1,'Invalid total games')
            need(config['hours'] is None or config['hours']>0,'Invalid hours')
            check(config)
            for name in ['allocations','receipts','_pending','games','excluded','slots']:(run/name).mkdir(exist_ok=True)
            save(run/'config.json',config);save(run/'host.json',info)
        (run/'STOP').unlink(missing_ok=True)
        with (run/'collector.log').open('a',encoding='utf-8') as log:
            kwargs=dict(stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,cwd=HERE)
            if os.name=='nt':kwargs['creationflags']=subprocess.CREATE_NO_WINDOW|subprocess.CREATE_NEW_PROCESS_GROUP
            else:kwargs['start_new_session']=True
            child=subprocess.Popen([sys.executable,'-u',str(HERE/'rolling_control.py'),'_serve','--out',str(run)],**kwargs)
        save(run/'process.json',dict(pid=child.pid,run=str(run)));save(pointer,dict(run=str(run)))
        time.sleep(1)
        need(child.poll() in [None,0],'Rolling supervisor failed; see '+str(run/'collector.log'))
        print(json.dumps(dict(state='STARTED' if child.poll() is None else 'COMPLETE',pid=child.pid,out=str(run),**{k:config[k] for k in ['nodes','workers','hash_mb','worker_cpus']})))


def main():
    parser=argparse.ArgumentParser();parser.add_argument('command',choices=['start','stop','status','_serve'])
    parser.add_argument('--out');parser.add_argument('--workers',type=int);parser.add_argument('--nodes',type=int);parser.add_argument('--hash-mb',type=int)
    parser.add_argument('--games',type=int);parser.add_argument('--hours',type=float);parser.add_argument('--max-ply',type=int)
    parser.add_argument('--finalizers',type=int);parser.add_argument('--reserve-gib',type=float);parser.add_argument('--max-pending-games',type=int)
    args=parser.parse_args()
    if args.command=='start':start(args)
    elif args.command=='_serve':serve(resolve(args.out))
    elif args.command=='stop':
        run=resolve(args.out);save(run/'STOP',dict(requested=now()));print('DRAINING: no new games; current games and background commits will finish')
    else:
        run=resolve(args.out);state=read(run/'status.json') if (run/'status.json').exists() else dict(status='STARTING')
        state['supervisor_alive']=(run/'process.json').exists() and owned_alive(read(run/'process.json')['pid'],'rolling_control.py')
        print(json.dumps(state,ensure_ascii=False,indent=2))


if __name__=='__main__':main()
