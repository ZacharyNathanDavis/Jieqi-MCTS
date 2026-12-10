"""Lightweight V4 overlays for committed V3 games; originals never rewritten.

Source sample files remain byte-identical. One small compressed root overlay
and a versioned derived manifest per game are sufficient; no root-cache read,
new search, optimizer, or node-count reinterpretation is involved.
"""
import argparse,copy,hashlib,json,os,signal,sys,time
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor,as_completed
import zstandard as zstd
from trace_data import HERE,read,sha,need,parse_fen,feature_hex
from runtime_support import save,lock_file
from make_dataset import advance,load_lines,split,write_lines
from root_label_sources import DATASET,INDEX,OVERLAY,root_target,short_targets


def first_line(path):
    with path.open('rb') as source,zstd.ZstdDecompressor().stream_reader(source) as stream:
        line=bytearray()
        while True:
            ch=stream.read(1)
            if ch==b'\n':return json.loads(line)
            need(ch and len(line)<1024**2,'Missing or excessively large training header');line.extend(ch)


def upgrade_game(manifest_path,destination):
    manifest_path=Path(manifest_path).resolve(strict=True);destination=Path(destination).resolve()
    original=read(manifest_path);need(original['schema']=='abj_teacher_dataset_tactics_v3','Overlay requires original V3 samples')
    need(original['games']==1 and len(original['entries'])==1,'Expected one committed rolling game')
    manifest_sha=sha(manifest_path);entry=original['entries'][0];samples=(manifest_path.parent/entry['path']).resolve(strict=True)
    need(sha(samples)==entry['sha256'],'Original training sample hash changed')
    # Resolve the collection from the package layout, not an untrusted/stale
    # absolute Linux path stored in an exported manifest.
    collection=manifest_path.parent.parent
    need(sha(collection/'manifest.json')==original['collection_manifest_sha256'] and sha(collection/'plan.json')==original['plan_sha256'],'Source collection/plan changed')
    native=read(collection/'manifest.json');need(native['state']=='COMPLETE' and native['games']==1,'Source not complete')
    seed=entry['game_seed'];trajectory=collection/'worker_00/traces'/f'game_{seed}.jsonl.zst'
    game=load_lines(trajectory);header=first_line(samples);trajectory_sha=sha(trajectory)
    need(header['schema']=='abj_teacher_samples_tactics_v3' and header['original_game_sha256']==trajectory_sha,'Actual trajectory binding differs')
    need(game[0]['type']=='game_start' and game[-1]['type']=='game_end' and game[0]['seed']==seed,'Incomplete/foreign actual game')
    need(entry['split']==split(seed) and header['split']==entry['split'],'Original deal split differs')
    events=game[1:-1];end=game[-1]
    need(len(events)==entry['actual_roots']==original['actual_roots']==native['plies'],'Actual root count differs')
    values,masks,sources=short_targets(events,end['result_red'],bool(end['valid_terminal']))
    views=[parse_fen(events[0]['fen']) for _ in [0,1]];progress=0;roots={}
    for ply,event in enumerate(events):
        side=event['side'];state=parse_fen(event['fen'])
        need(state==views[side] and event['ply']==ply,'Actual dual-observer trajectory differs')
        features=feature_hex(state,progress)
        roots[str(ply)]=dict(target=root_target(event,features,trajectory_sha),short_value=values[ply],short_mask=masks[ply],short_source=sources[ply])
        first,capture=advance(views[side],event,True);second,_=advance(views[side^1],event,False)
        views[side]=first;views[side^1]=second;progress=0 if capture or event['reveal'] else progress+1
    need(views[0]==parse_fen(end['final_red_fen']) and views[1]==parse_fen(end['final_black_fen']),'Actual final observation differs')
    destination.mkdir(parents=True,exist_ok=True);result_path=destination/'manifest.json'
    if result_path.exists():
        result=read(result_path)
        need(result['source_v3_manifest']['sha256']==manifest_sha,'Source manifest changed after overlay publication')
        need(result['entries'][0]['sha256']==entry['sha256'],'Source samples changed after overlay publication')
        proof=result['entries'][0]['root_overlay'];need(sha(destination/proof['path'])==proof['sha256'],'Published overlay changed')
        return result
    overlay=dict(schema=OVERLAY,game_seed=seed,split=entry['split'],source_samples_sha256=entry['sha256'],actual_trajectory_sha256=trajectory_sha,roots=roots)
    packed=destination/'root_labels.jsonl.zst';write_lines(packed,[overlay])
    roundtrip=load_lines(packed);need(len(roundtrip)==1 and roundtrip[0]==overlay,'Overlay compression changed content')
    with packed.open('r+b') as stream:os.fsync(stream.fileno())
    result=copy.deepcopy(original)
    result.update(schema=DATASET,root_label_version='abj_root_labels_v4',short_value_version='abj_short_returns_v4',
        sample_storage_schema='abj_branch_teacher_tactics_v3',source_v3_manifest=dict(path=str(manifest_path),sha256=manifest_sha),
        original_samples_unchanged=True,root_caches_required_for_training=False)
    result['entries']=[dict(entry,path=Path(os.path.relpath(samples,destination)).as_posix(),
        root_overlay=dict(path=packed.name,sha256=sha(packed)))]
    save(result_path,result);return result


def no_writers(run):
    def owned_alive(pid,token):
        if not pid:return False
        try:
            if os.name=='nt':
                import psutil
                return any(token in arg for arg in psutil.Process(pid).cmdline())
            return token.encode() in Path(f'/proc/{pid}/cmdline').read_bytes()
        except (OSError,ProcessLookupError):return False
        except Exception:
            if os.name=='nt':return False
            raise
    process=run/'process.json'
    if process.exists():need(not owned_alive(read(process)['pid'],'rolling_control.py'),'Graceful-stop production and wait before upgrading this run')
    engines=run/'processes.json'
    if engines.exists():need(not any(owned_alive(pid,'abj-trace') for pid in read(engines)['engine_pids']),'Owned native engines still running')
    for base in ['games','_pending']:
        for marker in (run/base).glob('game_*/finalizer_process.json'):
            need(not owned_alive(read(marker).get('pid'),'make_dataset.py'),'A finalizer is still writing')


def upgrade_run(run,output=None,workers=4,limit=None):
    run=Path(run).resolve(strict=True);output=Path(output).resolve() if output else run/'training_v4'
    need(1<=workers<=4,'Upgrade workers limited to 1..4');no_writers(run)
    config=read(run/'config.json');receipts=sorted((run/'receipts').glob('*.json'))
    if limit is not None:need(limit>0,'Invalid limit');receipts=receipts[:limit]
    need(receipts,'No committed rolling games found');output.mkdir(parents=True,exist_ok=True)
    with lock_file(output/'upgrade.lock',blocking=False):
        todo=[];index=[];counts=dict(overlay_games=0,already_physical_v4_games=0,actual_roots=0,rows=0)
        seen=set()
        for path in receipts:
            entry=read(path);need(entry['run_id']==config['run_id'] and entry['game_seed'] not in seen,'Foreign/duplicate original receipt');seen.add(entry['game_seed'])
            folder=(run/entry['collection']).resolve(strict=True);need(folder.is_relative_to(run),'Receipt collection escapes run')
            source=folder/'dataset/manifest.json'
            need(sha(source)==entry['dataset_manifest_sha256'] and sha(folder/'manifest.json')==entry['manifest_sha256'],'Committed original manifest changed')
            m=read(source)
            if m['schema']==DATASET:
                index.append(dict(path=Path(os.path.relpath(source,output)).as_posix(),sha256=sha(source)));counts['already_physical_v4_games']+=1
                counts['actual_roots']+=m['actual_roots'];counts['rows']+=m['rows']
            else:todo.append((source,output/'games'/f'game_{entry["index"]:09d}'))
        stopped=False
        def stop(*unused):
            nonlocal stopped
            stopped=True
        signal.signal(signal.SIGINT,stop);signal.signal(signal.SIGTERM,stop)
        started=time.monotonic()
        with ThreadPoolExecutor(max_workers=workers) as pool:
            # Bounded submission permits graceful interruption without queuing
            # every remaining game or consuming gigabytes of pending futures.
            pending={};cursor=0
            while cursor<len(todo) or pending:
                while not stopped and cursor<len(todo) and len(pending)<workers*2:
                    source,dest=todo[cursor];pending[pool.submit(upgrade_game,source,dest)]=dest;cursor+=1
                if stopped and not pending:break
                if not pending:break
                future=next(as_completed(pending));dest=pending.pop(future);m=future.result()
                counts['overlay_games']+=1;counts['actual_roots']+=m['actual_roots'];counts['rows']+=m['rows']
                index.append(dict(path=(dest/'manifest.json').relative_to(output).as_posix(),sha256=sha(dest/'manifest.json')))
                if counts['overlay_games']%128==0:print('V4_OVERLAYS',counts,'seconds',round(time.monotonic()-started,1),flush=True)
                save(output/'progress.json',dict(status='DRAINING' if stopped else 'RUNNING',**counts))
        result=dict(schema=INDEX,source_run=str(run),source_run_id=config['run_id'],original_data_preserved=True,
            complete=not stopped and cursor==len(todo),manifests=sorted(index,key=lambda e:e['path']),**counts)
        save(output/'index.json',result);save(output/'progress.json',dict(status='STOPPED' if stopped else 'COMPLETE',**counts))
        print('V4_INDEX',str(output/'index.json'),counts,flush=True);return result


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--run',required=True,type=Path);parser.add_argument('--out',type=Path)
    parser.add_argument('--workers',type=int,default=4);parser.add_argument('--limit',type=int);args=parser.parse_args()
    upgrade_run(args.run,args.out,args.workers,args.limit)
