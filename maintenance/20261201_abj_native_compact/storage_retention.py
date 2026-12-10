"""Receipt-bound cache retention; training samples and original manifests stay.

Only committed rolling games are eligible. A durable intent precedes each
game's unlink operations; exact permitted absence survives interrupted cleanup.
Independent kept trajectories, samples, overlays and provenance remain hashed.
"""
import argparse,base64,hashlib,json,os,signal,sys,time
from pathlib import Path,PurePosixPath
from concurrent.futures import ThreadPoolExecutor,wait,FIRST_COMPLETED
import zstandard as zstd
from runtime_support import read,save,lock_file
from trace_data import HERE,sha,need

SCHEMA='abj_storage_retention_v1'
KNOWN_SAMPLE_SEEDS=['16707355006510943259','5018762771364084276','17324508921202254163','4545824711585245173',
                    '16966850339187150515','9974597208471582717','5826892672958210932','3530172011498313784']


def canonical(value):return json.dumps(value,sort_keys=True,separators=(',',':'),ensure_ascii=False,allow_nan=False).encode()
def safe(root,relative):
    p=PurePosixPath(relative)
    need(not p.is_absolute() and '..' not in p.parts and '\\' not in relative and ':' not in relative,'Invalid retained file path')
    root=Path(root).resolve();result=root.joinpath(*p.parts)
    need(result.resolve().is_relative_to(root) and not result.is_symlink(),'Symlink/outside retention path')
    cursor=result.parent
    while cursor!=root:
        need(not cursor.is_symlink() and not (hasattr(cursor,'is_junction') and cursor.is_junction()),'Linked retention directory')
        cursor=cursor.parent
    return result


def is_root_cache(relative):
    p=PurePosixPath(relative)
    return len(p.parts)==3 and p.parts[:2]==('worker_00','traces') and p.name.startswith('g') and p.name.endswith('.jqc.zst')


def allowed_aux(relative):
    p=PurePosixPath(relative)
    return (len(p.parts)==3 and p.parts[:2]==('dataset','trace_summaries') and p.name.endswith('.json')) or (
        len(p.parts) in [2,3] and p.parts[0]=='worker_00' and p.name.endswith('.zst.proof.json'))


def policy_path(run):return Path(run)/'storage_retention/policy.json'
def enabled(run):return policy_path(run).exists() and read(policy_path(run)).get('enabled') is True


def enable(run):
    path=policy_path(run)
    value=dict(schema=SCHEMA,enabled=True,keep_percent=1,selection='sha256(abj-retain-v1:seed) modulo 100',
        protected_game_seeds=KNOWN_SAMPLE_SEEDS,keep_all_truncated_abnormal_or_full_audit=True,delete_uncommitted=False)
    if path.exists():need(read(path)==value,'Existing retention policy differs')
    else:save(path,value)
    return value


def binding(run,folder,item):
    need(sha(folder/'manifest.json')==item['manifest_sha256'] and sha(folder/'dataset/manifest.json')==item['dataset_manifest_sha256'],'Committed manifest changed')
    native=read(folder/'manifest.json');data=read(folder/'dataset/manifest.json');plan=read(folder/'plan.json')
    need(native['state']=='COMPLETE' and native['games']==1 and data['games']==1,'Retention only supports complete committed single games')
    need(sha(folder/'plan.json')==native['plan_sha256']==data['plan_sha256'],'Original retention plan differs')
    need(data['collection_manifest_sha256']==item['manifest_sha256'],'Training/native binding differs')
    return native,data,plan


def record_body(run,folder,item,native):
    path=safe(folder,'storage_prune.json')
    if not path.exists():return None
    record=read(path);digest=record.pop('record_sha256',None)
    need(digest==hashlib.sha256(canonical(record)).hexdigest(),'Retention journal integrity differs')
    need(enabled(run) and record['schema']==SCHEMA and record['phase'] in ['PREPARED','COMPLETE'],'Unrecognized retention state')
    need(record['receipt_sha256']==hashlib.sha256(canonical(item)).hexdigest(),'Retention receipt differs')
    need(record['native_manifest_sha256']==item['manifest_sha256'] and record['dataset_manifest_sha256']==item['dataset_manifest_sha256'],'Retention manifest binding differs')
    need(record['game_seed']==item['game_seed'],'Retention seed differs')
    roots={p for p in native['files'] if is_root_cache(p)}
    need(set(record['removed_native_files'])==roots,'Retention must declare exactly the compact roots, no other native files')
    need(len(record['removed_native_files'])==len(roots),'Duplicate retention native path')
    need(all(allowed_aux(row['path']) for row in record['removed_aux_files']),'Retention contains protected auxiliary path')
    need(len({row['path'] for row in record['removed_aux_files']})==len(record['removed_aux_files']),'Duplicate retention auxiliary path')
    metadata=record['metadata_archive'];need(metadata['path']=='storage_proofs.jsonl.zst','Unexpected proof archive location')
    need(sha(folder/metadata['path'])==metadata['sha256'],'Consolidated proof archive changed')
    validation=record['training_validation'];training_manifest=safe(run,validation['manifest'])
    need(sha(training_manifest)==validation['manifest_sha256'],'Validated training manifest changed after cache cleanup')
    derived=read(training_manifest);need(derived['schema']=='abj_teacher_dataset_tactics_v4' and len(derived['entries'])==1,'Validated V4 training manifest differs')
    entry=derived['entries'][0];original=read(folder/'dataset/manifest.json')['entries'][0]
    need(entry['game_seed']==item['game_seed'] and entry['sha256']==validation['sample_sha256']==original['sha256'],'Validated sample binding differs')
    sample=(training_manifest.parent/entry['path']).resolve()
    need(sample==(folder/'dataset'/original['path']).resolve(),'Validated samples relocated outside original dataset')
    if validation['v4_overlay_sha256']:
        overlay=entry.get('root_overlay');need(overlay and overlay['sha256']==validation['v4_overlay_sha256'],'Validated V4 overlay identity differs')
        overlay_path=(training_manifest.parent/overlay['path']).resolve()
        need(overlay_path.is_relative_to(Path(run).resolve()) and not overlay_path.is_symlink(),'V4 overlay escapes source run')
        need(sha(overlay_path)==overlay['sha256'],'Validated V4 overlay changed after cache cleanup')
    return record


def save_record(folder,record):
    record=dict(record);record['record_sha256']=hashlib.sha256(canonical(record)).hexdigest();save(folder/'storage_prune.json',record)


def verify_archive_files(run,folder,item,native):
    """Called by ordinary production resume: only declared cache absence passes."""
    record=record_body(run,folder,item,native);removed=set(record['removed_native_files']) if record else set()
    for relative,proof in native['files'].items():
        path=safe(folder,relative)
        if not path.exists():need(relative in removed,'Undeclared committed file missing: '+relative)
        else:need(sha(path)==proof['compressed_sha256'],'Committed archive changed: '+relative)
    if record:
        for entry in record['removed_aux_files']:
            path=safe(folder,entry['path'])
            if path.exists():need(sha(path)==entry['sha256'],'Retention auxiliary changed after validation')
    return record


def validation_manifest(run,folder,item,data):
    if data['schema']=='abj_teacher_dataset_tactics_v4':return folder/'dataset/manifest.json'
    need(data['schema']=='abj_teacher_dataset_tactics_v3','Unsupported data schema for pruning')
    derived=run/'training_v4/games'/f'game_{item["index"]:09d}'
    from upgrade_labels import upgrade_game
    upgrade_game(folder/'dataset/manifest.json',derived)
    return derived/'manifest.json'


def validate_training(manifest):
    from training import TeacherDataset
    from make_dataset import load_lines
    # Do not retain millions of row-id arrays across game checks. Each worker
    # owns its own small game dataset; release method LRU instances after use.
    dataset=TeacherDataset(manifest)
    try:
        need(len(dataset.entries)==1,'Prune check expected one training game')
        rows=dataset.game(0);need(rows,'Empty training game')
        # All source rows/masks/observer hashes/tactical labels are checked by
        # game(). Tensorize every row to catch shape/geometry/finite issues.
        import numpy as np
        for i,row in enumerate(rows):
            sample=dataset.sample(i)
            for key,value in sample.items():
                array=np.asarray(value)
                if array.dtype.kind in 'fc':need(np.isfinite(array).all(),'Nonfinite training tensor: '+key)
        roots=[row for row in rows if row['sample_kind']=='actual_root']
        need(len(roots)==dataset.entries[0]['actual_roots'],'Training real-root count differs')
        need(all(row.get('root_targets',{}).get('schema')=='abj_root_labels_v4' for row in roots),'V4 root labels missing before pruning')
        return dict(rows=len(rows),actual_roots=len(roots),sample_sha256=dataset.entries[0]['sha256'],manifest_sha256=sha(manifest),
            v4_overlay_sha256=dataset.entries[0].get('root_overlay',{}).get('sha256'))
    finally:dataset.game.cache_clear()


def keep_reason(run,item,end,folder):
    policy=read(policy_path(run));seed=item['game_seed']
    if seed in policy['protected_game_seeds']:return 'protected_quality_audit_game'
    if not end['valid_terminal'] or item['truncated_games']:return 'truncated_game'
    if end['reason'] not in ['no_legal_move','native_no_capture','native_repetition_1','native_repetition_2','native_repetition_3']:return 'abnormal_terminal'
    if list((folder/'worker_00/traces').glob('*.audit.*')):return 'full_audit_present'
    if int(hashlib.sha256(('abj-retain-v1:'+seed).encode()).hexdigest(),16)%100<policy['keep_percent']:return 'deterministic_one_percent'
    return None


def pack_proofs(folder,proofs):
    rows=[]
    for path in proofs:
        raw=path.read_bytes();rows.append(dict(path=path.relative_to(folder).as_posix(),sha256=hashlib.sha256(raw).hexdigest(),base64=base64.b64encode(raw).decode()))
    path=folder/'storage_proofs.jsonl.zst';tmp=path.with_name(path.name+'.tmp')
    payload=canonical(rows)
    packed=zstd.ZstdCompressor(level=3,write_checksum=True).compress(payload)
    need(zstd.ZstdDecompressor().decompress(packed)==payload,'Proof consolidation roundtrip differs')
    with tmp.open('wb') as stream:stream.write(packed);stream.flush();os.fsync(stream.fileno())
    os.replace(tmp,path)
    # Atomic receipt fsyncs the same containing directory before raw removal.
    return dict(path=path.name,sha256=sha(path),original_proof_files=len(rows))


def allocated(path):
    stat=path.stat();return getattr(stat,'st_blocks',0)*512 or stat.st_size


def prune_committed(run,index,*,_fail_after=None):
    run=Path(run).resolve(strict=True)
    if not enabled(run):return dict(state='DISABLED',index=index)
    receipt=run/'receipts'/f'{index:09d}.json';need(receipt.is_file(),'Uncommitted game must never be pruned')
    item=read(receipt);config=read(run/'config.json');need(item['run_id']==config['run_id'],'Foreign pruning receipt')
    folder=safe(run,item['collection']);need(folder.parent==run/'games','Pruning restricted to published game directory')
    with lock_file(folder/'storage_prune.lock',blocking=False):
        native,data,plan=binding(run,folder,item)
        old=record_body(run,folder,item,native)
        if old and old['phase']=='COMPLETE':
            # Completion is a permission for exact cache absence, never a
            # permission to skip verifying training files and kept archives.
            verify_archive_files(run,folder,item,native)
            from training import TeacherDataset
            manifest=Path(old['training_validation']['manifest'])
            if not manifest.is_absolute():manifest=safe(run,old['training_validation']['manifest'])
            dataset=TeacherDataset(manifest);dataset.game.cache_clear()
            return dict(state='ALREADY_PRUNED',index=index,released_bytes=old['planned_allocated_bytes'])
        from make_dataset import load_lines
        trajectory=folder/'worker_00/traces'/f'game_{item["game_seed"]}.jsonl.zst'
        reason=keep_reason(run,item,load_lines(trajectory)[-1],folder)
        if reason:return dict(state='KEPT',index=index,reason=reason)
        # A new cleanup always reads the original archived root hashes. A
        # resumed PREPARED cleanup permits only its previously declared absence.
        verify_archive_files(run,folder,item,native)
        manifest=validation_manifest(run,folder,item,data);validated=validate_training(manifest)
        validated['manifest']=Path(os.path.relpath(manifest,run)).as_posix()
        if old:record=old
        else:
            proofs=sorted((folder/'worker_00').glob('*.zst.proof.json'))+sorted((folder/'worker_00/traces').glob('*.zst.proof.json'))
            summaries=sorted((folder/'dataset/trace_summaries').glob('*.json'))
            for path in [*proofs,*summaries]:safe(folder,path.relative_to(folder).as_posix())
            metadata=pack_proofs(folder,proofs)
            root_paths=sorted(relative for relative in native['files'] if is_root_cache(relative))
            need(len(root_paths)==native['plies'],'Compact root coverage differs; preserve this game')
            auxiliary=[dict(path=path.relative_to(folder).as_posix(),sha256=sha(path),bytes=path.stat().st_size,allocated_bytes=allocated(path)) for path in [*proofs,*summaries]]
            planned=sum(allocated(safe(folder,relative)) for relative in root_paths)+sum(row['allocated_bytes'] for row in auxiliary)
            record=dict(schema=SCHEMA,phase='PREPARED',game_seed=item['game_seed'],receipt_sha256=hashlib.sha256(canonical(item)).hexdigest(),
                native_manifest_sha256=item['manifest_sha256'],dataset_manifest_sha256=item['dataset_manifest_sha256'],
                removed_native_files=root_paths,removed_aux_files=auxiliary,metadata_archive=metadata,training_validation=validated,
                planned_allocated_bytes=planned,created=time.time(),policy='one_percent_whole_games_plus_exceptions')
            save_record(folder,record)
        # Intent is durable and independently verifiable before the first unlink.
        record_body(run,folder,item,native)
        removed=0;released=0;dirs=set()
        for relative in [*record['removed_native_files'],*(row['path'] for row in record['removed_aux_files'])]:
            path=safe(folder,relative)
            if not path.exists():continue
            expected=native['files'][relative]['compressed_sha256'] if relative in native['files'] else next(row['sha256'] for row in record['removed_aux_files'] if row['path']==relative)
            need(sha(path)==expected,'Prune input changed before deletion')
            released+=allocated(path);path.unlink();removed+=1;dirs.add(path.parent)
            if _fail_after is not None and removed>=_fail_after:raise RuntimeError('Injected interrupted cache cleanup')
        if os.name!='nt':
            for directory in dirs:
                fd=os.open(directory,os.O_RDONLY)
                try:os.fsync(fd)
                finally:os.close(fd)
        record.update(phase='COMPLETE',completed=time.time());save_record(folder,record)
        return dict(state='PRUNED',index=index,removed_files=removed,released_bytes=released,rows=validated['rows'])


def preflight():
    # Fail once before dispatch or deletion if the CPU validation environment
    # is incomplete. Tensor batches and losses retain their lazy torch import.
    from training import TeacherDataset,FULL_TO_COMPACT
    from action_table import action_map
    need(len(action_map())==2550 and FULL_TO_COMPACT.shape==(8100,),'Invalid CPU action table')


def clean_run(run,workers=2):
    preflight()
    run=Path(run).resolve(strict=True);need(1<=workers<=4,'Cleanup workers limited to 1..4')
    from upgrade_labels import no_writers
    no_writers(run);enable(run);config=read(run/'config.json')
    files=sorted((run/'receipts').glob('*.json'));totals=dict(pruned_games=0,kept_games=0,already_pruned_games=0,failed_games=0,released_bytes=0)
    progress=run/'storage_retention/progress.json';stopped=False
    def stop(*unused):
        nonlocal stopped
        stopped=True
    signal.signal(signal.SIGTERM,stop);signal.signal(signal.SIGINT,stop)
    start=time.monotonic();errors=[]
    with lock_file(HERE/'runtime/rolling_start.lock',blocking=False),lock_file(run/'collector.lock',blocking=False),lock_file(run/'storage_retention/cleanup.lock',blocking=False),ThreadPoolExecutor(max_workers=workers) as pool:
        no_writers(run)
        pending={};cursor=0
        while cursor<len(files) or pending:
            while not stopped and cursor<len(files) and len(pending)<workers*2:
                entry=read(files[cursor]);cursor+=1
                need(entry['run_id']==config['run_id'],'Foreign cleanup batch')
                pending[pool.submit(prune_committed,run,entry['index'])]=entry['index']
            if not pending:break
            ready,_=wait(pending,return_when=FIRST_COMPLETED)
            for future in ready:
                index=pending.pop(future)
                try:
                    result=future.result()
                    key={'PRUNED':'pruned_games','KEPT':'kept_games','ALREADY_PRUNED':'already_pruned_games'}[result['state']]
                    totals[key]+=1
                    if result['state']=='PRUNED':totals['released_bytes']+=result['released_bytes']
                except Exception as exc:
                    totals['failed_games']+=1;errors.append(dict(index=index,error=repr(exc)))
                    save(run/'storage_retention/errors'/f'{index:09d}.json',errors[-1]);print('PRESERVED_OR_RESUMABLE',index,repr(exc),flush=True)
            count=sum(totals[k] for k in ['pruned_games','kept_games','already_pruned_games','failed_games'])
            if count%64<len(ready) or not pending:
                state=dict(state='DRAINING' if stopped else 'RUNNING',total_games=len(files),processed_games=count,seconds=time.monotonic()-start,**totals)
                save(progress,state);print('CACHE_CLEANUP',state,flush=True)
    result=dict(state='STOPPED' if stopped else 'COMPLETE_WITH_ERRORS' if errors else 'COMPLETE',total_games=len(files),seconds=time.monotonic()-start,**totals)
    save(progress,result);return result


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--run',type=Path);parser.add_argument('--workers',type=int,default=2)
    parser.add_argument('--preflight',action='store_true');args=parser.parse_args()
    if args.preflight:
        preflight();print('CPU_VALIDATION_READY numpy+zstandard; model import not required',flush=True)
    else:
        if args.run is None:parser.error('--run is required for cleanup')
        result=clean_run(args.run,args.workers);print(json.dumps(result,indent=2),flush=True)
        if result['state']!='COMPLETE':sys.exit(1)
