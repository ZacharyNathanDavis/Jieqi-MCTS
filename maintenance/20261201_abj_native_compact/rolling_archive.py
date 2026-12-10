"""Durable per-file compression; safe with concurrent scans and crash recovery."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import hashlib, os, time
import zstandard as zstd
from runtime_support import read, save
from trace_data import sha, need


def unpack_hash(path):
    digest=hashlib.sha256(); size=0
    with Path(path).open('rb') as source, zstd.ZstdDecompressor().stream_reader(source) as stream:
        for block in iter(lambda: stream.read(1048576), b''):
            digest.update(block); size+=len(block)
    return digest.hexdigest(), size


def archive(raw):
    raw=Path(raw); packed=raw.with_name(raw.name+'.zst')
    proof_path=packed.with_name(packed.name+'.proof.json')
    if packed.exists():
        h,size=unpack_hash(packed)
        proof=dict(raw_sha256=h,raw_bytes=size,compressed_sha256=sha(packed),compressed_bytes=packed.stat().st_size)
        if proof_path.exists():need(read(proof_path)==proof,'Existing archive proof changed: '+str(packed))
        if raw.exists():need(sha(raw)==h and raw.stat().st_size==size,'Raw/archive mismatch: '+str(raw))
    else:
        need(raw.is_file(),'Missing archive input: '+str(raw))
        h=sha(raw);size=raw.stat().st_size;tmp=packed.with_name(packed.name+'.rolling.tmp')
        with raw.open('rb') as source,tmp.open('wb') as target:
            zstd.ZstdCompressor(level=3,write_checksum=True).copy_stream(source,target)
            target.flush();os.fsync(target.fileno())
        need(unpack_hash(tmp)==(h,size),'Archive roundtrip mismatch')
        os.replace(tmp,packed)
        proof=dict(raw_sha256=h,raw_bytes=size,compressed_sha256=sha(packed),compressed_bytes=packed.stat().st_size)
    # Durable archive and receipt precede removal of the exact redundant input.
    save(proof_path,proof)
    if raw.exists():
        need(sha(raw)==proof['raw_sha256'],'Raw changed during compression')
        raw.unlink()
    return packed,proof


class ArchivePool:
    def __init__(self,workers=4):
        self.pool=ThreadPoolExecutor(max_workers=workers);self.limit=workers*2;self.pending={}

    def tick(self,folders):
        for path,future in list(self.pending.items()):
            if future.done():future.result();del self.pending[path]
        candidates=[]
        for folder in folders:
            for pattern in ['*.jqc','game_*.jsonl','*.jqt']:
                for path in (folder/'worker_00/traces').glob(pattern):
                    if path in self.pending:continue
                    try:size=path.stat().st_size
                    except FileNotFoundError:continue
                    candidates.append(('.audit.' in path.name,size,path))
        for _,_,path in sorted(candidates):
            if len(self.pending)>=self.limit:break
            self.pending[path]=self.pool.submit(archive,path)

    def ready(self,folder):
        return not any(folder in path.parents for path in self.pending) and not any(
            any((folder/'worker_00/traces').glob(pattern)) for pattern in ['*.jqc','*.jqt','game_*.jsonl'])

    def close(self):self.pool.shutdown(wait=True)


def seal_collection(folder):
    """Reconstruct receipts from actual archives; also repairs a stopped batch."""
    folder=Path(folder);plan=read(folder/'plan.json');proofs={};games=[];seen=set();roots=0
    expected={str(s) for worker in plan['worker_plan'] for s in worker['actual_game_seeds']}
    for worker in sorted(folder.glob('worker_*')):
        need(not list((worker/'traces').glob('*.partial')),'Incomplete native files retained; cannot seal whole collection')
        # Native outputs must be closed before this function is called.
        for pattern in ['*.jqc','*.jqt','game_*.jsonl']:
            for raw in (worker/'traces').glob(pattern):archive(raw)
        for name in ['data.records.bin','data.policy.bin','data.games.jsonl']:
            raw=worker/name
            need(raw.exists() or raw.with_name(name+'.zst').exists(),'Missing native fixed records: '+str(raw))
            archive(raw)
        for packed in sorted(worker.rglob('*.zst')):
            if 'dataset' in packed.relative_to(folder).parts:continue
            _,proof=archive(packed.with_name(packed.name[:-4]));proofs[packed.relative_to(folder).as_posix()]=proof
        for path in sorted((worker/'traces').glob('game_*.jsonl.zst')):
            with path.open('rb') as source,zstd.ZstdDecompressor().stream_reader(source) as stream:
                rows=[__import__('json').loads(line) for line in stream.read().splitlines()]
            need(rows[0]['type']=='game_start' and rows[-1]['type']=='game_end','Incomplete actual trajectory')
            seed=str(rows[0]['seed']);need(seed not in seen and seed in expected,'Unexpected/duplicate game seed');seen.add(seed)
            need(all(r['type']=='ply' and r['ply']==i for i,r in enumerate(rows[1:-1])),'Gapped actual trajectory')
            for row in rows[1:-1]:
                if row['trace']:need((path.parent/(row['trace']+'.zst')).is_file(),'Missing completed root')
                else:need(row['random'],'Unsearched non-random move')
            games.append(rows[-1]);roots+=len(rows)-2
    need(seen==expected and len(games)==plan['games'],'Completed games differ from seed plan')
    result=dict(schema='abj_fulltrace_archive_v1',state='COMPLETE',plan_sha256=sha(folder/'plan.json'),games=len(games),plies=roots,
                valid_terminal_games=sum(bool(g['valid_terminal']) for g in games),
                truncated_games=sum(not g['valid_terminal'] for g in games),files=proofs,
                raw_bytes=sum(p['raw_bytes'] for p in proofs.values()),compressed_bytes=sum(p['compressed_bytes'] for p in proofs.values()),
                seeds_unique=True,training_started=False)
    save(folder/'manifest.json',result);return result
