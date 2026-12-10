#!/usr/bin/env python3
"""Produce ABJ self-play records and aligned top-K search-score labels until a deadline."""
import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import queue
import re
import shutil
import subprocess
import threading
import time

from convert_abj_records_to_network_v2 import ABJ_RECORD, game_groups, validate_game
from abj_teacher_runtime import teacher_paths, weight_filename


POLICY_CANDIDATES = 4
POLICY_RECORD_BYTES = 1 + POLICY_CANDIDATES * 4


def timestamp():
    return datetime.now(timezone.utc).isoformat()


def save_json(path, data):
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(data, indent=2), encoding='utf-8')
    temporary.replace(path)


def sha256(path):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def verify_raw(path, expected_games, expected_records):
    if path.stat().st_size != expected_records * ABJ_RECORD.size:
        raise ValueError('completion record count does not match raw bytes')
    stats = Counter()
    with path.open('rb') as source:
        for group in game_groups(source, expected_records):
            winner, _ = validate_game(group)
            stats['games'] += 1
            stats['records'] += len(group)
            stats['draws' if winner is None else 'red_wins' if winner == 0 else 'black_wins'] += 1
    if stats['games'] != expected_games:
        raise ValueError('completed game count differs from requested shard size')
    return dict(stats)


def verify_policy(raw_path, policy_path, expected_records, topk):
    if policy_path.stat().st_size != expected_records * POLICY_RECORD_BYTES:
        raise ValueError('policy sidecar count does not match raw record count')
    candidates_seen = Counter()
    with raw_path.open('rb') as raw, policy_path.open('rb') as policy:
        for index in range(expected_records):
            record = raw.read(ABJ_RECORD.size)
            sidecar = policy.read(POLICY_RECORD_BYTES)
            if len(record) != ABJ_RECORD.size or len(sidecar) != POLICY_RECORD_BYTES:
                raise ValueError(f'truncated record pair at index {index}')
            chosen = ABJ_RECORD.unpack(record)[107]
            count = sidecar[0]
            if not 1 <= count <= topk:
                raise ValueError(f'invalid policy candidate count {count} at index {index}')
            moves = [int.from_bytes(sidecar[1 + 4 * rank:3 + 4 * rank], 'little')
                     for rank in range(count)]
            if moves[0] != chosen:
                raise ValueError(f'policy first move disagrees with ABJ record at index {index}')
            if len(set(moves)) != len(moves):
                raise ValueError(f'duplicate policy candidates at index {index}')
            candidates_seen[count] += 1
        if raw.read(1) or policy.read(1):
            raise ValueError('unexpected trailing bytes in aligned output')
    return {str(count): seen for count, seen in sorted(candidates_seen.items())}


def compress_and_verify(zstd, raw_path, compressed_path):
    raw_hash = sha256(raw_path)
    if zstd == 'python-zstandard':
        import zstandard
        temporary=compressed_path.with_suffix(compressed_path.suffix+'.tmp')
        with raw_path.open('rb') as src,temporary.open('wb') as dst:
            zstandard.ZstdCompressor(level=3,write_checksum=True).copy_stream(src,dst)
        check=hashlib.sha256()
        with temporary.open('rb') as src,zstandard.ZstdDecompressor().stream_reader(src) as decoded:
            while block:=decoded.read(4*1024*1024):check.update(block)
        if check.hexdigest()!=raw_hash:
            raise ValueError('compressed round-trip hash mismatch; raw retained')
        temporary.replace(compressed_path)
    else:
        subprocess.run([zstd, '-T0', '-3', '--check', '-f', str(raw_path), '-o', str(compressed_path)],
                       check=True, stdout=subprocess.DEVNULL,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
        subprocess.run([zstd, '-t', '--quiet', str(compressed_path)], check=True,
                       creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
    compressed_hash = sha256(compressed_path)
    raw_path.unlink()
    return raw_hash, compressed_hash, compressed_path.stat().st_size


def compress_excluded_partial(zstd, path):
    if not path.exists():
        return None
    compressed = path.with_suffix(path.suffix + '.zst')
    raw_hash, compressed_hash, size = compress_and_verify(zstd, path, compressed)
    return {
        'path': compressed.name, 'raw_sha256': raw_hash,
        'compressed_sha256': compressed_hash, 'compressed_bytes': size,
    }


def main():
    parser = argparse.ArgumentParser()
    default_engine, default_weights = teacher_paths(producer=True)
    parser.add_argument('--engine', type=Path, default=default_engine)
    parser.add_argument('--weights', type=Path, default=default_weights)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--until', required=True, help='ISO datetime including UTC offset')
    parser.add_argument('--nodes', type=int, default=5120)
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--shard-games', type=int, default=1000)
    parser.add_argument('--seed-base', type=int, required=True)
    parser.add_argument('--policy-topk', type=int, default=3)
    parser.add_argument('--disk-reserve-mb', type=int, default=1024)
    parser.add_argument('--zstd', default='zstd')
    parser.add_argument('--python-zstd',action='store_true',help='compress and verify in-process; requires zstandard')
    parser.add_argument('--resume',action='store_true',help='resume a checked manifest; refuse unpublished shard collisions')
    parser.add_argument('--deadline-policy', choices=('interrupt','finish-shard'), default='interrupt',
                        help='finish-shard stops scheduling new shards at deadline and finishes the active small shard')
    args = parser.parse_args()
    deadline = datetime.fromisoformat(args.until)
    if deadline.tzinfo is None or deadline.timestamp() <= time.time():
        parser.error('deadline must be in the future and include a timezone')
    if min(args.nodes, args.workers, args.shard_games, args.disk_reserve_mb) <= 0:
        parser.error('budgets and disk reserve must be positive')
    if not 1 <= args.policy_topk <= POLICY_CANDIDATES:
        parser.error(f'policy-topk must be between 1 and {POLICY_CANDIDATES}')
    source_engine, source_weights = args.engine.resolve(), args.weights.resolve()
    if not source_engine.is_file() or not source_weights.is_file():
        parser.error('ABJ engine and network files must exist')
    zstd = 'python-zstandard' if args.python_zstd else shutil.which(args.zstd)
    if args.python_zstd:
        __import__('zstandard')
    if not zstd:
        parser.error(f'zstd executable not found: {args.zstd}')
    run = args.out.resolve()
    if not args.resume:
        run.mkdir(parents=True, exist_ok=False)
    engine, weights = run / 'abjchess.exe', run / weight_filename(source_weights)
    if not args.resume:
        shutil.copy2(source_engine, engine)
        shutil.copy2(source_weights, weights)
    state = {
        'status': 'RUNNING', 'started_utc': timestamp(), 'deadline': deadline.isoformat(),
        'supervisor_pid': __import__('os').getpid(), 'nodes': args.nodes,
        'workers': args.workers, 'max_ply': 400, 'random_opening_plies': 0,
        'policy_topk': args.policy_topk,
        'record_format': 'ABJ TrainRecord: 112 bytes; PolicyRecord: 17 bytes, top-K root search scores',
        'compression': 'zstd level 3 with frame checksum; each shard tested before raw removal',
        'seed_base': args.seed_base, 'rules': 'ABJ teacher rules; not certified equivalent to project rules',
        'engine_sha256': sha256(engine), 'weights_sha256': sha256(weights),
        'completed_games': 0, 'completed_records': 0, 'raw_bytes': 0,
        'compressed_bytes': 0, 'red_wins': 0, 'black_wins': 0, 'draws': 0, 'shards': [],
        'deadline_policy': ('Stop scheduling at deadline; validate and compress the active shard before exit.'
                            if args.deadline_policy == 'finish-shard' else
                            'Kill only the active child at deadline; unpublished partial shard is excluded.'),
    }
    if args.resume:
        previous=json.loads((run/'manifest.json').read_text(encoding='utf-8'))
        for key in ('nodes','workers','seed_base','policy_topk','max_ply','deadline','engine_sha256','weights_sha256'):
            if state[key]!=previous[key]:raise ValueError('resume identity changed: '+key)
        if sha256(source_engine)!=previous['engine_sha256'] or sha256(source_weights)!=previous['weights_sha256']:
            raise ValueError('resume source engine/weights changed')
        for shard in previous['shards']:
            for kind in ('raw','policy'):
                if sha256(run/shard[kind+'_path'])!=shard[kind+'_compressed_sha256']:
                    raise ValueError('published shard hash changed')
        previous.setdefault('resume_history',[]).append({'at':timestamp(),'previous_status':previous['status'],
            'previous_error':previous.get('error'),'previous_pid':previous.get('supervisor_pid')})
        previous.update(status='RUNNING',supervisor_pid=state['supervisor_pid'])
        for key in ('error','finished_utc','stop_reason'):previous.pop(key,None)
        state=previous
    state['compression_backend']='python-zstandard' if args.python_zstd else 'zstd-cli'
    active = None
    stop = threading.Event()
    guard = threading.Lock()

    def cutoff():
        stop.set()
        with guard:
            if args.deadline_policy == 'interrupt' and active is not None and active.poll() is None:
                active.kill()

    watchdog = threading.Timer(max(0, deadline.timestamp() - time.time()), cutoff)
    watchdog.daemon = True
    watchdog.start()
    prior_elapsed=state.get('elapsed_seconds',0) if args.resume else 0
    started = time.monotonic()-prior_elapsed
    save_json(run / 'status.json', state)
    save_json(run / 'manifest.json', state)
    try:
        shard_index = max((s['index'] for s in state['shards']),default=-1)+1
        while not stop.is_set():
            remaining = deadline.timestamp() - time.time()
            if remaining < 3:
                state['stop_reason'] = 'DEADLINE'
                break
            rate = state['completed_games'] / max(1, time.monotonic() - started) if shard_index else 20.0
            games = min(args.shard_games, max(1, int((remaining - 2) * rate * 0.65)))
            free = shutil.disk_usage(run).free
            upper_bound = games * 400 * (ABJ_RECORD.size + POLICY_RECORD_BYTES)
            if free < args.disk_reserve_mb * 1024**2 + upper_bound:
                state['stop_reason'] = 'DISK_RESERVE'
                break
            seed = (args.seed_base + shard_index * 1000003) % 2147483647
            raw_partial = run / f'shard_{shard_index:05d}.partial.records.bin'
            policy_partial = run / f'shard_{shard_index:05d}.partial.policy.bin'
            raw_output = run / f'shard_{shard_index:05d}.records.bin'
            policy_output = run / f'shard_{shard_index:05d}.policy.bin'
            if any(run.glob(f'shard_{shard_index:05d}*')):
                raise FileExistsError('unpublished shard exists; recover or preserve it before resume')
            command = (f'selfplay games {games} nodes {args.nodes} threads {args.workers} '
                       f'seed {seed} random 0 hash 1 maxply 400 '
                       f'policyout {policy_partial.name} policytopk {args.policy_topk} '
                       f'evalfile {weights.name} out {raw_partial.name}')
            state['active'] = {'shard': shard_index, 'seed': seed, 'games': games, 'command': command}
            save_json(run / 'status.json', state)
            begin = time.monotonic()
            with guard:
                if stop.is_set():
                    break
                active = subprocess.Popen(
                    [str(engine)], cwd=run, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT, text=True, encoding='utf-8', errors='replace',
                    creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0),
                )
                process = active
            state['active']['pid'] = process.pid
            save_json(run / 'status.json', state)
            process.stdin.write(command + '\nquit\n')
            process.stdin.close()
            lines = queue.Queue()

            def read_stdout():
                for line in process.stdout:
                    lines.put(line)
                lines.put(None)

            reader = threading.Thread(target=read_stdout, daemon=True)
            reader.start()
            completed = None
            loaded, errors = False, []
            with (run / f'shard_{shard_index:05d}.log').open('w', encoding='utf-8') as log:
                while True:
                    try:
                        line = lines.get(timeout=0.25)
                    except queue.Empty:
                        if time.time() >= deadline.timestamp():
                            cutoff()
                        continue
                    if line is None:
                        break
                    log.write(line)
                    log.flush()
                    loaded |= f'selfplay: loaded {weights.name}' in line
                    if any(x in line.lower() for x in ('apply failed', 'cannot load', 'cannot open', 'error')):
                        errors.append(line.strip())
                    progress = re.search(r'selfplay games (\d+).*?records (\d+)', line)
                    if progress:
                        state['active'].update(games_reported=int(progress[1]), records_reported=int(progress[2]))
                        state['heartbeat_utc'] = timestamp()
                        save_json(run / 'status.json', state)
                    match = re.search(r'selfplay done (\d+) games, (\d+) records', line)
                    if match:
                        completed = (int(match[1]), int(match[2]))
            returncode = process.wait(timeout=5)
            with guard:
                active = None
            if returncode or not loaded or errors or completed is None:
                if stop.is_set():
                    state['excluded_partial'] = {
                        'raw': compress_excluded_partial(zstd, raw_partial),
                        'policy': compress_excluded_partial(zstd, policy_partial),
                        'reason': 'deadline interrupted shard; excluded from valid shards',
                    }
                    state['stop_reason'] = 'DEADLINE'
                    break
                raise RuntimeError(f'ABJ shard failed: exit={returncode}, errors={errors}')
            if completed[0] != games:
                raise ValueError('ABJ reported an unexpected game count')
            stats = verify_raw(raw_partial, games, completed[1])
            policy_counts = verify_policy(raw_partial, policy_partial, completed[1], args.policy_topk)
            raw_bytes = raw_partial.stat().st_size
            policy_bytes = policy_partial.stat().st_size
            raw_hash, raw_zst_hash, raw_zst_bytes = compress_and_verify(
                zstd, raw_partial, raw_output.with_suffix(raw_output.suffix + '.zst'))
            policy_hash, policy_zst_hash, policy_zst_bytes = compress_and_verify(
                zstd, policy_partial, policy_output.with_suffix(policy_output.suffix + '.zst'))
            receipt = {
                'index': shard_index, 'seed': seed, 'games': games, 'records': completed[1],
                'raw_path': raw_output.name + '.zst', 'policy_path': policy_output.name + '.zst',
                'command': command, **stats, 'policy_candidate_counts': policy_counts,
                'raw_bytes': raw_bytes, 'policy_bytes': policy_bytes,
                'compressed_bytes': raw_zst_bytes + policy_zst_bytes,
                'raw_sha256': raw_hash, 'policy_sha256': policy_hash,
                'raw_compressed_sha256': raw_zst_hash, 'policy_compressed_sha256': policy_zst_hash,
                'seconds': time.monotonic() - begin, 'completed_utc': timestamp(),
            }
            save_json(run / f'shard_{shard_index:05d}.json', receipt)
            state['shards'].append(receipt)
            state['completed_games'] += games
            state['completed_records'] += completed[1]
            state['raw_bytes'] += raw_bytes + policy_bytes
            state['compressed_bytes'] += receipt['compressed_bytes']
            for key in ('red_wins', 'black_wins', 'draws'):
                state[key] += stats.get(key, 0)
            state.pop('active', None)
            state['elapsed_seconds'] = time.monotonic() - started
            save_json(run / 'status.json', state)
            save_json(run / 'manifest.json', state)
            print(json.dumps({'games': state['completed_games'], 'records': state['completed_records'],
                              'raw_bytes': state['raw_bytes'], 'compressed_bytes': state['compressed_bytes'],
                              'remaining_seconds': round(deadline.timestamp() - time.time(), 1)}), flush=True)
            shard_index += 1
        state['status'] = 'COMPLETE'
        state.setdefault('stop_reason', 'DEADLINE')
    except BaseException as exc:
        state['status'] = 'FAILED'
        state['error'] = repr(exc)
        raise
    finally:
        cutoff()
        watchdog.cancel()
        state.pop('active', None)
        state['finished_utc'] = timestamp()
        state['elapsed_seconds'] = time.monotonic() - started
        save_json(run / 'status.json', state)
        save_json(run / 'manifest.json', state)
    print(json.dumps(state, indent=2), flush=True)


if __name__ == '__main__':
    main()
