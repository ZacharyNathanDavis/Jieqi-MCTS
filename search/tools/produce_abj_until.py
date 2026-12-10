#!/usr/bin/env python3
"""Produce validated raw ABJ shards until an explicit timezone-aware deadline."""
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
    parser.add_argument('--disk-reserve-mb', type=int, default=1024)
    args = parser.parse_args()
    deadline = datetime.fromisoformat(args.until)
    if deadline.tzinfo is None or deadline.timestamp() <= time.time():
        parser.error('deadline must be in the future and include a timezone')
    if min(args.nodes, args.workers, args.shard_games, args.disk_reserve_mb) <= 0:
        parser.error('budgets and disk reserve must be positive')
    run = args.out.resolve()
    run.mkdir(parents=True, exist_ok=False)
    engine, weights = run / 'abjchess.exe', run / weight_filename(args.weights)
    shutil.copy2(args.engine.resolve(), engine)
    shutil.copy2(args.weights.resolve(), weights)
    state = {
        'status': 'RUNNING', 'started_utc': timestamp(), 'deadline': deadline.isoformat(),
        'supervisor_pid': __import__('os').getpid(), 'nodes': args.nodes,
        'workers': args.workers, 'max_ply': 400, 'random_opening_plies': 0,
        'seed_base': args.seed_base, 'storage': 'ABJ raw 112-byte records; no float expansion',
        'engine_sha256': sha256(engine), 'weights_sha256': sha256(weights),
        'completed_games': 0, 'completed_records': 0, 'raw_bytes': 0,
        'red_wins': 0, 'black_wins': 0, 'draws': 0, 'shards': [],
        'rules': 'ABJ teacher rules; not certified equivalent to project rules',
        'deadline_policy': 'Kill only the active child at deadline; unpublished partial shard is excluded.',
    }
    active = None
    stop = threading.Event()
    guard = threading.Lock()

    def cutoff():
        stop.set()
        with guard:
            if active is not None and active.poll() is None:
                active.kill()

    watchdog = threading.Timer(max(0, deadline.timestamp() - time.time()), cutoff)
    watchdog.daemon = True
    watchdog.start()
    started = time.monotonic()
    save_json(run / 'status.json', state)
    save_json(run / 'manifest.json', state)
    try:
        shard_index = 0
        while not stop.is_set():
            remaining = deadline.timestamp() - time.time()
            if remaining < 2:
                state['stop_reason'] = 'DEADLINE'
                break
            # Conservative size near the deadline, using observed end-to-end rate.
            rate = state['completed_games'] / max(1, time.monotonic() - started) if shard_index else 20.0
            games = min(args.shard_games, max(1, int((remaining - 1) * rate * 0.7)))
            free = shutil.disk_usage(run).free
            if free < args.disk_reserve_mb * 1024**2 + games * 400 * 112:
                state['stop_reason'] = 'DISK_RESERVE'
                break
            seed = (args.seed_base + shard_index * 1000003) % 2147483647
            partial = run / f'shard_{shard_index:05d}.partial.bin'
            output = run / f'shard_{shard_index:05d}.bin'
            command = (f'selfplay games {games} nodes {args.nodes} threads {args.workers} '
                       f'seed {seed} random 0 hash 1 maxply 400 '
                       f'evalfile {weights.name} out {partial.name}')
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
                    state['excluded_partial'] = {'path': partial.name, 'reason': 'deadline interrupted shard'}
                    state['stop_reason'] = 'DEADLINE'
                    break
                raise RuntimeError(f'ABJ shard failed: exit={returncode}, errors={errors}')
            if completed[0] != games:
                raise ValueError('ABJ reported an unexpected game count')
            stats = verify_raw(partial, games, completed[1])
            partial.rename(output)
            receipt = {
                'index': shard_index, 'seed': seed, 'path': output.name,
                'command': command, **stats, 'bytes': output.stat().st_size,
                'sha256': sha256(output), 'seconds': time.monotonic() - begin,
                'completed_utc': timestamp(),
            }
            save_json(run / f'shard_{shard_index:05d}.json', receipt)
            state['shards'].append(receipt)
            state['completed_games'] += games
            state['completed_records'] += completed[1]
            state['raw_bytes'] += receipt['bytes']
            for key in ('red_wins', 'black_wins', 'draws'):
                state[key] += stats.get(key, 0)
            state.pop('active', None)
            state['elapsed_seconds'] = time.monotonic() - started
            save_json(run / 'status.json', state)
            save_json(run / 'manifest.json', state)
            print(json.dumps({'games': state['completed_games'], 'records': state['completed_records'],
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
