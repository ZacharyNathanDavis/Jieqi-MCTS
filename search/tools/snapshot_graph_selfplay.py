"""Copy only complete, atomically committed games into a trainable snapshot."""
import argparse
import gzip
import hashlib
import json
import shutil
from pathlib import Path

from produce_graph_selfplay import atomic_json


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--stop-reason', choices=('USER_REQUEST', 'DEADLINE'), required=True)
    args = parser.parse_args()
    source = args.source.resolve()
    out = args.out.resolve()
    if out.exists():
        parser.error(f'output already exists: {out}')
    source_plan = json.loads((source / 'plan.json').read_text(encoding='utf-8'))
    source_status = json.loads((source / 'status.json').read_text(encoding='utf-8'))
    if source_status.get('failures'):
        parser.error('source collection has failures; refusing to snapshot')
    out.mkdir(parents=True)
    game_ids = []
    source_shards = sorted(source.glob('game_*.jsonl.gz'))
    for shard in source_shards:
        with gzip.open(shard, 'rt', encoding='utf-8') as stream:
            header = json.loads(stream.readline())
            gid = int(header['gid'])
            if (shard.name != f'game_{gid:06d}.jsonl.gz'
                    or header.get('result') not in (1, 2, 3)
                    or int(header.get('plies', 0)) < 1
                    or not 0 <= gid < int(source_plan['games'])):
                parser.error(f'invalid completed game shard: {shard.name}')
        if gid in game_ids:
            parser.error(f'duplicate game ID: {gid}')
        shutil.copy2(shard, out / shard.name)
        game_ids.append(gid)
    if not game_ids:
        parser.error('no complete game shards found')
    game_ids.sort()
    if source_status.get('state') == 'RUNNING':
        if args.stop_reason != 'USER_REQUEST':
            parser.error('cannot finalize a running source as a deadline stop')
        source_status = {
            **source_status, 'state': 'STOPPED_BY_USER',
            'completed': len(game_ids), 'games': len(game_ids),
            'target_games': int(source_plan['games']), 'failures': [],
            'stop_reason': 'USER_REQUEST',
        }
        atomic_json(source / 'summary.json', source_status)
        atomic_json(source / 'status.json', source_status)
    elif source_status.get('state') not in ('STOPPED_BY_USER', 'STOPPED_AT_DEADLINE', 'COMPLETE'):
        parser.error(f"source state cannot be snapshotted: {source_status.get('state')}")
    plan = dict(source_plan)
    plan.update({
        'schema': 'jieqi_graph_selfplay_snapshot_v1',
        'games': len(game_ids),
        'game_ids': game_ids,
        'snapshot_of': str(source),
        'snapshot_source_plan_sha256': sha256(source / 'plan.json'),
        'snapshot_source_status_sha256': sha256(source / 'status.json'),
        'snapshot_stop_reason': args.stop_reason,
        'source_collection_state': source_status.get('state'),
    })
    summary = {
        'state': 'COMPLETE', 'games': len(game_ids), 'target_games': len(game_ids),
        'failures': [], 'stop_reason': args.stop_reason,
        'stop_at': source_plan.get('stop_at'),
        'snapshot_of': str(source),
        'source_collection_state': source_status.get('state'),
        'model_sha256': source_plan['model_sha256'],
        'engine_sha256': source_plan['engine_sha256'],
        'rulespec_sha256': source_plan['rulespec_sha256'],
    }
    atomic_json(out / 'plan.json', plan)
    atomic_json(out / 'summary.json', summary)
    atomic_json(out / 'status.json', summary)
    print(json.dumps({'snapshot': str(out), 'games': len(game_ids),
                      'game_id_min': min(game_ids), 'game_id_max': max(game_ids),
                      'source_state': source_status.get('state')}, indent=2))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
