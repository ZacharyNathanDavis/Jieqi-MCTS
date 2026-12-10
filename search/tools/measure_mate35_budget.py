"""Measure Graph/Chance root allocation at the missed mate in game 17."""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import re
import statistics
import time

from graph_runtime import UciProcess


ROOT = Path(__file__).resolve().parents[2]
GAME = ROOT / 'search/experiments/cnn_v2_pika_screen_chancefix_20261113/game_017.json'
DEFAULT_ENGINE = ROOT / 'search/cnn_v2_build_20261113/jieqi_root_policy.exe'
DEFAULT_MODEL = ROOT / 'search/experiments/abj_cnn_v2_nodes5120_8threads_20261113/training_policy_retry_20261113/cnn128x6_lambda07_policy.onnx'
DEFAULT_RULES = ROOT / 'search/rulespec.yaml'


def parse_fields(line):
    return dict(token.split('=', 1) for token in line.split()[1:] if '=' in token)


def save(path, obj):
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    temporary.replace(path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--engine', type=Path, default=DEFAULT_ENGINE)
    parser.add_argument('--model', type=Path, default=DEFAULT_MODEL)
    parser.add_argument('--rulespec', type=Path, default=DEFAULT_RULES)
    parser.add_argument('--budgets', default='968,1936,3872,7744,15488')
    parser.add_argument('--seeds', type=int, default=6)
    parser.add_argument('--batch-rounds', type=int, default=32,
                        help='Graph/Chance simulations selected between NN batches')
    parser.add_argument('--joint-batch-buckets', action='store_true',
                        help='pad network-v2 batches to fixed CUDA-friendly buckets')
    parser.add_argument('--joint-batch-buckets-12', action='store_true',
                        help='use the candidate bucket set with an additional batch-12 bucket')
    parser.add_argument('--warmup-joint-batches', action='store_true',
                        help='warm exact network-v2 batch shapes 1..32 before search')
    parser.add_argument('--ort-io-binding', action='store_true',
                        help='use persistent ORT IO binding for joint network outputs')
    parser.add_argument('--seed-offset', type=int, default=0,
                        help='first offset from the original arena search seed')
    parser.add_argument('--timeout', type=int, default=600,
                        help='seconds allowed for one graph decision')
    args = parser.parse_args()
    budgets = [int(x) for x in args.budgets.split(',')]
    if not budgets or min(budgets) < 1 or args.seeds < 1 or args.batch_rounds < 1:
        parser.error('budgets, seed count, and batch rounds must be positive')
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    game = json.loads(GAME.read_text(encoding='utf-8'))
    if not game['replay']['passed'] or len(game['moves']) != 136:
        raise ValueError('expected the independently replayed 136-ply game 17')
    input_files = {'engine': args.engine.resolve(), 'model': args.model.resolve(),
                   'rulespec': args.rulespec.resolve()}
    config = {
        'game': str(GAME), 'game_id': game['game_id'], 'game_seed': game['seed'],
        'target_ply': 69, 'position_side': 'black', 'missed_mate': 'e1e0',
        'actual_move': game['moves'][69], 'budgets': budgets, 'seeds': args.seeds,
        'seed_values': [game['search_seed'] + args.seed_offset + offset
                        for offset in range(args.seeds)],
        'batch_rounds': args.batch_rounds,
        'joint_batch_buckets': args.joint_batch_buckets or args.joint_batch_buckets_12,
        'joint_batch_buckets_12': args.joint_batch_buckets_12,
        'warmup_joint_batches': args.warmup_joint_batches,
        'ort_io_binding': args.ort_io_binding,
        'engine_args': ['--graph-chance', '--worlds', '1', '--graph-depth', '16',
                        '--batch-rounds', str(args.batch_rounds), '--network-v2'],
        'cuda_required': True, 'frozen_production_files_modified': False,
        'started_utc': datetime.now(timezone.utc).isoformat(),
        'inputs': {name: str(path) for name, path in input_files.items()},
    }
    save(out / 'config.json', config)
    rows = []
    prefix = game['moves'][:69]
    try:
        for budget in budgets:
            for search_seed in config['seed_values']:
                args_engine = [
                    '--model', input_files['model'], '--rulespec', input_files['rulespec'],
                    '--graph-chance', '--worlds', '1', '--sims', str(budget),
                    '--graph-depth', '16', '--batch-rounds', str(args.batch_rounds), '--seed', '1',
                    '--network-v2',
                ]
                if args.joint_batch_buckets_12:
                    args_engine.append('--joint-batch-buckets-12')
                elif args.joint_batch_buckets:
                    args_engine.append('--joint-batch-buckets')
                if args.warmup_joint_batches:
                    args_engine.append('--warmup-joint-batches')
                if args.ort_io_binding:
                    args_engine.append('--ort-io-binding')
                process = UciProcess(input_files['engine'], args_engine, cwd=ROOT,
                                     name=f'mate35-{budget}-{search_seed}')
                try:
                    uci = process.command('uci', 'uciok', timeout=120)
                    backend = next((line for line in [*process.tail, *uci]
                                    if '[jieqi_uci] cuda_ep=' in line), '')
                    if 'cuda_ep=1' not in backend:
                        raise RuntimeError(f'expected CUDA inference: {backend}')
                    process.command('isready', 'readyok', timeout=120)
                    contract = process.command('jqconfig', 'config ', timeout=30)
                    line = next((x for x in contract if x.startswith('config ')), None)
                    if line is None:
                        raise RuntimeError('engine omitted effective search config')
                    effective = parse_fields(line)
                    expected = {'network_v2': '1', 'graph_chance': '1', 'worlds': '1',
                                'sims': str(budget), 'graph_depth': '16',
                                'graph_recursive_q': '1', 'truth_only': '0',
                                'joint_buckets': '1' if (args.joint_batch_buckets or
                                                          args.joint_batch_buckets_12) else '0',
                                'joint_bucket_12': '1' if args.joint_batch_buckets_12 else '0'}
                    if any(effective.get(k) != v for k, v in expected.items()):
                        raise RuntimeError(f'config mismatch: {effective}; expected {expected}')
                    process.command(f'jqseed {game["seed"]}', 'ok seed', timeout=30)
                    for ply, move in enumerate(prefix):
                        reply = process.command('jqapply ' + move, 'apply ', timeout=30)[-1]
                        if not reply.startswith('apply ok ') or f'ply={ply + 1}' not in reply.split():
                            raise ValueError(f'history replay failed at ply {ply}: {reply}')
                    fen = process.command('jqteacherfen black', 'teacherfen ', timeout=30)[-1]
                    if fen[len('teacherfen '):] != '5k2x/9/4b4/6x2/8p/6P2/3a3pX/4P2PP/4r4/1XXKBr2X b C1P1N1B1c1n1 0 35':
                        raise ValueError(f'root observer mismatch: {fen}')
                    process.command(f'jqsearchseed {search_seed}', 'ok searchseed', timeout=30)
                    # Time only the search decision. Process startup, model
                    # loading, and optional exact-shape warmup are one-time
                    # initialization costs and must not be mixed into this
                    # per-decision measurement.
                    started = time.monotonic()
                    lines = process.command('jqdecide', 'bestmove ', timeout=args.timeout)
                    roots = []
                    for raw in lines:
                        if raw.startswith('rootstat '):
                            fields = parse_fields(raw)
                            roots.append(dict(move=fields['move'], visits=int(fields['visits']),
                                              mean=float(fields['mean']), score=float(fields['score'])))
                    timing_line = next((x for x in lines if x.startswith('graphtiming ')), None)
                    stats_line = next((x for x in lines if x.startswith('stats ')), None)
                    batch_line = next((x for x in lines if x.startswith('nnbatchhist')), None)
                    best_line = next((x for x in lines if x.startswith('bestmove ')), None)
                    if not timing_line or not stats_line or not best_line:
                        raise RuntimeError('incomplete graph decision diagnostics')
                    timing, stats = parse_fields(timing_line), parse_fields(stats_line)
                    batch_hist = {}
                    if batch_line:
                        for item in batch_line.split()[1:]:
                            batch_size, calls, elapsed_us = map(int, item.split(':'))
                            batch_hist[batch_size] = {
                                'calls': calls,
                                'nn_us': elapsed_us,
                                'mean_ms': elapsed_us / calls / 1000.0,
                            }
                    if int(timing['simulations']) != budget:
                        raise RuntimeError(f'ran {timing["simulations"]} rather than {budget} sims')
                    roots.sort(key=lambda x: (-x['visits'], x['move']))
                    mate = next((x for x in roots if x['move'] == 'e1e0'), None)
                    selected = best_line.split()[1]
                    row = dict(budget=budget, batch_rounds=args.batch_rounds,
                               search_seed=search_seed, selected=selected,
                               selected_mate=selected == 'e1e0', mate_root=mate,
                               rank_e1e0=next((i + 1 for i, x in enumerate(roots) if x['move'] == 'e1e0'), None),
                               top_root=roots[:12], simulations=int(timing['simulations']),
                               nn_evals=int(stats.get('nn_evals', -1)),
                               nn_us=int(stats.get('nn_us', -1)),
                               nn_batch_hist=batch_hist,
                               graphtiming=timing,
                               wall_seconds=time.monotonic() - started)
                    rows.append(row)
                    save(out / 'results.json', rows)
                    print(json.dumps({k: row[k] for k in
                                      ('budget', 'search_seed', 'selected', 'mate_root', 'rank_e1e0',
                                       'nn_evals', 'wall_seconds')}, ensure_ascii=False), flush=True)
                finally:
                    process.close()
        groups = []
        for budget in budgets:
            batch = [x for x in rows if x['budget'] == budget]
            visits = [x['mate_root']['visits'] if x['mate_root'] else 0 for x in batch]
            groups.append(dict(budget=budget, trials=len(batch),
                               mate_selected=sum(x['selected_mate'] for x in batch),
                               mean_mate_visits=statistics.mean(visits),
                               median_mate_visits=statistics.median(visits),
                               mean_visit_share=statistics.mean(v / budget for v in visits),
                               selected_moves=dict((m, sum(x['selected'] == m for x in batch))
                                                   for m in sorted({x['selected'] for x in batch})),
                               per_seed=[dict(seed=x['search_seed'], selected=x['selected'],
                                              mate_visits=x['mate_root']['visits'] if x['mate_root'] else 0,
                                              mate_mean=x['mate_root']['mean'] if x['mate_root'] else None,
                                              rank=x['rank_e1e0']) for x in batch]))
        summary = dict(complete=True, finished_utc=datetime.now(timezone.utc).isoformat(),
                       elapsed_seconds=sum(x['wall_seconds'] for x in rows), groups=groups,
                       interpretation='Single-position compute-scaling test; does not establish playing-strength gain. Root visit choice may differ from Q ranking.',
                       limitations=[f'One tactical position only; {args.seeds} deterministic search seed(s) per budget.',
                                    'Monte Carlo outcomes vary by search seed; exact hidden world is never passed to the observer network.',
                                    'GPU state/load can differ from prior runs; batch-rounds changes both inference throughput and search feedback cadence.',
                                    'Original arena total compute may be limited by fixed simulations and increasing NN-eval count with legal moves.'])
        save(out / 'summary.json', summary)
        print(json.dumps(summary, ensure_ascii=False, indent=2))
    except BaseException as exc:
        save(out / 'failure.json', {'error': repr(exc), 'completed_rows': len(rows),
                                    'time_utc': datetime.now(timezone.utc).isoformat()})
        raise


if __name__ == '__main__':
    main()
