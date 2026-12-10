"""Review a recorded arena game with observer-only ABJ root searches.

Compare unrestricted and forced actual moves at the SAME pre-move information
state. Changes after a reveal also contain chance/information effects and are
not used as a move-loss measure. Keep full-history and FEN-only runs distinct.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re
import threading
import time

from graph_runtime import UciProcess


ROOT = Path(__file__).resolve().parents[2]


def save(path, obj):
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    temporary.replace(path)


def sha256(path):
    digest = hashlib.sha256()
    with path.open('rb') as source:
        for block in iter(lambda: source.read(4 * 1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def pool_counts(text):
    return dict(re.findall(r'([RACPNBracpnb])(\d+)', text))


def fen_signature(fen):
    parts = fen.split()
    if len(parts) != 5:
        raise ValueError(f'invalid FEN: {fen}')
    return parts[0], parts[1], pool_counts(parts[2])


def extract_positions(game_path, config):
    game = json.loads(game_path.read_text(encoding='utf-8'))
    if len(game['moves']) != len(game['trace']) or not game['replay']['passed']:
        raise ValueError('arena record is incomplete or lacks successful independent replay')
    ref = UciProcess(config['referee'], [
        '--rulespec', config['rulespec'], '--truth-only', '--cpu', '--seed', '1',
    ], cwd=ROOT, name='abj-review-referee')
    positions = []
    try:
        ref.command('uci', 'uciok')
        ref.command('isready', 'readyok')
        ref.command(f'jqseed {game["seed"]}', 'ok seed')
        for ply, (move, trace) in enumerate(zip(game['moves'], game['trace'])):
            side = 'black' if ply % 2 else 'red'
            assert trace['ply'] == ply and trace['move'] == move and trace['side'] == side
            fen = ref.command(f'jqteacherfen {side}', 'teacherfen ')[-1][len('teacherfen '):]
            command = ref.command(f'jqteacher {side}', 'teacher ')[-1][len('teacher '):]
            if trace['actor'] == 'pika' and trace['fen'] != fen:
                raise ValueError(f'observer FEN differs from original Pika input at ply {ply}')
            positions.append(dict(ply=ply, move_number=ply // 2 + 1, side=side,
                                  actor=trace['actor'], actual_move=move, fen=fen,
                                  history_command=command, original_search=trace.get('top_root')))
            applied = ref.command('jqapply ' + move, 'apply ')[-1]
            if not applied.startswith('apply ok '):
                raise ValueError(f'replay rejected ply {ply}: {applied}')
        result = ref.command('jqresult', 'result ')[-1]
        if int(result.split()[1]) != game['terminal_result']:
            raise ValueError('terminal result changed on replay')
        terminal_fen = ref.command('jqteacherfen red', 'teacherfen ')[-1][len('teacherfen '):]
        terminal_history = ref.command('jqteacher red', 'teacher ')[-1][len('teacher '):]
    finally:
        ref.close()
    return game, positions, dict(result=result, fen=terminal_fen, history_command=terminal_history)


def parse_search(lines):
    best_line = next((line for line in reversed(lines) if line.startswith('bestmove ')), None)
    if best_line is None:
        raise ValueError('ABJ omitted bestmove')
    best = best_line.split()[1]
    info = None
    for line in lines:
        match = re.search(r'^info depth (\d+).*? score (cp|mate) (-?\d+)', line)
        if match:
            def number(name):
                value = re.search(r'\b' + name + r' (\d+)', line)
                return int(value[1]) if value else None
            info = dict(depth=int(match[1]), score_type=match[2], score=int(match[3]),
                        bound='lower' if 'lowerbound' in line else 'upper' if 'upperbound' in line else 'exact',
                        reported_nodes=number('nodes'), engine_time_ms=number('time'),
                        pv=line.split(' pv ', 1)[1].split() if ' pv ' in line else [])
    return dict(bestmove=best, info=info)


def score_order(search):
    info = search.get('info')
    if info is None:
        return None
    if info['score_type'] == 'cp':
        return info['score']
    score = info['score']
    return (100000 - abs(score)) * (1 if score > 0 else -1)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--game', type=Path, required=True)
    parser.add_argument('--engine', type=Path, required=True)
    parser.add_argument('--weights', type=Path, required=True)
    parser.add_argument('--referee', type=Path, required=True)
    parser.add_argument('--rulespec', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--nodes', type=int, default=262144)
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--mode', choices=['history', 'snapshot'], default='history')
    parser.add_argument('--chase-rule', choices=['skyrule', 'default', 'none'], default='skyrule')
    parser.add_argument('--plies', help='comma-separated zero-based plies; default all')
    args = parser.parse_args()
    run = args.out.resolve()
    run.mkdir(parents=True, exist_ok=False)
    config = {name: str(getattr(args, name).resolve()) for name in ('engine', 'weights', 'referee', 'rulespec')}
    config.update(nodes=args.nodes, workers=args.workers, threads_per_engine=1,
                  hash_mb=32, chase_rule=args.chase_rule, mode=args.mode,
                  started_utc=datetime.now(timezone.utc).isoformat(),
                  hashes={name: sha256(Path(config[name])) for name in ('engine', 'weights', 'referee', 'rulespec')})
    game, positions, terminal = extract_positions(args.game.resolve(), config)
    config.update(game=str(args.game.resolve()), game_sha256=sha256(args.game.resolve()),
                  game_id=game['game_id'], our_color=game['our_color'], plies=game['plies'],
                  terminal=terminal)
    save(run / 'config.json', config)
    save(run / 'positions.json', positions)
    if args.plies:
        selected = set(map(int, args.plies.split(',')))
        positions = [pos for pos in positions if pos['ply'] in selected]
        if len(positions) != len(selected):
            raise ValueError('invalid selected plies')
    local = threading.local()
    processes, process_lock = [], threading.Lock()

    def get_engine():
        if not hasattr(local, 'engine'):
            process = UciProcess(config['engine'], cwd=Path(config['engine']).parent,
                                 name=f'abj-review-{threading.get_ident()}')
            with process_lock:
                processes.append(process)
            options = process.command('uci', 'uciok')
            for name, value in (('Threads', 1), ('Hash', 32), ('EvalFile', config['weights']), ('ChaseRule', args.chase_rule)):
                if not any(line.startswith(f'option name {name} ') for line in options):
                    raise ValueError(f'ABJ option missing: {name}')
                process.send(f'setoption name {name} value {value}')
            ready = process.command('isready', 'readyok')
            if not any('net type small' in line and 'CRC-32 ok' in line for line in ready):
                raise ValueError(f'ABJ network load not confirmed: {ready}')
            local.engine = process
        return local.engine

    def review(pos):
        started = time.monotonic()
        engine = get_engine()
        command = pos['history_command'] if args.mode == 'history' else 'position fen ' + pos['fen']
        log = []

        def prepare():
            engine.send('ucinewgame')
            engine.send(command)
            replies = engine.command('isready', 'readyok')
            log.extend(['> ucinewgame', '> ' + command, *replies])
            if any('error' in line.lower() or 'illegal' in line.lower() for line in replies):
                raise ValueError(f'ABJ rejected position at ply {pos["ply"]}: {replies}')
            engine.send('d')
            board = engine.command('isready', 'readyok')
            log.extend(['> d', *board])
            parsed = next((line[4:] for line in board if line.startswith('fen ')), None)
            if parsed is None or fen_signature(parsed) != fen_signature(pos['fen']):
                raise ValueError(f'ABJ board/side/observer inventory mismatch at ply {pos["ply"]}: {parsed}')
            return parsed

        parsed_fen = prepare()
        unrestricted_command = f'go nodes {args.nodes}'
        lines = engine.command(unrestricted_command, 'bestmove ', timeout=90)
        log.extend(['> ' + unrestricted_command, *lines])
        best = parse_search(lines)
        if best['info'] is None or not re.fullmatch(r'[a-i][0-9][a-i][0-9]', best['bestmove']):
            raise ValueError(f'ABJ found no root move at ply {pos["ply"]}')
        if best['bestmove'] == pos['actual_move']:
            actual = dict(best)
            actual['reused_unrestricted'] = True
        else:
            prepare()
            forced_command = f'go nodes {args.nodes} searchmoves {pos["actual_move"]}'
            lines = engine.command(forced_command, 'bestmove ', timeout=90)
            log.extend(['> ' + forced_command, *lines])
            actual = parse_search(lines)
            actual['reused_unrestricted'] = False
            if actual['bestmove'] not in (pos['actual_move'], '0000', '(none)'):
                raise ValueError(f'ABJ ignored searchmoves at ply {pos["ply"]}')
        (run / f'ply_{pos["ply"]:03d}.log').write_text('\n'.join(log) + '\n', encoding='utf-8')
        b, a = score_order(best), score_order(actual)
        both_cp = best['info']['score_type'] == 'cp' and actual['info'] is not None and actual['info']['score_type'] == 'cp'
        result = dict(**pos, abj_parsed_fen=parsed_fen, best=best, actual=actual,
                      actual_accepted=actual['info'] is not None and actual['bestmove'] == pos['actual_move'],
                      same_as_best=best['bestmove'] == pos['actual_move'],
                      cp_loss=best['info']['score'] - actual['info']['score'] if both_cp else None,
                      score_order_loss=None if a is None else b-a,
                      seconds=time.monotonic()-started)
        save(run / f'ply_{pos["ply"]:03d}.json', result)
        return result

    begin = time.monotonic()
    try:
        with ThreadPoolExecutor(max_workers=args.workers) as executor:
            results = list(executor.map(review, positions))
    finally:
        for engine in processes:
            engine.close()
    results.sort(key=lambda row: row['ply'])
    save(run / 'analysis.json', results)
    stats = {}
    for actor in ('search', 'pika'):
        rows = [r for r in results if r['actor'] == actor]
        losses = [r['cp_loss'] for r in rows if r['cp_loss'] is not None]
        stats[actor] = dict(moves=len(rows), bestmove_matches=sum(r['same_as_best'] for r in rows),
                           rejected_actual=[r['ply'] for r in rows if not r['actual_accepted']],
                           cp_comparable=len(losses), mean_nonnegative_cp_loss=sum(max(0,x) for x in losses)/len(losses) if losses else None,
                           cp_loss_ge100=sum(x>=100 for x in losses), cp_loss_ge300=sum(x>=300 for x in losses),
                           largest_cp_losses=[dict(ply=r['ply'],move_number=r['move_number'],move=r['actual_move'],
                                                   best=r['best']['bestmove'],cp_loss=r['cp_loss'])
                                              for r in sorted(rows,key=lambda r:r['cp_loss'] if r['cp_loss'] is not None else -1e9,reverse=True)[:12]])
    save(run / 'summary.json', dict(complete=True, mode=args.mode, nodes=args.nodes, positions=len(results),
                                   seconds=time.monotonic()-begin, actors=stats,
                                   score_perspective='side to move; cp are native ABJ UCI units',
                                   loss_method='unrestricted minus forced actual at identical pre-move observer state; finite search approximation; last UCI score can be a bound, see info.bound',
                                   limitations=['ABJ skyrule differs from local arena rules; inspect any rejected actual moves.',
                                                'Full history uses ABJ native no-capture counter; arena resets its no-progress counter on reveals.',
                                                'Snapshot removes history and matches observer FEN contents, not repetition adjudication.',
                                                'Native mate scores may include ABJ rule adjudication. No hidden identities beyond observer evidence supplied.']))
    print(json.dumps(dict(complete=True, out=str(run), actors=stats),ensure_ascii=False,indent=2))


if __name__ == '__main__':
    main()
