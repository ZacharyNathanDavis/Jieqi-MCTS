"""Bounded, on-demand whole-game labels; no hidden identity targets."""
from functools import lru_cache
import gzip
import hashlib
import json
import math
from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'search/tools'))
from jieqi_nbt3_network import action_map

FULL_TO_COMPACT = np.full(8100, -1, dtype='i8')
FULL_TO_COMPACT[action_map()] = np.arange(2550)


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1048576), b''):
            h.update(block)
    return h.hexdigest()


def decode(raw):
    raw = bytes.fromhex(raw) if isinstance(raw, str) else raw
    if len(raw) != 260:
        raise ValueError('Expected observer-v3 packed 260 bytes')
    board = np.zeros((18, 10, 9), dtype='f4')
    board[:16] = np.unpackbits(np.frombuffer(raw[:180], dtype='u1'), bitorder='little').reshape(16, 10, 9)
    if np.any(board[:16].sum(0) > 1):
        raise ValueError('Overlapping public piece channels')
    board[16] = np.linspace(-1, 1, 10)[:, None]
    board[17] = np.linspace(-1, 1, 9)[None, :]
    globals_ = np.frombuffer(raw[180:], dtype='<f4').copy()
    if not np.isfinite(globals_).all() or np.any(globals_ < -1e-6) or np.any(globals_ > 1.00001):
        raise ValueError('Nonfinite or out-of-range observer globals')
    return board, globals_


def public_cells(board, swap_side=False):
    pieces = board[:16]
    if swap_side:
        pieces = pieces[:, ::-1].copy()
        pieces = pieces[list(range(7, 14)) + list(range(7)) + [15, 14]]
    occupied = pieces.sum(0) > 0
    return np.where(occupied, pieces.argmax(0) + 1, 0).reshape(90).astype('i8')


def mirror_actions(actions):
    f, t = actions // 90, actions % 90
    return (f // 9 * 9 + 8 - f % 9) * 90 + t // 9 * 9 + 8 - t % 9


def short_targets(rows, lambdas):
    # v[t+2] belongs to the same actor, with additional observations.
    # This is policy-dependent bootstrapping, not an unbiased truth oracle.
    z = np.array([row['outcome'] / 2 for row in rows], dtype='f4')
    values = np.array([(row['root_value'] + 1) / 2 for row in rows], dtype='f4')
    out = np.empty((len(rows), len(lambdas)), dtype='f4')
    for h, lam in enumerate(lambdas):
        if not 0 <= lam < 1:
            raise ValueError('TD lambda outside [0,1)')
        for t in range(len(rows) - 1, -1, -1):
            out[t, h] = ((1 - lam) * values[t + 2] + lam * out[t + 2, h]
                         if t + 2 < len(rows) else z[t])
    return out


def read_game(path):
    with gzip.open(path, 'rt', encoding='utf-8') as f:
        header = json.loads(next(f))
        rows = [json.loads(line) for line in f]
    if header.get('type') != 'game' or header.get('result') not in (1, 2, 3) or not rows:
        raise ValueError('Expected a complete terminal game')
    if len(rows) != header['plies'] or len(header['moves']) != len(rows):
        raise ValueError('Truncated game')
    for ply, row in enumerate(rows):
        side = ply % 2
        outcome = 1 if header['result'] == 3 else 2 if header['result'] == side + 1 else 0
        if (row['ply'] != ply or row['side'] != side or row['outcome'] != outcome
                or row['gid'] != header['gid'] or row['seed'] != header['seed']
                or row['search_seed'] != header['search_seed']):
            raise ValueError('Game perspective/seed/outcome mismatch')
        legal = np.asarray(row['legal_actions'], dtype='i8')
        counts = np.asarray(row['visit_counts'], dtype='f8')
        if (not len(legal) or len(set(legal.tolist())) != len(legal)
                or np.any(legal < 0) or np.any(legal >= 8100)
                or np.any(FULL_TO_COMPACT[legal] < 0) or counts.shape != legal.shape
                or not np.isfinite(counts).all() or np.any(counts < 0)
                or np.any(counts != np.floor(counts)) or counts.sum() <= 0
                or row['chosen_action'] not in legal
                or int(counts.sum()) != row['root_visit_total']
                or not math.isfinite(row['root_value']) or not -1 <= row['root_value'] <= 1):
            raise ValueError('Invalid legal policy or root value')
        decode(row['features_hex'])
    return header, rows


def split_for_seed(seed, fraction=.1):
    # Same stable split used by archived CNN self-play training.
    from cloud.selftrain.replay import is_validation
    return 'validation' if is_validation(str(int(seed)), fraction) else 'train'


def make_manifest(directories, output, fraction=.1):
    output = Path(output).resolve()
    if not 0 < fraction < 1:
        raise ValueError('Validation fraction must be in (0,1)')
    entries, seeds, skipped, rules = [], {}, [], set()
    for directory in directories:
        directory = Path(directory).resolve()
        plan = json.loads((directory / 'plan.json').read_text(encoding='utf-8'))
        if plan.get('feature_encoding') != '180-byte-pack16-lsb-first + 20 little-endian float32 globals':
            raise ValueError('Unsupported observation encoding')
        rules.add(plan['rulespec_sha256'])
        for path in sorted(directory.glob('game_*.jsonl.gz')):
            header, rows = read_game(path)
            if header['seed'] != plan['seed_base'] + 7919 * header['gid']:
                raise ValueError('Game does not match collection seed plan')
            from cloud.selftrain.replay import budget_plan_for_game
            from selfplay_runtime import verify_search_budget
            game_plan = budget_plan_for_game(plan, header['gid'])
            for row in rows:
                verify_search_budget(game_plan, row['simulations'], row['root_visit_total'], row['ply'])
            key, digest = str(header['seed']), sha(path)
            if key in seeds:
                if seeds[key] != digest:
                    raise ValueError('Same deal seed with conflicting games')
                skipped.append(str(path))
                continue
            seeds[key] = digest
            entries.append(dict(path=str(path), sha256=digest, seed=key, plies=len(rows),
                split=split_for_seed(key, fraction), generation=int(plan.get('generation', 0)),
                model_sha256=plan['model_sha256'], engine_sha256=plan['engine_sha256'],
                rulespec_sha256=plan['rulespec_sha256'], plan_sha256=sha(directory / 'plan.json')))
    if len(rules) != 1 or not entries:
        raise ValueError('Need games with one explicit rules identity per manifest')
    if {entry['split'] for entry in entries} != {'train', 'validation'}:
        raise ValueError('Whole-deal holdout is empty; add more games, do not split rows')
    result = dict(schema='nbt3_aux_game_manifest_v1', validation_fraction=fraction,
        rulespec_sha256=next(iter(rules)), entries=entries, skipped_duplicate_files=skipped,
        positions=sum(e['plies'] for e in entries), games=len(entries))
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2), encoding='utf-8')
    return result


def action_q_labels(row, entry, min_visits):
    n = len(row['legal_actions'])
    q, mask, support = np.zeros(n, 'f4'), np.zeros(n, bool), np.zeros(n, 'f4')
    if 'action_q' not in row:
        return q, mask, support
    meta = row.get('action_q_provenance', {})
    expected = dict(schema='root_action_q_v1', perspective='side_to_move',
        utility='minus1_plus1', source='recursive_root_edge_q',
        support_semantics='root_edge_visits_correlated_not_iid',
        graph_transposition_stop=False)
    if any(meta.get(k) != v for k, v in expected.items()):
        raise ValueError('Q provenance is absent or not approved for training')
    for k in ('model_sha256', 'engine_sha256', 'rulespec_sha256'):
        if meta.get(k) != entry[k]:
            raise ValueError('Q label identity mismatch')
    if (meta.get('simulations') != row['simulations']
            or meta.get('search_seed') != row['search_seed']
            or meta.get('observation_sha256') != hashlib.sha256(bytes.fromhex(row['features_hex'])).hexdigest()):
        raise ValueError('Q label observation/search budget mismatch')
    if len(row['action_q']) != n or len(row.get('action_q_visits', [])) != n:
        raise ValueError('Q labels do not align with legal actions')
    if row.get('action_q_visits') != row['visit_counts']:
        raise ValueError('Q support differs from root edge visits')
    for j, (value, count) in enumerate(zip(row['action_q'], row['action_q_visits'])):
        if value is None:
            continue
        if not math.isfinite(value) or not -1 <= value <= 1:
            raise ValueError('Nonfinite/out-of-range action Q')
        # Root stddev is currently a placeholder 0: never claim calibrated confidence.
        # Near-bound values can mix terminal shortcuts; exclude pending exact provenance.
        if count >= min_visits and abs(value) < .999:
            q[j], support[j], mask[j] = value, count, True
    return q, mask, support


class GameDataset:
    def __init__(self, manifest, config):
        self.manifest = json.loads(Path(manifest).read_text(encoding='utf-8'))
        if self.manifest.get('schema') != 'nbt3_aux_game_manifest_v1':
            raise ValueError('Unsupported auxiliary training manifest')
        self.config = config
        self.entries = self.manifest['entries']
        if not self.entries:
            raise ValueError('Empty game manifest')
        seeds = set()
        fraction = self.manifest['validation_fraction']
        if not 0 < fraction < 1:
            raise ValueError('Invalid whole-deal validation fraction')
        for entry in self.entries:
            if entry['seed'] in seeds or entry['split'] != split_for_seed(entry['seed'], fraction):
                raise ValueError('Duplicate deal or changed validation identity')
            seeds.add(entry['seed'])
            if entry['rulespec_sha256'] != self.manifest['rulespec_sha256'] or entry['plies'] < 1:
                raise ValueError('Incompatible rules or empty game')
        self.offsets = np.r_[0, np.cumsum([e['plies'] for e in self.entries])]
        self.ids = {}
        for name in ('train', 'validation'):
            groups = [np.arange(self.offsets[i], self.offsets[i + 1])
                      for i, e in enumerate(self.entries) if e['split'] == name]
            if not groups:
                raise ValueError('Empty whole-game split')
            self.ids[name] = np.concatenate(groups)
        self.latest = max(e['generation'] for e in self.entries)

    @lru_cache(maxsize=8)
    def game(self, index):
        entry = self.entries[index]
        if sha(entry['path']) != entry['sha256']:
            raise ValueError('Source game changed since manifest creation')
        header, rows = read_game(entry['path'])
        if len(rows) != entry['plies'] or str(header['seed']) != entry['seed']:
            raise ValueError('Game identity mismatch')
        return rows, short_targets(rows, self.config['short_lambdas'])

    def sample(self, index, reflected=False):
        gi = int(np.searchsorted(self.offsets, index, side='right') - 1)
        entry = self.entries[gi]
        rows, short = self.game(gi)
        t = int(index - self.offsets[gi])
        row = rows[t]
        board, globals_ = decode(row['features_hex'])
        actions = np.array(row['legal_actions'], dtype='i8')
        q, qmask, support = action_q_labels(row, entry, self.config['q_min_visits'])
        future, fmask = [], []
        for gap in self.config['future_plies']:
            if gap < 1:
                raise ValueError('Future horizon must be positive')
            valid = t + gap < len(rows)
            if valid:
                fb, _ = decode(rows[t + gap]['features_hex'])
                cells = public_cells(fb, rows[t + gap]['side'] != row['side'])
            else:
                cells = np.zeros(90, 'i8')
            future.append(cells)
            fmask.append(valid)  # no fabricated terminal board
        future = np.stack(future)
        if reflected:
            board = board[:, :, ::-1].copy()
            board[17] = np.linspace(-1, 1, 9)[None, :]
            actions = mirror_actions(actions)
            future = future.reshape(2, 10, 9)[:, :, ::-1].reshape(2, 90).copy()
        compact = FULL_TO_COMPACT[actions]
        if np.any(compact < 0):
            raise ValueError('Mirrored move outside geometry map')
        return dict(board=board, globals=globals_, compact_actions=compact,
            counts=np.array(row['visit_counts'], 'f4'), outcome=np.int64(row['outcome']),
            short_value=short[t].copy(), future_board=future, future_mask=np.array(fmask, 'f4'),
            moves_left=np.float32(np.log1p(len(rows) - t)), q=q, q_mask=qmask, q_support=support,
            weight=np.float32(2 ** ((entry['generation'] - self.latest) / 3)))

    def batch(self, ids, seed=0, mirror=False, device='cpu'):
        rng = np.random.default_rng(seed)
        samples = [self.sample(int(i), bool(mirror and rng.random() < .5)) for i in ids]
        width = max(len(s['counts']) for s in samples)
        result = {}
        variable = {'compact_actions', 'counts', 'q', 'q_mask', 'q_support'}
        for key in samples[0]:
            values = [s[key] for s in samples]
            if key in variable:
                values = [np.pad(v, (0, width - len(v))) for v in values]
            result[key] = torch.from_numpy(np.asarray(values)).to(device)
        result['legal_mask'] = torch.arange(width, device=device)[None] < torch.tensor(
            [len(s['counts']) for s in samples], device=device)[:, None]
        return result

    def training_order(self, seed):
        # Shuffle bounded groups of eight games, then all rows within a group.
        # Uniform epoch coverage without decompressing a whole game per row.
        rng = np.random.default_rng(seed)
        games = rng.permutation([i for i, e in enumerate(self.entries) if e['split'] == 'train'])
        for start in range(0, len(games), 8):
            group = games[start:start + 8]
            yield rng.permutation(np.concatenate([np.arange(self.offsets[i], self.offsets[i + 1]) for i in group]))
