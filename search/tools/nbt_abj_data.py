"""All-row ABJ pools, original whole-game holdouts and source-weighted batches."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
import hashlib
import json
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from compact_cnn_dataset import DTYPE, COORDS, features, open_dataset
from train_cnn_v2_candidate import target_probabilities


def digest(path):
    result = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):result.update(block)
    return result.hexdigest()


def verify_game_split(rows, validation, chunk=1000000):
    """Every contiguous game has exactly one split; game IDs cannot recur."""
    prior = None
    seen = set()
    for start in range(0, len(rows), chunk):
        group = rows['gid'][start:start+chunk]
        side = validation[start:start+chunk]
        if np.any(side > 1):raise ValueError('invalid validation mask')
        changes = np.r_[True, group[1:] != group[:-1]]
        if np.any((side[1:] != side[:-1]) & ~changes[1:]):
            raise ValueError('whole-game validation leak')
        if prior is not None and group[0] == prior[0]:
            if side[0] != prior[1]:raise ValueError('split changes at chunk boundary')
            changes[0] = False
        ids = group[changes].tolist()
        if len(set(ids)) != len(ids) or seen.intersection(ids):raise ValueError('noncontiguous repeated game ID')
        seen.update(ids)
        prior = int(group[-1]), int(side[-1])
    return len(seen)


def open_pool(spec):
    path = Path(spec['path'])
    if path.is_dir():
        proof = json.loads((path/'manifest.json').read_text())
        for name, expected in proof['files'].items():
            if digest(path/name) != expected:raise ValueError('ABJ file hash mismatch: '+name)
        if 'groups_sha256' in proof and digest(path/'groups.json')!=proof['groups_sha256']:
            raise ValueError('local whole-game group manifest changed')
        if 'source_split_sha256' in proof:
            if digest(path.parent/'new_abj_split.json') != proof['source_split_sha256']:
                raise ValueError('original seed holdout manifest changed')
        rows = np.load(path/'rows.npy', mmap_mode='r')
        validation = np.load(path/'validation.npy', mmap_mode='r')
        if rows.dtype != DTYPE or validation.dtype != np.uint8 or validation.shape != rows.shape:
            raise ValueError('invalid ABJ cache format')
        train = np.flatnonzero(validation == 0)
        val = np.flatnonzero(validation == 1)
        info = dict(proof, manifest_sha256=digest(path/'manifest.json'))
    else:
        if digest(path) != spec['sha256']:raise ValueError('legacy ABJ hash changed')
        rows, train, val, info = open_dataset(path)
        validation = (rows['gid'] % 10 == 0).astype('u1')
        info['sha256'] = spec['sha256']
    if not len(train) or not len(val):raise ValueError('empty train or validation partition')
    games = verify_game_split(rows, validation)
    if 'games' in info and games != info['games']:raise ValueError('ABJ whole-game count differs')
    if 'train_positions' in info and len(train) != info['train_positions']:raise ValueError('train count mismatch')
    if 'validation_positions' in info and len(val) != info['validation_positions']:raise ValueError('validation count mismatch')
    return rows, train, val, dict(name=spec['name'], weight=spec['weight'], positions=len(rows),
        train_positions=len(train), validation_positions=len(val), games=games, source=info)


class ABJPools:
    def __init__(self, specs):
        if not specs or len({s['name'] for s in specs}) != len(specs):raise ValueError('invalid pool list')
        self.rows, self.info, self.train, self.validation = [], [], [], []
        self.offsets = [0]
        for spec in specs:
            if not np.isfinite(spec['weight']) or spec['weight'] <= 0:raise ValueError('invalid source weight')
            rows, train, val, info = open_pool(spec)
            offset = self.offsets[-1]
            self.rows.append(rows); self.info.append(info)
            self.train.append(train + offset); self.validation.append(val + offset)
            self.offsets.append(offset + len(rows))
        self.offsets = np.asarray(self.offsets, dtype='i8')
        self.weights = np.asarray([s['weight'] for s in specs], dtype='f4')
        self.train_ids = np.concatenate(self.train)
        self.mean_train_weight = sum(len(x)*w for x,w in zip(self.train,self.weights))/len(self.train_ids)

    def host_batch(self, ids, rng, mirror=True, pin=True):
        ids = np.asarray(ids, dtype='i8')
        if not len(ids) or np.any(ids < 0) or np.any(ids >= self.offsets[-1]):raise ValueError('batch IDs out of range')
        pools = np.searchsorted(self.offsets[1:], ids, side='right')
        block = np.empty(len(ids), dtype=DTYPE)
        for source, rows in enumerate(self.rows):
            selected = pools == source
            if selected.any():block[selected] = rows[ids[selected]-self.offsets[source]]
        encoded = features(block)
        board = encoded[:, :1620].reshape(-1,18,10,9).copy()
        action = block['source'].astype('i8')*90 + block['target'].astype('i8')
        if mirror:
            reflected = rng.random(len(ids)) < .5
            board[reflected] = board[reflected, :, :, ::-1]
            board[reflected,17] = COORDS[1]
            source, target = action//90, action%90
            reflected_action = (source//9*9+8-source%9)*90 + target//9*9+8-target%9
            action = np.where(reflected, reflected_action, action)
        values = [board, encoded[:,1620:].copy(), block['score'].astype('f4'),
                  block['outcome'].astype('i8'), action, self.weights[pools].copy()]
        def tensor(value):
            result = torch.from_numpy(np.ascontiguousarray(value))
            return result.pin_memory() if pin else result
        return tuple(tensor(x) for x in values)


class ABJPrefetch:
    """Bounded pinned CPU prefetch; model batches stay in the training stream."""
    def __init__(self, pools, order, batch, seed, mirror=True, pin=True):
        self.pools,self.order,self.batch,self.mirror,self.pin = pools,order,batch,mirror,pin
        self.rng = np.random.default_rng(seed)
        self.executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix='abj-decode')
        self.offset = 0
        self.future = None
        self._submit()
    def _submit(self):
        if self.offset < len(self.order):
            ids = self.order[self.offset:self.offset+self.batch]
            self.offset += len(ids)
            self.future = self.executor.submit(self.pools.host_batch, ids, self.rng, self.mirror, self.pin)
        else:self.future=None
    def __iter__(self):return self
    def __next__(self):
        if self.future is None:raise StopIteration
        result=self.future.result();self._submit();return result
    def close(self):self.executor.shutdown(wait=True,cancel_futures=True)


def weighted_loss(probabilities, logits, score, outcome, action, weight, normalizer,
                  score_scale=409.39899034, score_mix=.7, policy_weight=.01):
    target=target_probabilities(score.float(),outcome,score_scale,score_mix)
    value=(probabilities.float()-target).square()
    policy=F.cross_entropy(logits.float(),action,reduction='none')
    return ((value+policy_weight*policy)*weight).sum()/normalizer
