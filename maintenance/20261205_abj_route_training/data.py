"""One validated/decompressed game per task; deterministic row cursors."""
import hashlib
import json
import os
import sys
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'maintenance/20261201_abj_native_compact'))
from training import TeacherDataset
from make_dataset import split


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda: f.read(4 * 1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


class Catalog:
    def __init__(self, index):
        self.index = Path(index).resolve()
        top = read(self.index)
        if top.get('schema') != 'abj_teacher_dataset_index_v4' or not top.get('complete'):
            raise ValueError('A complete V4 training-only index is required')
        self.games = []; seen = set(); digest = hashlib.sha256(self.index.read_bytes())
        for item in top['manifests']:
            path = (self.index.parent / item['path']).resolve()
            if not path.is_relative_to(self.index.parent):
                raise ValueError('Manifest escapes training directory')
            if sha(path) != item['sha256']:
                raise ValueError('Dataset manifest SHA differs: ' + str(path))
            m = read(path)
            if len(m['entries']) != 1:
                raise ValueError('Expected one game per staged manifest')
            e = m['entries'][0]; seed = str(e['game_seed'])
            if seed in seen or e['split'] != split(seed) or int(e['rows']) <= 0:
                raise ValueError('Duplicate seed, invalid split, or empty game')
            for rel in [e['path']] + ([e['root_overlay']['path']] if e.get('root_overlay') else []):
                resolved = (path.parent / rel).resolve()
                if not resolved.is_relative_to(self.index.parent) or not resolved.is_file():
                    raise ValueError('Missing/nonportable training file: ' + str(resolved))
            seen.add(seed); digest.update(bytes.fromhex(item['sha256']))
            self.games.append(dict(path=str(path), sha256=item['sha256'], seed=seed,
                split=e['split'], rows=int(e['rows'])))
        self.fingerprint = digest.hexdigest()
        self.totals = {s: dict(games=sum(g['split'] == s for g in self.games),
            rows=sum(g['rows'] for g in self.games if g['split'] == s)) for s in ('train', 'validation')}
        if not all(self.totals[s]['games'] for s in self.totals):
            raise ValueError('Both original game-level partitions are required')

    def ordered(self, partition, epoch, seed):
        games = [g for g in self.games if g['split'] == partition]
        if partition == 'train':
            np.random.default_rng(seed + epoch).shuffle(games)
        return games


class Games(Dataset):
    def __init__(self, games, start, partition, epoch, seed):
        self.games = games; self.start = start; self.partition = partition
        self.epoch = epoch; self.seed = seed

    def __len__(self):
        return len(self.games) - self.start

    def __getitem__(self, index):
        pos = self.start + index; game = self.games[pos]
        if sha(game['path']) != game['sha256']:
            raise ValueError('Manifest changed after catalog scan')
        ds = TeacherDataset(game['path'])
        try:
            key = f"{self.seed}/{self.epoch}/{game['seed']}/{self.partition}"
            seed = int.from_bytes(hashlib.sha256(key.encode()).digest()[:8], 'little')
            ids = np.arange(game['rows'])
            if self.partition == 'train':
                np.random.default_rng(seed).shuffle(ids)
            batch = ds.batch(ids, mirror=self.partition == 'train', seed=seed)
            return dict(position=pos, tensors=batch)
        finally:
            ds.game.cache_clear()


def worker_init(_):
    torch.set_num_threads(1)
    for name in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
        os.environ[name] = '1'


def game_loader(games, cursor, partition, epoch, seed, workers, pin=False):
    generator = torch.Generator().manual_seed(seed + epoch)
    args = dict(batch_size=None, num_workers=workers, pin_memory=pin, worker_init_fn=worker_init, generator=generator)
    if workers:
        args.update(prefetch_factor=1, multiprocessing_context='spawn')
    return DataLoader(Games(games, cursor['game'], partition, epoch, seed), **args)


def slice_batch(batch, start, end):
    return {k: v[start:end] for k, v in batch.items()}


def groups(loader, cursor, effective_batch):
    parts = []; count = 0
    for loaded in loader:
        pos = int(loaded['position']); batch = loaded['tensors']; size = len(batch['weight'])
        offset = cursor['row'] if pos == cursor['game'] else 0
        if not 0 <= offset < size:
            raise ValueError('Invalid saved row cursor')
        while offset < size:
            end = min(size, offset + effective_batch - count)
            parts.append(slice_batch(batch, offset, end)); count += end - offset; offset = end
            next_cursor = dict(game=pos + 1, row=0) if end == size else dict(game=pos, row=end)
            if count == effective_batch:
                yield parts, next_cursor
                parts = []; count = 0
    if parts:
        yield parts, next_cursor


def microbatches(parts, size):
    for part in parts:
        for start in range(0, len(part['weight']), size):
            yield slice_batch(part, start, start + size)
