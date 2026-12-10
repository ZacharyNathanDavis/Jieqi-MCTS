"""Lossless disk-backed replay for local machines; decode only requested rows."""
from pathlib import Path
import json
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from cloud.selftrain.common import atomic_json, digest, object_hash
from cloud.selftrain.replay import load_records
from compact_cnn_dataset import COORDS

INDEX = np.dtype([('pieces','u1',(180,)),('globals','<f4',(20,)),
    ('offset','<u8'),('count','<u2'),('outcome','u1'),('side','u1'),
    ('root_value','<f4'),('validation','u1'),('game','<u4')], align=False)
POLICY = np.dtype([('action','<u2'),('visits','<f4')], align=False)


def build(manifest_path, out):
    manifest_path, out = Path(manifest_path), Path(out)
    manifest = json.loads(manifest_path.read_text())
    if object_hash({k:v for k,v in manifest.items() if k!='identity'}) != manifest['identity']:
        raise ValueError('replay manifest hash mismatch')
    train = {r['identity'] for r in manifest['train']}
    val = {r['identity'] for r in manifest['validation']}
    if train & val:
        raise ValueError('whole-game holdout overlap')
    if len(train) != len(manifest['train']) or len(val) != len(manifest['validation']):
        raise ValueError('duplicate game identity')
    out.mkdir(parents=True, exist_ok=True)
    committed = out/'manifest.json'
    if committed.exists():
        result = json.loads(committed.read_text())
        if result['source_sha256'] != digest(manifest_path):
            raise ValueError('packed cache source changed')
        for name, h in result['files'].items():
            if digest(out/name) != h:
                raise ValueError('packed cache changed: '+name)
        return result
    total = sum(r['plies'] for key in ('train','validation') for r in manifest[key])
    index = np.memmap(out/'index.partial', mode='w+', dtype=INDEX, shape=(total,))
    cursor = policy_offset = game = 0
    with (out/'policy.partial').open('wb') as policy_file:
        for validation, key in ((False,'train'),(True,'validation')):
            for entry in manifest[key]:
                rows = load_records([entry])
                for row in rows:
                    f = row['features']
                    if not np.all((f[:1440]==0)|(f[:1440]==1)):
                        raise ValueError('nonbinary observer planes')
                    if not np.allclose(f[1440:1620],COORDS.reshape(-1),atol=1e-7,rtol=0):
                        raise ValueError('noncanonical coordinate planes')
                    meta = index[cursor]
                    meta['pieces'] = np.packbits(f[:1440].astype('u1'),bitorder='little')
                    meta['globals'] = f[1620:]
                    count = len(row['legal'])
                    meta['offset'],meta['count'] = policy_offset,count
                    for name in ('outcome','side','root_value'):
                        meta[name] = row[name]
                    meta['validation'],meta['game'] = validation,game
                    pairs = np.empty(count,dtype=POLICY)
                    pairs['action'],pairs['visits'] = row['legal'],row['visits']
                    policy_file.write(pairs.tobytes())
                    cursor += 1
                    policy_offset += count
                game += 1
                if game%200==0:
                    atomic_json(out/'progress.json',{'state':'PACKING','games':game,'positions':cursor,'total':total})
                    print(json.dumps({'stage':'packing','games':game,'positions':cursor}),flush=True)
    if cursor != total:
        raise ValueError('packed record count mismatch')
    index.flush()
    del meta
    index._mmap.close()
    del index
    (out/'index.partial').replace(out/'index.bin')
    (out/'policy.partial').replace(out/'policy.bin')
    result = {'schema':'jieqi_packed_replay_v1','positions':total,'games':game,
        'train_positions':manifest['train_positions'],'validation_positions':manifest['validation_positions'],
        'source_sha256':digest(manifest_path),'policy_pairs':policy_offset,'index_bytes':INDEX.itemsize,
        'files':{name:digest(out/name) for name in ('index.bin','policy.bin')}}
    atomic_json(committed,result)
    return result


class WeightedRow(dict):
    def __init__(self, data, weights, index):
        super().__init__(data)
        self.weights, self.index = weights,index

    def __setitem__(self, key, value):
        if key=='sample_weight':
            self.weights[self.index] = value
        super().__setitem__(key,value)


class PackedRows:
    def __init__(self, root):
        self.root = Path(root)
        self.manifest = json.loads((self.root/'manifest.json').read_text())
        self.index = np.memmap(self.root/'index.bin',mode='r',dtype=INDEX,
                               shape=(self.manifest['positions'],))
        self.policy = np.memmap(self.root/'policy.bin',mode='r',dtype=POLICY,
                                shape=(self.manifest['policy_pairs'],))
        self.weights = np.ones(len(self.index),dtype=np.float32)

    def __len__(self):
        return len(self.index)

    def __getitem__(self, key):
        if isinstance(key,slice):
            return [self[i] for i in range(*key.indices(len(self)))]
        i = int(key)
        meta = self.index[i]
        f = np.empty(1640,dtype=np.float32)
        f[:1440] = np.unpackbits(meta['pieces'],bitorder='little')
        f[1440:1620] = COORDS.reshape(-1)
        f[1620:] = meta['globals']
        pairs = self.policy[int(meta['offset']):int(meta['offset'])+int(meta['count'])]
        return WeightedRow(dict(features=f,legal=pairs['action'].astype(np.int32),
            visits=pairs['visits'].astype(np.float32),outcome=int(meta['outcome']),
            side=int(meta['side']),gid=int(meta['game']),root_value=float(meta['root_value']),
            sample_weight=float(self.weights[i])),self.weights,i)

    def split(self):
        return np.flatnonzero(self.index['validation']==0),np.flatnonzero(self.index['validation']==1)

    def close(self):
        self.index._mmap.close()
        self.policy._mmap.close()
