"""Lossless vectorized ABJ observer encoding with per-game holdout metadata."""
from pathlib import Path
import hashlib
import io
import json
import sys
import time

import numpy as np
import zstandard

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from cloud.selftrain.common import atomic_json,digest
from compact_cnn_dataset import DTYPE,features
from convert_abj_records_to_network_v2 import decode_record,build_input

RAW=np.dtype({'names':['board','stm','urn','score','result','flags','ply','move','nc'],
 'formats':[('u1',(90,)),'u1',('i1',(12,)),'<i2','i1','u1','<u2','<u2','u1'],
 'offsets':[0,90,91,103,105,106,107,109,111],'itemsize':112})

def encode(raw,metadata,gid_start,holdout):
    records=np.frombuffer(raw,dtype=RAW);n=len(records)
    result=np.zeros(n,dtype=DTYPE);validation=np.zeros(n,dtype='u1')
    side=records['stm'].astype('i4');pieces=records['board'];types=pieces&15
    assert np.all(side<2) and np.all(np.isin(records['result'],[-1,0,1]))
    assert np.all((pieces==0)|(((pieces>>4)<=1)&(types>=1)&(types<=8)))
    assert np.all(records['urn']>=0) and np.all(records['urn']<=np.tile([2,2,2,2,2,5],2))
    relative=(pieces>>4)!=side[:,None]
    lookup=np.asarray([-1,5,0,1,3,4,2,6,-1])
    channel=np.where(types==8,14+relative,relative*7+lookup[types])
    squares=np.arange(90)[None,:]
    view=np.where(side[:,None]==0,(9-squares//9)*9+squares%9,squares)
    binary=np.zeros((n,16*90),dtype='u1')
    r,c=np.nonzero(pieces)
    binary[r,channel[r,c]*90+view[r,c]]=1
    result['pieces']=np.packbits(binary,axis=1,bitorder='little')
    glob=np.zeros((n,20),dtype='f8')
    urn=records['urn'].reshape(n,2,6).astype('f8')
    urn=urn[np.arange(n)[:,None],(side[:,None]+np.arange(2))%2]
    glob[:,:12]=(urn[:,:,[0,1,4,2,3,5]]/np.asarray([2,2,2,2,2,5])).reshape(n,12)
    glob[:,13]=np.minimum(records['ply'],400)/400
    material=np.asarray([0,0,9,4,2,2,4.5,1,0],dtype='f8')
    for owner in range(2):
        mask=(relative==owner)&(pieces!=0)
        dark=((types==8)&mask).sum(1)
        revealed=(material[types]*mask).sum(1)
        residual=urn[:,owner].sum(1)
        expected=dark*(urn[:,owner]*np.asarray([9,4,2,2,4.5,1])).sum(1)/np.maximum(residual,1)
        assert not np.any((dark>0)&(residual==0))
        glob[:,14+owner]=dark/15
        glob[:,16+owner]=revealed/48
        glob[:,18+owner]=(revealed+expected)/48
    result['side']=side
    result['outcome']=np.where(records['result']==0,1,np.where(records['result']>0,2,0))
    result['score']=records['score'];result['ply']=records['ply']
    source=(records['move']&127).astype('i4');target=((records['move']>>7)&127).astype('i4')
    assert np.all(source<90) and np.all(target<90) and np.all(source!=target)
    result['source']=np.where(side==0,(9-source//9)*9+source%9,source)
    result['target']=np.where(side==0,(9-target//9)*9+target%9,target)
    offset=0;oracle=[]
    for index,info in enumerate(metadata):
        assert info['record_start']==offset
        count=info['records'];end=offset+count;seed=str(info['game_seed'])
        assert seed in holdout
        group=records[offset:end];plies=np.arange(count)
        assert np.array_equal(group['ply'],plies) and np.array_equal(group['stm'],plies%2)
        assert np.all(group['result']==np.where(plies%2,-info['result_red'],info['result_red']))
        no_progress=0;nc=0
        for j in range(offset,end):
            assert int(records['nc'][j])==nc
            glob[j,12]=min(no_progress,120)/120
            no_progress=0 if records['flags'][j]&6 else no_progress+1
            nc=0 if records['flags'][j]&2 else min(nc+1,255)
        result['seed'][offset:end]=info['game_seed'];result['gid'][offset:end]=gid_start+index
        validation[offset:end]=holdout[seed]
        oracle.extend([offset,offset+count//2,end-1])
        offset=end
    assert offset==n and np.isfinite(glob).all() and np.all((glob>=0)&(glob<=1.000001))
    result['globals']=glob.astype('f4')
    # Independent scalar reference on every game's opening/middle/last row.
    for idx in sorted(set(oracle)):
        record=decode_record(raw[idx*112:(idx+1)*112])
        no_progress=int(round(glob[idx,12]*120))
        board,global_features,outcome=build_input(record,no_progress)
        expected=np.asarray(board+global_features,dtype='f4')
        actual=features(result[idx:idx+1])[0]
        np.testing.assert_allclose(actual,expected,rtol=0,atol=1e-7)
        assert result['outcome'][idx]==outcome
    return result,validation,len(set(oracle))

def build(directory):
    directory=Path(directory);cache=directory/'new_abj_cache';cache.mkdir(exist_ok=True)
    split=json.loads((directory/'new_abj_split.json').read_text())
    manifest=json.loads((directory/'new_abj/manifest.json').read_text())
    source_sha=digest(directory/'new_abj_split.json')
    if (cache/'manifest.json').exists():
        proof=json.loads((cache/'manifest.json').read_text());assert proof['source_split_sha256']==source_sha
        for name,h in proof['files'].items():assert digest(cache/name)==h
        return proof
    n=manifest['completed_records']
    rows=np.lib.format.open_memmap(cache/'rows.partial.npy',mode='w+',dtype=DTYPE,shape=(n,))
    val=np.lib.format.open_memmap(cache/'validation.partial.npy',mode='w+',dtype='u1',shape=(n,))
    holdout={g['game_seed']:g['validation'] for g in split['games']}
    offset=gid=oracles=0
    for i,shard in enumerate(manifest['shards']):
        def decode(kind):
            path=directory/'new_abj'/shard[kind+'_path'];assert digest(path)==shard[kind+'_compressed_sha256']
            with path.open('rb') as f,zstandard.ZstdDecompressor().stream_reader(f) as reader:data=reader.read()
            assert hashlib.sha256(data).hexdigest()==shard[kind+'_sha256'];return data
        raw=decode('raw');meta=[json.loads(line) for line in decode('gameinfo').splitlines()]
        block,validation,checked=encode(raw,meta,gid,holdout)
        rows[offset:offset+len(block)]=block;val[offset:offset+len(block)]=validation
        offset+=len(block);gid+=len(meta);oracles+=checked
        if i%50==0:
            atomic_json(directory/'cache_progress.json',dict(stage='PACKING_NEW_ABJ',shards=i+1,positions=offset,total=n))
            print(json.dumps(dict(stage='PACKING_NEW_ABJ',shards=i+1,positions=offset,total=n)),flush=True)
    assert offset==n and gid==manifest['completed_games']
    validation_count=int(val.sum());assert validation_count==split['validation_positions']
    rows.flush();val.flush();del rows,val
    (cache/'rows.partial.npy').replace(cache/'rows.npy');(cache/'validation.partial.npy').replace(cache/'validation.npy')
    proof=dict(schema='abj_full_seed_holdout_cache_v1',positions=n,games=gid,
        train_positions=n-validation_count,validation_positions=validation_count,
        source_split_sha256=source_sha,scalar_reference_positions_checked=oracles,
        files={name:digest(cache/name) for name in ('rows.npy','validation.npy')})
    atomic_json(cache/'manifest.json',proof);return proof

if __name__=='__main__':build(sys.argv[1])
