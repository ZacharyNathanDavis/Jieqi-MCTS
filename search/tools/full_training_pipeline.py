"""Vectorized disk batches with bounded CPU prefetch and pinned async copies.

    Host SP mirroring consumes exactly one NumPy draw per SP row as before.
    ABJ mirroring stays on the training stream and uses the original torch RNG.
"""
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import torch

from compact_cnn_dataset import COORDS,features

def sp_arrays(sp,ids,rng,mirror=True):
    meta=sp.index[ids]
    size=len(ids)
    f=np.empty((size,1640),dtype='f4')
    f[:,:1440]=np.unpackbits(meta['pieces'],axis=1,bitorder='little')
    f[:,1440:1620]=COORDS.reshape(1,-1);f[:,1620:]=meta['globals']
    board=f[:,:1620].reshape(size,18,10,9).copy()
    counts=meta['count'].astype('i8');width=int(counts.max())
    mask=np.arange(width)[None,:]<counts[:,None]
    positions=meta['offset'][:,None]+np.arange(width,dtype='u8')[None,:]
    # Pad with a valid offset before gather, so the last corpus row stays safe.
    positions=np.where(mask,positions,0).astype('i8')
    pairs=sp.policy[positions]
    actions=np.where(mask,pairs['action'],0).astype('i8')
    visits=np.where(mask,pairs['visits'],0).astype('f4')
    if mirror:
        reflected=rng.random(size)<.5
        board[reflected]=board[reflected,:,:,::-1]
        board[reflected,17]=COORDS[1]
        source=actions[reflected]//90;target=actions[reflected]%90
        value=(source//9*9+8-source%9)*90+(target//9*9+8-target%9)
        actions[reflected]=np.where(mask[reflected],value,0)
    return [board,f[:,1620:].copy(),actions,visits,mask,
            meta['outcome'].astype('i8'),meta['root_value'].astype('f4'),sp.weights[ids].astype('f4')]

def host_batch(sp,abj,ids,rng,mirror=True,pin=True):
    sids=ids[ids>=0];aids=-ids[ids<0]-1
    sb=sp_arrays(sp,sids,rng,mirror) if len(sids) else None
    ob=None
    if len(aids):
        rows=abj[aids];f=features(rows)
        action=rows['source'].astype('i8')*90+rows['target'].astype('i8')
        ob=[f[:,:1620].reshape(-1,18,10,9).copy(),f[:,1620:].copy(),
            rows['score'].astype('f4'),rows['outcome'].astype('i8'),action]
    boards=np.concatenate([x[0] for x in (sb,ob) if x is not None])
    glob=np.concatenate([x[1] for x in (sb,ob) if x is not None])
    def tensor(value):
        result=torch.from_numpy(np.ascontiguousarray(value))
        return result.pin_memory() if pin else result
    return dict(board=tensor(boards),glob=tensor(glob),nsp=len(sids),nold=len(aids),
                sb=[tensor(x) for x in sb[2:]] if sb is not None else None,
                ob=[tensor(x) for x in ob[2:]] if ob is not None else None,mirror=mirror)

def copy_batch(host,device,non_blocking=True):
    def transfer(x):return x.to(device,non_blocking=non_blocking)
    board,glob=transfer(host['board']),transfer(host['glob'])
    return dict(board=board,glob=glob,nsp=host['nsp'],nold=host['nold'],mirror=host['mirror'],
        sb=[transfer(x) for x in host['sb']] if host['sb'] is not None else None,
        ob=[transfer(x) for x in host['ob']] if host['ob'] is not None else None)

def finish_batch(batch):
    board,glob,n=batch['board'],batch['glob'],batch['nsp']
    sb=(board[:n],glob[:n],*batch['sb']) if batch['sb'] is not None else None
    if batch['ob'] is not None:
        score,outcome,action=batch['ob']
        if batch['mirror']:
            # Same RNG draws and reflection as mirror_batch, without its two
            # GPU-to-host synchronizations (any() and mirrored.sum()).
            mirrored=torch.rand(len(action),device=board.device)<.5
            reflected=board[n:].flip(-1)
            reflected[:,17]=torch.linspace(-1.,1.,9,device=board.device)[None,None,:]
            board[n:]=torch.where(mirrored[:,None,None,None],reflected,board[n:])
            source,target=action//90,action%90
            reflected_action=(source//9*9+8-source%9)*90+(target//9*9+8-target%9)
            action=torch.where(mirrored,reflected_action,action)
        ob=(board[n:],glob[n:],score,outcome,action)
    else:ob=None
    return board,glob,sb,ob

class PrefetchedBatches:
    """At most two host batches plus one GPU transfer; no training RNG ahead."""
    def __init__(self,sp,abj,order,batch_size,rng,device,mirror=True):
        self.sp,self.abj,self.order,self.size,self.rng,self.device=sp,abj,order,batch_size,rng,device
        self.mirror=mirror;self.pool=ThreadPoolExecutor(max_workers=1,thread_name_prefix='batch-decode')
        self.stream=torch.cuda.Stream(device=device)
        self.offset=0;self.future=None;self.pending=None;self.retained=[]
        self._submit()
        self._stage()

    def _submit(self):
        if self.offset<len(self.order):
            ids=self.order[self.offset:self.offset+self.size]
            self.offset+=len(ids)
            self.future=self.pool.submit(host_batch,self.sp,self.abj,ids,self.rng,self.mirror,True)
        else:self.future=None

    def _stage(self):
        if self.future is None:self.pending=None;return
        host=self.future.result();self._submit()
        with torch.cuda.stream(self.stream):
            gpu=copy_batch(host,self.device)
            event=torch.cuda.Event();event.record(self.stream)
        self.pending=(host,gpu,event)

    def __iter__(self):return self
    def __next__(self):
        if self.pending is None:raise StopIteration
        host,gpu,event=self.pending
        torch.cuda.current_stream(self.device).wait_event(event)
        # Keep pinned memory alive until its own transfer event has completed.
        self.retained=[item for item in self.retained if not item[1].query()]
        self.retained.append((host,event))
        def record(value):
            if isinstance(value,torch.Tensor):value.record_stream(torch.cuda.current_stream(self.device))
            elif isinstance(value,(list,tuple)):
                for x in value:record(x)
        record([gpu['board'],gpu['glob'],gpu['sb'],gpu['ob']])
        self._stage()
        return finish_batch(gpu)

    def close(self):
        self.pool.shutdown(wait=True,cancel_futures=True)
        self.stream.synchronize();self.retained=[];self.pending=None

def make_vector_batch(sp,abj,ids,rng,device,mirror=True,pin=False):
    return finish_batch(copy_batch(host_batch(sp,abj,ids,rng,mirror,pin),device,False))
