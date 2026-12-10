"""Train the independent NBT model from scratch on all old/new ABJ rows."""
import argparse
from contextlib import closing
import copy
import json
import math
import os
from pathlib import Path
import signal
import sys
import time
import numpy as np
import torch
from torch.nn import functional as F

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from cloud.selftrain.common import atomic_json,digest,object_hash,exclusive_lock,now
from cloud.selftrain.train import atomic_torch_save
from network_model_factory import load_checkpoint_model,export_checkpoint_model
from nbt_abj_data import ABJPools,ABJPrefetch,weighted_loss
from train_cnn_v2_candidate import target_probabilities,result_targets

STOP=False
def request_stop(signum,frame):
    global STOP
    STOP=True

def lr_factor(step,total,warmup):
    if step<warmup:return .1+.9*(step+1)/max(1,warmup)
    fraction=min(1.,max(0.,(step-warmup)/max(1,total-warmup)))
    return .1+.45*(1+math.cos(math.pi*fraction))

def gpu_batch(host,start,end,device):
    return tuple(x[start:end].to(device,non_blocking=True) for x in host)

def checkpoint(model,**extra):
    """Keep the model's exact NBT2/NBT3 identity in probe/resume/best files."""
    if model.architecture=='jieqi_nbt3_256x128_4x3_ff256_v1':
        from jieqi_nbt3_network import checkpoint as pack
    elif model.architecture=='jieqi_nbt2_transformer_v1':
        from jieqi_nbt_transformer import checkpoint as pack
    else:raise ValueError('ABJ NBT trainer requires an explicit supported NBT architecture')
    return pack(model,**extra)

def policy_actions(model,actions):
    # Dataset mirror augmentation happens first in full source90/target90 IDs.
    # Remap only at the loss boundary; never rewrite shared datasets/caches.
    if model.architecture=='jieqi_nbt3_256x128_4x3_ff256_v1':
        return model.encode_actions(actions)
    if model.architecture!='jieqi_nbt2_transformer_v1':
        raise ValueError('unsupported NBT policy architecture')
    return actions

@torch.no_grad()
def evaluate(model,pools,device,batch,dtype,out,epoch):
    model.eval();metrics=[]
    for index,ids in enumerate(pools.validation):
        totals=torch.zeros(4,device=device,dtype=torch.float64)
        begin=time.monotonic();seen=0
        with closing(ABJPrefetch(pools,ids,batch,0,mirror=False)) as batches:
            for host in batches:
                b,g,score,outcome,action,weight=gpu_batch(host,0,len(host[0]),device)
                with torch.autocast('cuda',dtype=dtype):p,logits=model(b,g)
                p,logits=p.float(),logits.float()
                action=policy_actions(model,action)
                target=target_probabilities(score,outcome,409.39899034,.7)
                result=result_targets(outcome)
                totals+=torch.stack(((p-target).square().sum(),(p-result).square().sum(),
                    F.cross_entropy(logits,action,reduction='sum'),(logits.argmax(-1)==action).sum())).double()
                seen+=len(b)
                if seen%(batch*100)==0 or seen==len(ids):
                    atomic_json(out/'progress.json',dict(state='VALIDATING',epoch=epoch,pool=pools.info[index]['name'],
                        positions=seen,total=len(ids),seconds=time.monotonic()-begin,updated=now()))
        values=(totals/len(ids)).cpu().tolist()
        metrics.append(dict(pool=pools.info[index]['name'],weight=float(pools.weights[index]),positions=len(ids),
            value_mse_target=values[0],value_brier_result=values[1],policy_cross_entropy=values[2],
            policy_top1_accuracy=values[3],seconds=time.monotonic()-begin))
    denominator=sum(m['positions']*m['weight'] for m in metrics)
    objective=sum(m['positions']*m['weight']*(m['value_mse_target']+.01*m['policy_cross_entropy']) for m in metrics)/denominator
    return dict(pools=metrics,objective=objective,selection='source-weighted target MSE + .01 policy CE',
                validation_no_augmentation=True,validation_all_rows=True)


def probe_microbatch(model,pools,args,device,dtype,out):
    """Disposable training steps choose a memory-safe microbatch; weights discarded."""
    rows=pools.train_ids[:args.batch_size]
    host=pools.host_batch(rows,np.random.default_rng(0),mirror=False)
    records=[];initial={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
    for size in (128,256,512,1024):
        if size>args.batch_size:continue
        probe=load_checkpoint_model(checkpoint(model),device).train()
        optimizer=torch.optim.AdamW(probe.parameters(),lr=3e-4,fused=True)
        try:
            torch.cuda.reset_peak_memory_stats()
            elapsed=[]
            b,g,score,outcome,action,weight=gpu_batch(host,0,size,device)
            action=policy_actions(probe,action)
            for trial in range(3):
                torch.cuda.synchronize();begin=time.monotonic()
                optimizer.zero_grad(set_to_none=True)
                with torch.autocast('cuda',dtype=dtype):
                    p,logits=probe(b,g)
                    loss=weighted_loss(p,logits,score,outcome,action,weight,float(weight.sum()))
                loss.backward();torch.nn.utils.clip_grad_norm_(probe.parameters(),5.);optimizer.step()
                torch.cuda.synchronize()
                if not torch.isfinite(loss):raise ValueError('nonfinite microbatch probe')
                elapsed.append(time.monotonic()-begin)
            peak=torch.cuda.max_memory_allocated()
            records.append(dict(microbatch=size,seconds=float(np.median(elapsed[1:])),
                positions_per_second=size/float(np.median(elapsed[1:])),peak_bytes=peak,state='OK'))
        except torch.cuda.OutOfMemoryError:
            records.append(dict(microbatch=size,state='OOM'))
        finally:
            del probe,optimizer
            b=g=score=outcome=action=weight=p=logits=loss=None
            torch.cuda.empty_cache()
        atomic_json(out/'microbatch_probe.json',dict(disposable=True,records=records))
        if records[-1]['state']=='OOM':break
    safe=[r for r in records if r['state']=='OK' and r['peak_bytes']<.85*torch.cuda.get_device_properties(0).total_memory]
    if not safe:raise RuntimeError('no memory-safe microbatch')
    selected=max(safe,key=lambda r:r['positions_per_second'])['microbatch']
    assert all(torch.equal(initial[k],v.cpu()) for k,v in model.state_dict().items())
    atomic_json(out/'microbatch_probe.json',dict(disposable=True,records=records,selected=selected,
        original_weights_unchanged=True,effective_batch=args.batch_size))
    return selected


def train(args):
    out=args.out.resolve();out.mkdir(parents=True,exist_ok=True)
    with exclusive_lock(out/'training.lock'):
        if args.batch_size!=1024:raise ValueError('authorized effective batch is 1024')
        torch.set_num_threads(args.cpu_threads);torch.manual_seed(args.seed)
        if not torch.cuda.is_available():raise ValueError('CUDA unavailable')
        device=torch.device('cuda')
        if not torch.cuda.is_bf16_supported():raise ValueError('BF16 training requires a supported CUDA GPU')
        dtype=torch.bfloat16
        torch.backends.cuda.matmul.allow_tf32=False
        torch.backends.cudnn.allow_tf32=False
        torch.backends.cudnn.benchmark=True
        config=json.loads(args.config.read_text())
        assert config['selfplay_included'] is False
        assert all(s['weight']==(1 if s['name']=='old_abj_5120' else 3) for s in config['sources'])
        atomic_json(out/'progress.json',dict(state='VERIFYING_ALL_DATA',updated=now()))
        pools=ABJPools(config['sources'])
        initial=torch.load(args.initialized,map_location='cpu',weights_only=False)
        if initial.get('architecture') not in ('jieqi_nbt2_transformer_v1','jieqi_nbt3_256x128_4x3_ff256_v1') or initial.get('trained') is not False:
            raise ValueError('from-scratch training requires a supported untrained NBT checkpoint')
        model=load_checkpoint_model(initial,device)
        assert not any(isinstance(x,torch.nn.modules.batchnorm._BatchNorm) for x in model.modules())
        fixed=dict(architecture=model.architecture,model_config=copy.deepcopy(model.model_config),initialized_sha256=digest(args.initialized),
            source_config_sha256=digest(args.config),pools=pools.info,train_positions=len(pools.train_ids),
            validation_positions=sum(map(len,pools.validation)),epochs=args.epochs,effective_batch=args.batch_size,
            initialization='random NBT initialization; no CNN fine-tuning',selfplay_included=False,
            all_train_rows_once_per_epoch=True,loss_weights=dict(old=1,new=3),
            mean_training_weight=float(pools.mean_train_weight),weighted_loss_normalization='global mean source weight',
            value_target='.7 sigmoid(stm_score/409.39899034)+.3 terminal(0,.5,1)',
            policy_target=('ABJ played move one-hot over pinned geometry2550 logits' if hasattr(model,'encode_actions')
                           else 'ABJ played move one-hot over 8100 logits'),policy_weight=.01,
            mirror_probability=.5,validation='original whole-game holdouts retained; all rows; no augmentation',
            learning_rate=args.learning_rate,warmup_steps=1000,schedule='cosine decay to10%',
            precision='bf16 autocast; FP32 heads, norms, losses and optimizer states',
            optimizer='AdamW fused',weight_decay=1e-4,gradient_clip=5.,seed=args.seed,
            automatic_promotion=False,automatic_production_restart=False)
        identity=object_hash(fixed)
        if (out/'plan.json').exists():assert json.loads((out/'plan.json').read_text())==fixed
        else:atomic_json(out/'plan.json',fixed)
        atomic_json(out/'process.json',dict(pid=os.getpid(),started=now(),gpu=torch.cuda.get_device_name(0),torch=torch.__version__))
        if (out/'summary.json').exists():return
        print(json.dumps(dict(event='PLAN',**fixed)),flush=True)
        resume=out/'resume.pt'
        state=torch.load(resume,map_location='cpu',weights_only=False) if resume.exists() else None
        if state:
            if state['identity']!=identity:raise ValueError('resume identity changed')
            model.load_state_dict(state['state_dict'],strict=True)
            microbatch=state['microbatch']
        elif args.microbatch:
            microbatch=args.microbatch
        else:
            atomic_json(out/'progress.json',dict(state='PROBING_TRAINING_BATCH',updated=now()))
            microbatch=probe_microbatch(model,pools,args,device,dtype,out)
            # Probes use disposable models and must not determine formal RNG state.
            torch.manual_seed(args.seed)
        optimizer=torch.optim.AdamW(model.parameters(),lr=args.learning_rate,weight_decay=1e-4,fused=True)
        epoch,offset,step,history,best,best_epoch=1,0,0,[],float('inf'),0
        if state:
            optimizer.load_state_dict(state['optimizer'])
            epoch,offset,step=state['next_epoch'],state['next_offset'],state['step']
            history,best,best_epoch=state['history'],state['best'],state['best_epoch']
            torch.set_rng_state(state['torch_rng']);torch.cuda.set_rng_state_all(state['cuda_rng'])
        total_steps=math.ceil(len(pools.train_ids)/args.batch_size)*args.epochs
        def save(next_epoch,next_offset):
            atomic_torch_save(torch,{**checkpoint(model,trained=True,identity=identity),
                'optimizer':optimizer.state_dict(),'next_epoch':next_epoch,'next_offset':next_offset,
                'step':step,'history':history,'best':best,'best_epoch':best_epoch,'microbatch':microbatch,
                'torch_rng':torch.get_rng_state(),'cuda_rng':torch.cuda.get_rng_state_all()},resume)
        for current_epoch in range(epoch,args.epochs+1):
            order=np.random.default_rng(np.random.SeedSequence([args.seed,current_epoch,1])).permutation(pools.train_ids)
            start=offset if current_epoch==epoch else 0
            # Augmentation is seeded by epoch and effective-batch ordinal, so
            # restarting mid-epoch preserves mirrors without replaying earlier rows.
            model.train();begin=time.monotonic();seen=start;loss_total=0.;measured=0
            with ThreadedEpochBatches(pools,order,args.batch_size,args.seed,current_epoch,start) as batches:
                for host in batches:
                    n=len(host[0]);factor=lr_factor(step,total_steps,1000)
                    for group in optimizer.param_groups:group['lr']=args.learning_rate*factor
                    optimizer.zero_grad(set_to_none=True)
                    measured_loss=torch.zeros((),device=device)
                    for micro in range(0,n,microbatch):
                        b,g,score,outcome,action,weight=gpu_batch(host,micro,min(n,micro+microbatch),device)
                        action=policy_actions(model,action)
                        with torch.autocast('cuda',dtype=dtype):
                            p,logits=model(b,g)
                            loss=weighted_loss(p,logits,score,outcome,action,weight,n*pools.mean_train_weight)
                        if not torch.isfinite(loss):raise ValueError('nonfinite training loss')
                        loss.backward();measured_loss+=loss.detach()
                    norm=torch.nn.utils.clip_grad_norm_(model.parameters(),5.)
                    if not torch.isfinite(norm):raise ValueError('nonfinite gradients')
                    optimizer.step();step+=1;seen+=n;measured+=n
                    loss_total+=float(measured_loss)*n
                    if step%20==0 or seen==len(order):
                        progress=dict(state='TRAINING',epoch=current_epoch,epochs=args.epochs,step=step,
                            positions=seen,epoch_positions=len(order),effective_batch=n,microbatch=microbatch,
                            loss=float(measured_loss),mean_loss=loss_total/measured,gradient_norm=float(norm),
                            lr=optimizer.param_groups[0]['lr'],seconds=time.monotonic()-begin,
                            positions_per_second=measured/max(.001,time.monotonic()-begin),updated=now(),
                            peak_gpu_gib=torch.cuda.max_memory_allocated()/1024**3)
                        atomic_json(out/'progress.json',progress);print(json.dumps(progress),flush=True)
                    if step%1000==0 or STOP:save(current_epoch,seen)
                    if STOP:
                        atomic_json(out/'progress.json',dict(state='PAUSED',epoch=current_epoch,positions=seen,updated=now()))
                        return
            metrics=evaluate(model,pools,device,microbatch,dtype,out,current_epoch)
            row=dict(epoch=current_epoch,train_loss=loss_total/max(1,measured),
                trained_positions=len(order),seconds=time.monotonic()-begin,**metrics)
            history.append(row)
            saved=checkpoint(model,trained=True,epoch=current_epoch,metrics=metrics,identity=identity)
            atomic_torch_save(torch,saved,out/f'epoch{current_epoch:02d}.pt')
            if metrics['objective']<best:
                best,best_epoch=metrics['objective'],current_epoch
                atomic_torch_save(torch,saved,out/'best.pt')
            atomic_json(out/'history.json',history)
            save(current_epoch+1,0)
            atomic_json(out/'progress.json',dict(state='EPOCH_COMPLETE',epoch=current_epoch,epochs=args.epochs,
                best_epoch=best_epoch,updated=now(),**metrics))
            print(json.dumps(dict(event='EPOCH_COMPLETE',best_epoch=best_epoch,**row)),flush=True)
        chosen=torch.load(out/'best.pt',map_location='cpu',weights_only=False)
        exported=load_checkpoint_model(chosen,'cpu').eval()
        export_checkpoint_model(exported,out/'candidate.onnx',torch.device('cpu'))
        parity=export_check(exported,pools,out/'candidate.onnx')
        atomic_json(out/'export_parity.json',parity)
        summary=dict(state='COMPLETE',best_epoch=best_epoch,best_objective=best,history=history,
            architecture=model.architecture,checkpoint_sha256=digest(out/'best.pt'),onnx_sha256=digest(out/'candidate.onnx'),
            trained=True,champion_modified=False,production_remains_paused=True,completed=now())
        atomic_json(out/'summary.json',summary);atomic_json(out/'progress.json',summary)


class ThreadedEpochBatches:
    def __init__(self,pools,order,batch,seed,epoch,start):
        from concurrent.futures import ThreadPoolExecutor
        self.pool=ThreadPoolExecutor(max_workers=1,thread_name_prefix='abj-training-decode')
        self.pools,self.order,self.batch,self.seed,self.epoch,self.offset=pools,order,batch,seed,epoch,start
        self.future=None;self.submit()
    def submit(self):
        if self.offset>=len(self.order):self.future=None;return
        ids=self.order[self.offset:self.offset+self.batch]
        rng=np.random.default_rng(np.random.SeedSequence([self.seed,self.epoch,2,self.offset//self.batch]))
        self.offset+=len(ids)
        self.future=self.pool.submit(self.pools.host_batch,ids,rng,True,True)
    def __iter__(self):return self
    def __next__(self):
        if self.future is None:raise StopIteration
        result=self.future.result();self.submit();return result
    def __enter__(self):return self
    def __exit__(self,*exc):self.pool.shutdown(wait=True,cancel_futures=True)


@torch.no_grad()
def export_check(model,pools,path):
    import onnxruntime as ort
    options=ort.SessionOptions();options.intra_op_num_threads=2;options.inter_op_num_threads=1
    session=ort.InferenceSession(str(path),options,providers=['CPUExecutionProvider'])
    results=[]
    for batch in (1,7,32):
        ids=np.concatenate([x[:batch] for x in pools.validation])[:batch]
        host=pools.host_batch(ids,np.random.default_rng(0),mirror=False,pin=False)
        expected=(model.forward_full(host[0],host[1]) if hasattr(model,'forward_full')
                  else model(host[0],host[1]))
        actual=session.run(None,dict(board=host[0].numpy(),global_features=host[1].numpy()))
        error=[float(np.max(np.abs(x.detach().numpy()-y))) for x,y in zip(expected,actual)]
        if error[0]>2e-4 or error[1]>.02:raise ValueError('trained optimized ONNX parity failed')
        results.append(dict(batch=batch,value_max_abs=error[0],logits_max_abs=error[1]))
    return dict(state='PASS',results=results,trained_checkpoint=True)


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--config',type=Path,required=True);p.add_argument('--out',type=Path,required=True)
    p.add_argument('--initialized',type=Path,required=True);p.add_argument('--epochs',type=int,default=5)
    p.add_argument('--batch-size',type=int,default=1024);p.add_argument('--microbatch',type=int,default=0)
    p.add_argument('--cpu-threads',type=int,default=6);p.add_argument('--learning-rate',type=float,default=3e-4)
    p.add_argument('--seed',type=int,default=20261123)
    args=p.parse_args();signal.signal(signal.SIGTERM,request_stop);signal.signal(signal.SIGINT,request_stop)
    try:train(args)
    except BaseException as exc:
        args.out.mkdir(parents=True,exist_ok=True)
        atomic_json(args.out/'failure.json',dict(error=repr(exc),at=now()))
        atomic_json(args.out/'progress.json',dict(state='FAILED',error=repr(exc),at=now()))
        raise

if __name__=='__main__':main()
