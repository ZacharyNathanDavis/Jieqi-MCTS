"""Five-epoch champion fine-tuning over every qualified SP/new-ABJ training row."""
import argparse
import copy
import json
import math
from pathlib import Path
import sys
import time
import os
from contextlib import closing, nullcontext

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from cloud.selftrain.common import atomic_json,digest,exclusive_lock,object_hash
from cloud.selftrain.mixed import mixed_batch,mixed_loss,evaluate_abj,export_parity
from cloud.selftrain.train import load_model,atomic_torch_save
from compact_cnn_dataset import DTYPE
from packed_selfplay_dataset import PackedRows
from train_graph_selfplay_candidate import evaluate,make_batch
from train_cnn_v2_candidate import export_policy_onnx
from full_training_pipeline import PrefetchedBatches

def epoch_order(sp,abj,rng):
    return rng.permutation(np.concatenate([sp,-abj-1]))

def lr_factor(step,total,warmup=64):
    if step<warmup:return .1+.9*(step+1)/warmup
    fraction=min(1,max(0,(step-warmup)/max(1,total-warmup)))
    return .1+.45*(1+math.cos(math.pi*fraction))

def freeze_bn(model):
    model.train()
    for module in model.modules():
        if isinstance(module,nn.modules.batchnorm._BatchNorm):module.eval()

@torch.no_grad()
def validation(model,sp,spval,abj,abjval,device,batch,sp_share):
    with torch.autocast('cuda',dtype=torch.float16):
        sm=evaluate(model,sp,spval,device,batch,0,.01)
    am=evaluate_abj(model,abj,abjval,device,batch)
    objective=sp_share*(sm['value_brier_result']+.01*sm['policy_cross_entropy_masked_visits'])
    objective+=(1-sp_share)*(am['value_brier_result']+.01*am['policy_cross_entropy'])
    return dict(selfplay=sm,abj=am,objective=objective)

@torch.no_grad()
def surprise(anchor,sp,indices,device,batch,out):
    path=out/'surprise_weights.npy'
    if path.exists():sp.weights[:]=np.load(path);return
    raw=np.zeros(len(sp),dtype='f4')
    for start in range(0,len(indices),batch):
        ids=indices[start:start+batch]
        b,g,actions,counts,mask=make_batch(sp,ids,device,False,np.random.default_rng(0))[:5]
        with torch.autocast('cuda',dtype=torch.float16):_,logits=anchor(b,g)
        logp=F.log_softmax(logits.float().gather(1,actions).masked_fill(~mask,torch.finfo(torch.float32).min),1)
        target=counts/counts.sum(1,keepdim=True)
        raw[ids]=(target*(target.clamp_min(1e-12).log()-logp)).sum(1).clamp_min(0).cpu().numpy()
        if start%(batch*64)==0:atomic_json(out/'progress.json',dict(state='SURPRISE',positions=start+len(ids),total=len(indices)))
    mean=float(raw[indices].mean())
    if mean>1e-8:
        base=.5+.5*raw/mean;low,high=0.,8.
        for _ in range(48):
            scale=(low+high)/2
            if np.minimum(base[indices]*scale,4).mean()<1:low=scale
            else:high=scale
        weights=np.minimum(base*((low+high)/2),4).astype('f4')
    else:weights=np.ones(len(sp),dtype='f4')
    sp.weights[:]=weights;np.save(path,weights)
    atomic_json(out/'surprise.json',dict(mean_kl=mean,cap=4,mean_weight=float(weights[indices].mean())))

def train(args):
    data=args.data.resolve();out=data/'training';out.mkdir(exist_ok=True)
    with exclusive_lock(out/'train.lock'):
        torch.set_num_threads(args.cpu_threads);torch.manual_seed(args.seed)
        if not torch.cuda.is_available():raise ValueError('CUDA required')
        torch.backends.cudnn.benchmark=True
        device=torch.device('cuda');rng=np.random.default_rng(args.seed)
        readiness=json.loads((data/'ready_for_training.json').read_text())
        parent=readiness['parent'];parent_path=Path(parent['checkpoint'])
        assert digest(parent_path)==parent['checkpoint_sha256']
        assert digest(parent['onnx'])==parent['onnx_sha256']
        sp=PackedRows(data/'packed_selfplay');sptrain,spval=sp.split()
        abj=np.load(data/'new_abj_cache/rows.npy',mmap_mode='r')
        abj_validation=np.load(data/'new_abj_cache/validation.npy',mmap_mode='r')
        assert abj.dtype==DTYPE
        abjtrain=np.flatnonzero(abj_validation==0);abjval=np.flatnonzero(abj_validation==1)
        assert len(sptrain)>0 and len(spval)>0 and len(abjtrain)>0 and len(abjval)>0
        sp_share=len(sptrain)/(len(sptrain)+len(abjtrain))
        plan=dict(epochs=args.epochs,batch_size=args.batch_size,seed=args.seed,parent=parent,
            selfplay_train_positions=len(sptrain),selfplay_validation_positions=len(spval),
            new_abj_train_positions=len(abjtrain),new_abj_validation_positions=len(abjval),
            source_selfplay_sha256=digest(data/'all_selfplay_manifest.json'),
            source_abj_split_sha256=digest(data/'new_abj_split.json'),
            sp_cache_manifest_sha256=digest(data/'packed_selfplay/manifest.json'),
            abj_cache_manifest_sha256=digest(data/'new_abj_cache/manifest.json'),
            all_training_rows_once_per_epoch=True,old_abj_included=False,
            learning_rate=3e-5,schedule='64-step warmup + cosine to10%',weight_decay=1e-4,
            bn_stats_frozen=True,mirror_probability=.5,policy_weight=.01,
            sp_anchor_value=.05,sp_anchor_policy=.02,surprise_cap=4,
            selfplay_value='terminal0/.5/1',selfplay_policy='complete masked legal visits',
            new_abj_value='.7 sigmoid(score/409.39899034)+.3 terminal',new_abj_policy='played move one-hot',
            validation_objective_selfplay_weight=sp_share,automatic_promotion=False,
            validation_has_no_gradient=True,validation_all_rows=True)
        identity=object_hash(plan)
        if (out/'plan.json').exists():assert json.loads((out/'plan.json').read_text())==plan
        atomic_json(out/'plan.json',plan);atomic_json(out/'pid.json',dict(pid=os.getpid()))
        if (out/'summary.json').exists():return
        parent_checkpoint=torch.load(parent_path,map_location='cpu',weights_only=False)
        model=load_model(torch,parent_checkpoint,device)
        anchor=load_model(torch,parent_checkpoint,device).eval()
        for parameter in anchor.parameters():parameter.requires_grad_(False)
        architecture={key:parent_checkpoint[key] for key in ('channels','blocks','policy_dim','architecture','model_config') if key in parent_checkpoint}
        bn={k:v.clone() for k,v in model.state_dict().items() if any(name in k for name in ('running_mean','running_var','num_batches_tracked'))}
        optimizer=torch.optim.AdamW(model.parameters(),lr=3e-5,weight_decay=1e-4)
        scaler=torch.amp.GradScaler('cuda',init_scale=4096)
        history=[];done=step=best_epoch=0
        if (out/'resume.pt').exists():
            state=torch.load(out/'resume.pt',map_location='cpu',weights_only=False);assert state['identity']==identity
            model.load_state_dict(state['state_dict'],strict=True)
            optimizer.load_state_dict(state['optimizer']);scaler.load_state_dict(state['scaler'])
            rng.bit_generator.state=state['rng'];torch.set_rng_state(state['torch_rng']);torch.cuda.set_rng_state_all(state['cuda_rng'])
            history,done,step,best,best_epoch=state['history'],state['epoch'],state['step'],state['best'],state['best_epoch']
        surprise(anchor,sp,sptrain,device,args.batch_size,out)
        if not (out/'baseline.json').exists():
            atomic_json(out/'progress.json',dict(state='VALIDATING_PARENT',epochs=args.epochs))
            baseline=validation(anchor,sp,spval,abj,abjval,device,args.batch_size,sp_share)
            atomic_json(out/'baseline.json',baseline)
        else:baseline=json.loads((out/'baseline.json').read_text())
        if not done:
            best=baseline['objective']
            atomic_torch_save(torch,{**architecture,'state_dict':model.state_dict(),'epoch':0,
                'metrics':baseline,'parent_sha256':parent['checkpoint_sha256'],'identity':identity},out/'best.pt')
        total=len(sptrain)+len(abjtrain);steps=math.ceil(total/args.batch_size)*args.epochs
        atomic_json(out/'pipeline.json',dict(pipeline=args.pipeline,version=1,
            cpu_threads=args.cpu_threads,
            vectorized_decode=args.pipeline=='prefetch',pinned_async_copy=args.pipeline=='prefetch',
            training_identity=identity,resumed_after_epoch=done,algorithm_changed=False))
        for epoch in range(done+1,args.epochs+1):
            freeze_bn(model);order=epoch_order(sptrain,abjtrain,rng)
            assert len(order)==total
            begin=time.monotonic();seen=loss_sum=skips=0
            def legacy_batches():
                for start in range(0,len(order),args.batch_size):
                    yield mixed_batch(sp,abj,order[start:start+args.batch_size],device,rng)
            batches=(PrefetchedBatches(sp,abj,order,args.batch_size,rng,device)
                     if args.pipeline=='prefetch' else legacy_batches())
            with closing(batches) if args.pipeline=='prefetch' else nullcontext(batches):
              for batch in batches:
                batch_count=len(batch[0])
                for group in optimizer.param_groups:group['lr']=3e-5*lr_factor(step,steps)
                optimizer.zero_grad(set_to_none=True)
                with torch.autocast('cuda',dtype=torch.float16):loss=mixed_loss(model,anchor,batch)
                if not torch.isfinite(loss):raise ValueError('nonfinite loss')
                scaler.scale(loss).backward();scaler.unscale_(optimizer)
                norm=torch.nn.utils.clip_grad_norm_(model.parameters(),5)
                before=scaler.get_scale();scaler.step(optimizer);scaler.update()
                skips+=int(scaler.get_scale()<before);step+=1;seen+=batch_count;loss_sum+=float(loss.detach())*batch_count
                if step%32==0 or seen==total:
                    progress=dict(state='TRAINING',epoch=epoch,epochs=args.epochs,positions=seen,epoch_positions=total,
                        step=step,batch_size=batch_count,loss=float(loss.detach()),lr=optimizer.param_groups[0]['lr'],
                        gradient_norm=float(norm) if torch.isfinite(norm) else None,skipped_steps=skips,
                        seconds=time.monotonic()-begin,cuda_peak_gib=torch.cuda.max_memory_allocated()/1024**3)
                    atomic_json(out/'progress.json',progress);print(json.dumps(progress),flush=True)
            assert all(torch.equal(v,model.state_dict()[key]) for key,v in bn.items())
            atomic_json(out/'progress.json',dict(state='VALIDATING',epoch=epoch,epochs=args.epochs))
            metrics=validation(model,sp,spval,abj,abjval,device,args.batch_size,sp_share)
            history.append(dict(epoch=epoch,train_loss=loss_sum/seen,seconds=time.monotonic()-begin,**metrics))
            checkpoint={**architecture,'state_dict':model.state_dict(),'epoch':epoch,'identity':identity,
                        'metrics':metrics,'parent_sha256':parent['checkpoint_sha256']}
            atomic_torch_save(torch,checkpoint,out/f'epoch{epoch:02d}.pt')
            if metrics['objective']<best:
                best,best_epoch=metrics['objective'],epoch;atomic_torch_save(torch,checkpoint,out/'best.pt')
            atomic_torch_save(torch,{**checkpoint,'optimizer':optimizer.state_dict(),'scaler':scaler.state_dict(),
                'rng':rng.bit_generator.state,'torch_rng':torch.get_rng_state(),'cuda_rng':torch.cuda.get_rng_state_all(),
                'history':history,'best':best,'best_epoch':best_epoch,'step':step},out/'resume.pt')
            atomic_json(out/'history.json',history)
            atomic_json(out/'progress.json',dict(state='EPOCH_COMPLETE',epoch=epoch,epochs=args.epochs,best_epoch=best_epoch,**metrics))
        chosen=torch.load(out/'best.pt',map_location='cpu',weights_only=False)
        exported=load_model(torch,chosen,torch.device('cpu')).eval()
        export_policy_onnx(exported,out/'candidate.tmp.onnx',torch.device('cpu'))
        (out/'candidate.tmp.onnx').replace(out/'candidate.onnx')
        atomic_json(out/'export_parity.json',export_parity(exported,out/'candidate.onnx',sp,spval))
        atomic_json(out/'summary.json',dict(state='COMPLETE',epochs=args.epochs,best_epoch=best_epoch,history=history,
            parent=parent,baseline=baseline,best_metrics=chosen['metrics'],automatic_promotion=False,
            best_pt_sha256=digest(out/'best.pt'),onnx_sha256=digest(out/'candidate.onnx'),
            all_rows_once_per_epoch=True,old_abj_included=False))
        atomic_json(out/'progress.json',dict(state='COMPLETE',epochs=args.epochs,best_epoch=best_epoch))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--data',type=Path,required=True)
    p.add_argument('--epochs',type=int,default=5);p.add_argument('--batch-size',type=int,default=1024)
    p.add_argument('--seed',type=int,default=2026112221)
    p.add_argument('--pipeline',choices=('legacy','prefetch'),default='prefetch')
    p.add_argument('--cpu-threads',type=int,default=6);args=p.parse_args()
    try:train(args)
    except BaseException as exc:
        (args.data/'training').mkdir(exist_ok=True)
        atomic_json(args.data/'training/failure.json',dict(error=repr(exc),time=time.time()));raise
