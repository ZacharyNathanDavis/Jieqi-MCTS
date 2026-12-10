"""Single local hybrid candidate: disk replay, accumulation and exact epoch resume."""
import argparse
import copy
import json
import math
import os
from pathlib import Path
import sys
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from cloud.selftrain.common import atomic_json,digest,exclusive_lock,object_hash
from cloud.selftrain.mixed import mixed_batch,mixed_loss,mixed_order,validate,export_parity
from cloud.selftrain.train import atomic_torch_save
from compact_cnn_dataset import open_dataset
from jieqi_hybrid_network import ARCHITECTURE,CONFIG
from network_model_factory import load_checkpoint_model
from packed_selfplay_dataset import PackedRows
from train_cnn_v2_candidate import export_policy_onnx
from train_graph_selfplay_candidate import make_batch


def parameter_groups(model):
    old,new=[],[]
    for name,p in model.named_parameters():
        (new if name.startswith('attention.') else old).append(p)
    return [{'params':old,'lr':3e-5,'base_lr':3e-5,'role':'inherited'},
            {'params':new,'lr':1e-4,'base_lr':1e-4,'role':'new_attention'}]


def learning_rate_factor(step,total,warmup=64):
    if step<warmup:
        return .1+.9*(step+1)/warmup
    progress=min(1.,max(0.,(step-warmup)/max(1,total-warmup)))
    return .1+.9*.5*(1+math.cos(math.pi*progress))


def freeze_bn(model):
    model.train()
    for module in model.modules():
        if isinstance(module,nn.modules.batchnorm._BatchNorm):
            module.eval()


@torch.no_grad()
def surprise(anchor,records,ids,device,batch,out):
    raw=np.zeros(len(records),np.float32)
    for start in range(0,len(ids),batch):
        selected=ids[start:start+batch]
        b,g,actions,counts,mask=make_batch(records,selected,device,False,np.random.default_rng(0))[:5]
        with torch.autocast('cuda',dtype=torch.float16):
            _,logits=anchor(b,g)
        logp=F.log_softmax(logits.float().gather(1,actions).masked_fill(~mask,torch.finfo(torch.float32).min),dim=1)
        target=counts/counts.sum(1,keepdim=True)
        raw[selected]=(target*(target.clamp_min(1e-12).log()-logp)).sum(1).clamp_min(0).cpu().numpy()
        if start%(batch*32)==0:
            atomic_json(out/'progress.json',dict(state='SURPRISE',positions=start+len(selected),total=len(ids)))
    mean=float(raw[ids].mean())
    if mean>1e-8:
        base=.5+.5*raw/mean
        low,high=0.,8.
        for _ in range(48):
            scale=(low+high)/2
            if np.minimum(base[ids]*scale,4).mean()<1:low=scale
            else:high=scale
        weights=np.minimum(base*((low+high)/2),4).astype(np.float32)
    else:weights=np.ones(len(records),np.float32)
    records.weights[:]=weights
    np.save(out/'surprise_weights.npy',weights)
    atomic_json(out/'surprise.json',dict(cap=4,mean_kl=mean,mean_weight=float(weights[ids].mean()),
                                       max_weight=float(weights[ids].max())))


def train(args):
    out=args.out.resolve()
    if out.is_relative_to((ROOT/'baselines').resolve()):raise ValueError('frozen baseline is immutable')
    out.mkdir(parents=True,exist_ok=True)
    with exclusive_lock(out/'train.lock'):
        return run_locked(args,out)


def run_locked(args,out):
    torch.set_num_threads(4)
    torch.manual_seed(args.seed)
    rng=np.random.default_rng(args.seed)
    if not torch.cuda.is_available():raise ValueError('CUDA unavailable; no CPU fallback')
    torch.backends.cudnn.benchmark=True
    device=torch.device('cuda')
    record=PackedRows(args.data/'packed')
    train_ids,val_ids=record.split()
    abj,oldtrain,oldval,oldinfo=open_dataset(args.data/'full_compact.bin')
    init=torch.load(args.initialized,map_location='cpu',weights_only=False)
    pointer=json.loads((ROOT/'PRODUCTION.json').read_text())
    parent_path=ROOT/pointer['checkpoint']
    if digest(parent_path)!=pointer['checkpoint_sha256'] or init['parent_sha256']!=pointer['checkpoint_sha256']:
        raise ValueError('candidate parent no longer matches current champion')
    if init['architecture']!=ARCHITECTURE:raise ValueError('unexpected candidate architecture')
    teacher=out/'teacher_identity.json'
    if not teacher.exists():
        h=digest(args.data/'full_compact.bin')
        if h!='4389e9d51e1ec9b2d64216f44ed6eadd03e58df33fece064896491ed039239bc':raise ValueError('ABJ identity mismatch')
        atomic_json(teacher,{'sha256':h,'bytes':(args.data/'full_compact.bin').stat().st_size})
    plan=dict(architecture=ARCHITECTURE,model_config=copy.deepcopy(CONFIG),epochs=args.epochs,
        effective_batch=args.batch_size,microbatch=args.microbatch,validation_batch=args.microbatch,
        inherited_lr=3e-5,new_lr=1e-4,weight_decay=1e-4,lr_schedule='64-step warmup then cosine to 10%',
        parent_sha256=pointer['checkpoint_sha256'],initialized_sha256=digest(args.initialized),
        packed_manifest_sha256=digest(args.data/'packed/manifest.json'),
        teacher_sha256=json.loads(teacher.read_text())['sha256'],selfplay_train=len(train_ids),
        selfplay_validation=len(val_ids),selfplay_games=record.manifest['games'],
        old_abj_train_pool=len(oldtrain),old_abj_validation=len(oldval),
        old_abj_per_epoch=math.ceil(len(train_ids)/4),abj_sample_fraction=.2,seed=args.seed,
        freeze_bn=True,mirror=.5,value_target='SP terminal 0/0.5/1; ABJ .7 score sigmoid+.3 terminal',
        policy_target='SP legal visits; ABJ one-hot',anchor_value=.05,anchor_policy=.02,
        policy_weight=.01,surprise_cap=4,automatic_promotion=False)
    identity=object_hash(plan)
    if (out/'plan.json').exists() and json.loads((out/'plan.json').read_text())!=plan:raise ValueError('resume plan changed')
    atomic_json(out/'plan.json',plan)
    atomic_json(out/'pid.json',{'pid':os.getpid()})
    print(json.dumps({'event':'PLAN',**plan}),flush=True)
    if (out/'summary.json').exists():return
    model=load_checkpoint_model(init,device)
    parent=torch.load(parent_path,map_location='cpu',weights_only=False)
    anchor=load_checkpoint_model(parent,device).eval()
    for p in anchor.parameters():p.requires_grad_(False)
    bn={k:v.clone() for k,v in model.state_dict().items() if any(s in k for s in ('running_mean','running_var','num_batches_tracked'))}
    optimizer=torch.optim.AdamW(parameter_groups(model),weight_decay=1e-4)
    scaler=torch.amp.GradScaler('cuda',init_scale=4096.)
    architecture=dict(architecture=ARCHITECTURE,model_config=copy.deepcopy(CONFIG),channels=128,blocks=6,policy_dim=32)
    history=[];done=step=0;best_epoch=0
    if (out/'resume.pt').exists():
        state=torch.load(out/'resume.pt',map_location='cpu',weights_only=False)
        if state['identity']!=identity:raise ValueError('checkpoint identity changed')
        model.load_state_dict(state['state_dict'],strict=True)
        optimizer.load_state_dict(state['optimizer']);scaler.load_state_dict(state['scaler'])
        rng.bit_generator.state=state['batch_rng'];torch.set_rng_state(state['torch_rng'])
        torch.cuda.set_rng_state_all(state['cuda_rng'])
        history,done,step,best,best_epoch=state['history'],state['epoch'],state['step'],state['best'],state['best_epoch']
    weights=out/'surprise_weights.npy'
    if weights.exists():record.weights[:]=np.load(weights)
    else:surprise(anchor,record,train_ids,device,args.microbatch,out)
    if not (out/'baseline.json').exists():
        atomic_json(out/'progress.json',{'state':'VALIDATING_PARENT'})
        baseline=validate(anchor,record,val_ids,abj,oldval,device,args.microbatch)
        atomic_json(out/'baseline.json',baseline)
    else:baseline=json.loads((out/'baseline.json').read_text())
    if not done:
        # Epoch0 fallback is the actual initialized hybrid, not mislabeled CNN weights.
        atomic_json(out/'progress.json',{'state':'VALIDATING_INITIALIZED_HYBRID'})
        initial_metrics=validate(model,record,val_ids,abj,oldval,device,args.microbatch)
        best=initial_metrics['objective']
        atomic_json(out/'initialized_validation.json',initial_metrics)
        atomic_torch_save(torch,{**architecture,'state_dict':model.state_dict(),'epoch':0,
            'trained':False,'metrics':initial_metrics,'parent_sha256':pointer['checkpoint_sha256']},out/'best.pt')
    total_per_epoch=len(train_ids)+math.ceil(len(train_ids)/4)
    steps_per_epoch=math.ceil(total_per_epoch/args.batch_size)
    for epoch in range(done+1,args.epochs+1):
        freeze_bn(model)
        order=mixed_order(train_ids,oldtrain,rng)
        begin=time.monotonic();loss_sum=seen=skips=0
        for offset in range(0,len(order),args.batch_size):
            effective=order[offset:offset+args.batch_size]
            factor=learning_rate_factor(step,args.epochs*steps_per_epoch)
            for group in optimizer.param_groups:group['lr']=group['base_lr']*factor
            optimizer.zero_grad(set_to_none=True)
            effective_loss=0.
            for micro in range(0,len(effective),args.microbatch):
                ids=effective[micro:micro+args.microbatch]
                batch=mixed_batch(record,abj,ids,device,rng)
                with torch.autocast('cuda',dtype=torch.float16):loss=mixed_loss(model,anchor,batch)
                if not torch.isfinite(loss):raise ValueError('nonfinite hybrid loss')
                scaler.scale(loss*(len(ids)/len(effective))).backward()
                effective_loss+=float(loss.detach())*len(ids)
                del batch,loss
            scaler.unscale_(optimizer)
            norm=torch.nn.utils.clip_grad_norm_(model.parameters(),5.)
            prior=scaler.get_scale();scaler.step(optimizer);scaler.update()
            skipped=scaler.get_scale()<prior;skips+=int(skipped)
            seen+=len(effective);loss_sum+=effective_loss;step+=1
            if step%4==0 or seen==len(order):
                status=dict(state='TRAINING',epoch=epoch,epochs=args.epochs,positions=seen,
                    epoch_positions=len(order),effective_batch=len(effective),microbatch=args.microbatch,
                    loss=effective_loss/len(effective),gradient_norm=float(norm) if torch.isfinite(norm) else None,
                    step=step,skipped_steps=skips,amp_scale=scaler.get_scale(),
                    lr=[g['lr'] for g in optimizer.param_groups],seconds=time.monotonic()-begin,
                    cuda_peak_gib=torch.cuda.max_memory_allocated()/1024**3)
                atomic_json(out/'progress.json',status);print(json.dumps(status),flush=True)
        for k,v in bn.items():
            if not torch.equal(v,model.state_dict()[k]):raise ValueError('BN stats changed: '+k)
        atomic_json(out/'progress.json',{'state':'VALIDATING','epoch':epoch,'epochs':args.epochs})
        metrics=validate(model,record,val_ids,abj,oldval,device,args.microbatch)
        row={'epoch':epoch,'train_loss':loss_sum/seen,'seconds':time.monotonic()-begin,**metrics}
        history.append(row)
        checkpoint={**architecture,'state_dict':model.state_dict(),'epoch':epoch,'trained':True,
            'metrics':metrics,'identity':identity,'parent_sha256':pointer['checkpoint_sha256']}
        atomic_torch_save(torch,checkpoint,out/f'epoch{epoch:02d}.pt')
        if metrics['objective']<best:
            best,best_epoch=metrics['objective'],epoch
            atomic_torch_save(torch,checkpoint,out/'best.pt')
        atomic_torch_save(torch,{**checkpoint,'optimizer':optimizer.state_dict(),'scaler':scaler.state_dict(),
            'batch_rng':rng.bit_generator.state,'torch_rng':torch.get_rng_state(),'cuda_rng':torch.cuda.get_rng_state_all(),
            'history':history,'best':best,'best_epoch':best_epoch,'step':step},out/'resume.pt')
        atomic_json(out/'history.json',history)
        atomic_json(out/'progress.json',{'state':'EPOCH_COMPLETE','epoch':epoch,'epochs':args.epochs,
                                       'best_epoch':best_epoch,**metrics})
        print(json.dumps({'event':'EPOCH_COMPLETE','best_epoch':best_epoch,**row}),flush=True)
    chosen=torch.load(out/'best.pt',map_location='cpu',weights_only=False)
    exported=load_checkpoint_model(chosen,'cpu').eval()
    export_policy_onnx(exported,out/'candidate.tmp.onnx',torch.device('cpu'))
    (out/'candidate.tmp.onnx').replace(out/'candidate.onnx')
    parity=export_parity(exported,out/'candidate.onnx',record,val_ids)
    atomic_json(out/'export_parity.json',parity)
    atomic_json(out/'summary.json',dict(state='COMPLETE',epochs=args.epochs,best_epoch=best_epoch,
        architecture=ARCHITECTURE,history=history,parent_metrics=baseline,
        best_metrics=chosen['metrics'],validation_improved=best<baseline['objective'],
        value_regression=chosen['metrics']['selfplay']['value_brier_result']-baseline['selfplay']['value_brier_result'],
        best_pt_sha256=digest(out/'best.pt'),onnx_sha256=digest(out/'candidate.onnx'),
        champion_modified=False,tensorrt_posttraining_validation='REQUIRED'))
    atomic_json(out/'progress.json',{'state':'COMPLETE','epochs':args.epochs,'best_epoch':best_epoch})


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data',type=Path,required=True)
    parser.add_argument('--initialized',type=Path,required=True)
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--epochs',type=int,default=5)
    parser.add_argument('--batch-size',type=int,default=1024)
    parser.add_argument('--microbatch',type=int,default=128)
    parser.add_argument('--seed',type=int,default=2026112119)
    a=parser.parse_args()
    if min(a.epochs,a.batch_size,a.microbatch)<1 or a.microbatch>a.batch_size:parser.error('invalid epochs/batches')
    try:train(a)
    except BaseException as exc:
        atomic_json(a.out/'failure.json',{'error':repr(exc),'time':time.time()})
        raise
