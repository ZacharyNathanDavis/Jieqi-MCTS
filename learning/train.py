"""Train the published NBT3 on real root visits and terminal outcomes."""
import argparse,contextlib,math,os,random,signal,time
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from learning.common import ROOT,read,save,sha,object_sha,output_path,lock,selected_model,load_model,load_checkpoint,device_name,now
from learning.records import catalog,load_game,decode_features

def batches(folder,entries,batch_size,seed,shuffle):
    """Shuffle whole games and rows deterministically, retaining one game in RAM."""
    rng=np.random.default_rng(seed);order=rng.permutation(len(entries)) if shuffle else range(len(entries));rows=[]
    for index in order:
        positions=load_game(folder/entries[index]['path'])['positions']
        indices=rng.permutation(len(positions)) if shuffle else range(len(positions))
        for i in indices:
            rows.append(positions[i])
            if len(rows)==batch_size:yield tensor_batch(rows);rows=[]
    if rows:yield tensor_batch(rows)

def tensor_batch(rows):
    from jieqi_nbt3_network import action_map
    inverse={a:i for i,a in enumerate(action_map())};boards=[];globals_=[];policies=[];legal_masks=[]
    for row in rows:
        b,g=decode_features(row['features_hex']);boards.append(b);globals_.append(g)
        ids=[inverse[a] for a in row['legal_actions']];mask=np.zeros(2550,bool);mask[ids]=True
        target=np.zeros(2550,np.float32);target[ids]=np.asarray(row['visit_counts'],np.float32)/row['simulations']
        policies.append(target);legal_masks.append(mask)
    return tuple(torch.from_numpy(np.asarray(x)) for x in [boards,globals_,policies,legal_masks,
        np.asarray([r['outcome'] for r in rows],np.float32),np.asarray([(r['root_value']+1)/2 for r in rows],np.float32)])

def losses(model,batch,device,blend,precision):
    b,g,target,mask,outcome,root=[x.to(device) for x in batch]
    dtype=torch.bfloat16 if precision=='bf16' else torch.float32
    with torch.autocast(device_type=device.type,dtype=dtype,enabled=precision=='bf16'):
        probability,logits=model(b,g)
    probability=probability.float().reshape(-1);logits=logits.float().masked_fill(~mask,-1e9)
    value=F.mse_loss(probability,(1-blend)*outcome+blend*root)
    policy=-(target*F.log_softmax(logits,-1)).sum(-1).mean()
    return value,policy,((probability-outcome)**2).sum(),(logits.argmax(-1)==target.argmax(-1)).sum()

def save_torch(path,value):
    path=Path(path);temp=path.with_name(path.name+f'.{os.getpid()}.tmp')
    with temp.open('wb') as f:torch.save(value,f);f.flush();os.fsync(f.fileno())
    os.replace(temp,path)

def run(args):
    if min(args.epochs,args.batch_size,args.microbatch,args.save_every,args.cpu_threads)<1 or args.microbatch>args.batch_size or args.max_steps<0:raise ValueError('Invalid epoch/batch/thread settings')
    if args.lr<=0 or args.weight_decay<0 or args.policy_weight<0 or not 0<=args.search_value_weight<=1:raise ValueError('Invalid optimizer/loss settings')
    folder=args.data.resolve();out=output_path(args.out);manifest=catalog(folder)
    train=[r for r in manifest['games'] if r['split']=='train'];validation=[r for r in manifest['games'] if r['split']=='validation']
    if not train or not validation:raise ValueError('Need both train and whole-game validation deals. Collect more games; do not split one game across both sets.')
    torch.set_num_threads(args.cpu_threads);device=torch.device(device_name(args.device))
    precision=('bf16' if device.type=='cuda' and torch.cuda.is_bf16_supported() else 'fp32') if args.precision=='auto' else args.precision
    if precision=='bf16' and (device.type!='cuda' or not torch.cuda.is_bf16_supported()):raise ValueError('BF16 requires a supported CUDA device')
    meta=selected_model(args.bundle);initial=ROOT/meta['checkpoint'];rows=sum(r['rows'] for r in train)
    per_epoch=math.ceil(rows/args.batch_size);total_steps=per_epoch*args.epochs
    plan=dict(schema='jieqi_public_training_plan_v1',dataset_sha256=sha(folder/'dataset.json'),initial_checkpoint_sha256=sha(initial),
        epochs=args.epochs,batch_size=args.batch_size,microbatch=args.microbatch,seed=args.seed,lr=args.lr,weight_decay=args.weight_decay,
        policy_weight=args.policy_weight,search_value_weight=args.search_value_weight,train_games=len(train),validation_games=len(validation),
        train_rows=rows,validation_rows=sum(r['rows'] for r in validation),total_steps=total_steps,precision=precision,
        model_architecture=meta['architecture'],validation='SHA256 deal split; all validation rows; no mirror/shuffle',automatic_promotion=False)
    with lock(out):
        if (out/'plan.json').exists():
            if not args.resume or read(out/'plan.json')!=plan:raise ValueError('Resume requires unchanged data, model and training plan')
        elif args.resume:raise ValueError('Resume checkpoint/plan missing')
        else:save(out/'plan.json',plan)
        torch.manual_seed(args.seed);np.random.seed(args.seed);random.seed(args.seed)
        model,_=load_model(initial,device);optimizer=torch.optim.AdamW(model.parameters(),lr=args.lr,weight_decay=args.weight_decay)
        epoch=0;cursor=0;step=0;best=float('inf');history=[]
        if args.resume:
            state=load_checkpoint(out/'latest.pt')
            if state['plan_sha256']!=object_sha(plan):raise ValueError('Checkpoint plan changed')
            model.load_state_dict(state['state_dict'],strict=True);optimizer.load_state_dict(state['optimizer'])
            epoch,cursor,step,best=state['epoch'],state['batch_cursor'],state['step'],state['best_validation']
            torch.set_rng_state(state['torch_rng']);history=state['history']
            if device.type=='cuda' and state.get('cuda_rng'):torch.cuda.set_rng_state_all(state['cuda_rng'])
        if cursor<0 or cursor>per_epoch or step<0 or step>total_steps or epoch<0 or epoch>args.epochs:raise ValueError('Checkpoint cursor outside the training plan')
        stop=False
        def request_stop(*_):
            nonlocal stop
            stop=True
        previous=signal.signal(signal.SIGINT,request_stop)
        from jieqi_nbt3_network import checkpoint
        def snapshot():
            save_torch(out/'latest.pt',checkpoint(model,optimizer=optimizer.state_dict(),epoch=epoch,batch_cursor=cursor,
                step=step,best_validation=best,history=history,plan_sha256=object_sha(plan),trained=True,
                torch_rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state_all() if device.type=='cuda' else [],
                training_provenance=dict(schema=plan['schema'],dataset_sha256=plan['dataset_sha256'],initial_checkpoint_sha256=plan['initial_checkpoint_sha256'])))
        def status(state,**extra):save(out/'status.json',dict(state=state,epoch=epoch,epochs=args.epochs,step=step,total_steps=total_steps,batch_cursor=cursor,updated=now(),device=str(device),precision=precision,**extra))
        try:
            if not args.resume:snapshot()
            if args.max_steps and step>=args.max_steps:
                status('STOPPED_RESUMABLE',reason='max_steps');return
            while epoch<args.epochs:
                model.train()
                for batch_index,batch in enumerate(batches(folder,train,args.batch_size,args.seed+epoch,True)):
                    if batch_index<cursor:continue
                    if stop or (out/'STOP').exists():snapshot();status('STOPPED_RESUMABLE');return
                    # The cursor advances only after a complete optimizer step.
                    factor=.1+.9*.5*(1+math.cos(math.pi*min(step,total_steps)/max(1,total_steps)))
                    for group in optimizer.param_groups:group['lr']=args.lr*factor
                    optimizer.zero_grad(set_to_none=True);n=len(batch[0]);values=np.zeros(2)
                    for start in range(0,n,args.microbatch):
                        small=tuple(x[start:start+args.microbatch] for x in batch)
                        v,p,_,_=losses(model,small,device,args.search_value_weight,precision)
                        loss=v+args.policy_weight*p
                        if not torch.isfinite(loss):raise ValueError('Nonfinite training loss')
                        (loss*len(small[0])/n).backward();values+=np.asarray([v.item(),p.item()])*len(small[0])/n
                    grad=float(torch.nn.utils.clip_grad_norm_(model.parameters(),5.))
                    if not math.isfinite(grad):raise ValueError('Nonfinite gradient')
                    optimizer.step();step+=1;cursor=batch_index+1
                    status('TRAINING',value_loss=float(values[0]),policy_loss=float(values[1]),grad_norm=grad,lr=optimizer.param_groups[0]['lr'])
                    if step%args.save_every==0:snapshot()
                    if args.max_steps and step>=args.max_steps:snapshot();status('STOPPED_RESUMABLE',reason='max_steps');return
                model.eval();totals=np.zeros(5);status('VALIDATING')
                with torch.inference_mode():
                    for batch in batches(folder,validation,args.microbatch,args.seed,False):
                        v,p,error,correct=losses(model,batch,device,args.search_value_weight,precision);n=len(batch[0])
                        totals+=np.asarray([v.item()*n,p.item()*n,error.item(),correct.item(),n])
                metrics=dict(epoch=epoch+1,step=step,rows=int(totals[4]),value_mse=float(totals[0]/totals[4]),policy_cross_entropy=float(totals[1]/totals[4]),
                    outcome_brier=float(totals[2]/totals[4]),visit_top1=float(totals[3]/totals[4]))
                metrics['objective']=metrics['value_mse']+args.policy_weight*metrics['policy_cross_entropy'];history.append(metrics)
                if metrics['objective']<best:
                    best=metrics['objective'];save_torch(out/'best.pt',checkpoint(model,trained=True,step=step,epoch=epoch+1,validation=metrics,plan_sha256=object_sha(plan)))
                save(out/'history.json',history);epoch+=1;cursor=0;snapshot()
                print(__import__('json').dumps(metrics),flush=True)
            status('COMPLETE',best_validation=best)
        except BaseException as exc:
            status('FAILED_RESUMABLE',error=type(exc).__name__+': '+str(exc));raise
        finally:signal.signal(signal.SIGINT,previous)

def parser():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--data',type=Path,required=True);p.add_argument('--out',type=Path,required=True)
    p.add_argument('--bundle',type=Path);p.add_argument('--device',choices=['auto','cpu','cuda'],default='auto');p.add_argument('--precision',choices=['auto','fp32','bf16'],default='auto')
    p.add_argument('--epochs',type=int,default=5);p.add_argument('--batch-size',type=int,default=128);p.add_argument('--microbatch',type=int,default=32)
    p.add_argument('--lr',type=float,default=1e-5);p.add_argument('--weight-decay',type=float,default=1e-4);p.add_argument('--policy-weight',type=float,default=.1)
    p.add_argument('--search-value-weight',type=float,default=0);p.add_argument('--cpu-threads',type=int,default=4)
    p.add_argument('--seed',type=int,default=20261210);p.add_argument('--save-every',type=int,default=100);p.add_argument('--resume',action='store_true');p.add_argument('--max-steps',type=int,default=0)
    return p
def main():run(parser().parse_args())
