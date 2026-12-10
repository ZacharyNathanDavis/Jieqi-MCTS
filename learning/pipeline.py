"""One explicit, resumable self-play/train/export/evaluate cycle."""
import argparse,subprocess,sys
from pathlib import Path
from learning.common import ROOT,read,save,object_sha,output_path,lock,now

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',type=Path,required=True);p.add_argument('--bundle',type=Path)
    p.add_argument('--device',choices=['cpu','cuda','tensorrt'],default='cpu');p.add_argument('--train-device',choices=['cpu','cuda'],default='cpu')
    p.add_argument('--games',type=int,default=100);p.add_argument('--epochs',type=int,default=5);p.add_argument('--workers',type=int,default=4)
    p.add_argument('--pairs',type=int,default=50);p.add_argument('--simulations',type=int,default=10000000)
    p.add_argument('--seed',type=int,default=20261210);p.add_argument('--batch-size',type=int,default=128);p.add_argument('--microbatch',type=int,default=32)
    p.add_argument('--resume',action='store_true');args=p.parse_args();out=output_path(args.out)
    plan={k:v for k,v in vars(args).items() if k not in ['out','resume']};plan['bundle']=str(args.bundle.resolve()) if args.bundle else None
    plan['schema']='jieqi_public_learning_cycle_v1';plan['automatic_promotion']=False
    with lock(out):
        if (out/'cycle.json').exists():
            if not args.resume or read(out/'cycle.json')!=plan:raise ValueError('Resume requires unchanged cycle configuration')
        elif args.resume:raise ValueError('Cycle configuration missing')
        else:save(out/'cycle.json',plan)
        stages=[
            ('selfplay','selfplay.py',['--out',str(out/'data'),'--device',args.device,'--games',str(args.games),'--workers',str(args.workers),'--simulations',str(args.simulations),'--seed',str(args.seed)]),
            ('audit','audit_dataset.py',['--data',str(out/'data'),'--replay']),
            ('train','train.py',['--data',str(out/'data'),'--out',str(out/'train'),'--device',args.train_device,'--epochs',str(args.epochs),'--batch-size',str(args.batch_size),'--microbatch',str(args.microbatch),'--seed',str(args.seed)]),
            ('export','export_model.py',['--checkpoint',str(out/'train/best.pt'),'--data',str(out/'data'),'--out',str(out/'candidate')]),
            ('evaluate','evaluate.py',['--candidate',str(out/'candidate/bundle.json'),'--out',str(out/'evaluation'),'--device',args.device,'--pairs',str(args.pairs),'--simulations',str(args.simulations),'--seed',str(args.seed^0x4152454E41)])]
        if args.bundle:
            stages[0][2].extend(['--bundle',str(args.bundle)]);stages[2][2].extend(['--bundle',str(args.bundle)]);stages[4][2].extend(['--baseline',str(args.bundle)])
        for name,script,command in stages:
            if (out/'STOP').exists():save(out/'status.json',dict(state='STOPPED_RESUMABLE',stage=name));return
            if name=='export' and (out/'candidate/bundle.json').exists():
                from learning.common import selected_model
                selected_model(out/'candidate/bundle.json');continue
            resume_folder={'selfplay':'data','train':'train','evaluate':'evaluation'}.get(name)
            if resume_folder and (out/resume_folder/'plan.json').exists():command.append('--resume')
            save(out/'status.json',dict(state='RUNNING',stage=name,updated=now()))
            with (out/(name+'.log')).open('a',encoding='utf-8') as log:
                process=subprocess.Popen([sys.executable,str(ROOT/'tools'/script),*command],cwd=ROOT,stdout=log,stderr=subprocess.STDOUT)
                try:code=process.wait()
                except KeyboardInterrupt:
                    if resume_folder:(out/resume_folder/'STOP').write_text('stop\n',encoding='ascii')
                    process.wait();save(out/'status.json',dict(state='STOPPED_RESUMABLE',stage=name));return
            if code:
                save(out/'status.json',dict(state='FAILED_RESUMABLE',stage=name,exit_code=code));raise RuntimeError(f'{name} failed; see {out/(name+".log")}')
            if name=='train' and read(out/'train/status.json')['state']!='COMPLETE':
                save(out/'status.json',dict(state='STOPPED_RESUMABLE',stage=name));return
        summary=dict(state='COMPLETE',dataset=read(out/'data/dataset.json'),training=read(out/'train/status.json'),
            candidate=read(out/'candidate/bundle.json'),evaluation=read(out/'evaluation/summary.json'),automatic_promotion=False)
        save(out/'summary.json',summary);save(out/'status.json',dict(state='COMPLETE',candidate=str(out/'candidate/bundle.json'),automatic_promotion=False))
        print('COMPLETE: '+str(out/'summary.json'))
