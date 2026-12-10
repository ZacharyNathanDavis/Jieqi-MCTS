"""Paired same-deal/color-swapped candidate matches; no automatic promotion."""
import argparse,os,signal,time
from pathlib import Path
import numpy as np
from learning.common import ROOT,read,save,sha,object_sha,output_path,lock,selected_model,fields,now
from learning.selfplay import decision,game_seed
from runtime.engine import EngineProcess

def run(args):
    if args.pairs<1 or not 1<=args.simulations<=10000000 or args.max_plies<1:raise ValueError('Invalid match budget')
    if args.movetime_ms!=1000:raise ValueError('Paired matches use 1000ms per move')
    candidate=selected_model(args.candidate);baseline=selected_model(args.baseline)
    out=output_path(args.out)
    plan=dict(schema='jieqi_public_arena_plan_v1',pairs=args.pairs,seed=args.seed,simulations=args.simulations,movetime_ms=args.movetime_ms,
        max_plies=args.max_plies,candidate_sha256=candidate['network_sha256'],baseline_sha256=baseline['network_sha256'],
        seed_contract='same deal twice, candidate red then black',automatic_promotion=False)
    with lock(out):
        if (out/'plan.json').exists():
            if not args.resume or read(out/'plan.json')!=plan:raise ValueError('Resume requires unchanged arena plan')
        elif args.resume:raise ValueError('Arena plan missing')
        else:save(out/'plan.json',plan)
        if (out/'STOP').exists():raise ValueError('Remove STOP before resuming evaluation')
        a=EngineProcess(args.device,args.candidate);b=EngineProcess(args.device,args.baseline);ref=EngineProcess('cpu',referee=True)
        stopped=False
        def stop(*_):
            nonlocal stopped
            stopped=True
        old=signal.signal(signal.SIGINT,stop);results=[]
        try:
            for engine in [a,b,ref]:engine.start()
            for engine in [a,b]:engine.command(f'jqbudget {args.simulations} {args.movetime_ms}','budget ok')
            for index in range(args.pairs*2):
                path=out/f'game_{index:06d}.json';seed=game_seed(args.seed,index//2);candidate_side=index%2
                if path.exists():
                    result=read(path)
                    if result.get('plan_sha256')!=object_sha(plan) or result.get('result') not in (1,2,3) or result.get('seed')!=seed or result.get('candidate_side')!=candidate_side:raise ValueError('Foreign/incomplete arena result')
                    results.append(result);continue
                for engine in [a,b,ref]:engine.command('jqsetup off','setup ');engine.command(f'jqseed {seed}','ok seed ')
                for engine in [a,b]:engine.command(f'jqsearchseed {seed^0xA8E4}','ok searchseed ')
                moves=[];verdict=0;begin=time.monotonic()
                for ply in range(args.max_plies):
                    if stopped or (out/'STOP').exists():raise InterruptedError('Arena stopped; complete games retained')
                    active=a if ply%2==candidate_side else b
                    row,legal,best=decision(active,args.simulations,args.movetime_ms)
                    answers=[engine.command('jqapply '+best,'apply ')[-1] for engine in [a,b,ref]]
                    if any(not answer.startswith('apply ok ') for answer in answers):raise ValueError('Arena desynchronized')
                    verdicts={int(fields(answer)['res']) for answer in answers}
                    if len(verdicts)!=1:raise ValueError('Independent referee verdict differs')
                    moves.append(best);verdict=verdicts.pop()
                    if verdict:break
                if verdict not in (1,2,3):
                    save(out/'incomplete'/path.name,dict(seed=seed,moves=moves,training_eligible=False,reason='max_plies'))
                    raise ValueError('Arena guard hit without terminal verdict; no draw fabricated')
                score=.5 if verdict==3 else float((verdict==1)==(candidate_side==0))
                result=dict(index=index,pair=index//2,seed=seed,candidate_side=candidate_side,result=verdict,score=score,
                    moves=moves,plies=len(moves),seconds=time.monotonic()-begin,plan_sha256=object_sha(plan))
                save(path,result);results.append(result)
                save(out/'status.json',dict(state='RUNNING',games_done=len(results),games_total=args.pairs*2,updated=now()))
                print(__import__('json').dumps(dict(event='ARENA_GAME',index=index,score=score,plies=len(moves))),flush=True)
            pairs=np.asarray([(results[2*i]['score']+results[2*i+1]['score'])/2 for i in range(args.pairs)])
            interval=None
            if len(pairs)>=10:
                rng=np.random.default_rng(args.seed);boot=np.mean(rng.choice(pairs,(10000,len(pairs))),axis=1);interval=np.quantile(boot,[.025,.975]).tolist()
            summary=dict(state='COMPLETE',games=len(results),pairs=args.pairs,wins=sum(r['score']==1 for r in results),
                losses=sum(r['score']==0 for r in results),draws=sum(r['score']==.5 for r in results),score_rate=float(pairs.mean()),
                paired_bootstrap_95=interval,interval_note='Fewer than 10 independent deal pairs: descriptive only' if interval is None else 'Resampled whole deal/color pairs',
                candidate_sha256=candidate['network_sha256'],baseline_sha256=baseline['network_sha256'],production_promoted=False)
            save(out/'summary.json',summary);save(out/'status.json',summary);return summary
        except BaseException as exc:save(out/'status.json',dict(state='STOPPED_RESUMABLE' if isinstance(exc,InterruptedError) else 'FAILED_RESUMABLE',error=str(exc),games_done=len(results)));raise
        finally:
            for engine in [a,b,ref]:engine.close()
            signal.signal(signal.SIGINT,old)

def parser():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--candidate',type=Path,required=True);p.add_argument('--baseline',type=Path)
    p.add_argument('--out',type=Path,required=True);p.add_argument('--pairs',type=int,default=50);p.add_argument('--device',choices=['auto','cpu','cuda','tensorrt'],default='auto')
    p.add_argument('--simulations',type=int,default=10000000);p.add_argument('--movetime-ms',type=int,default=1000);p.add_argument('--max-plies',type=int,default=2000);p.add_argument('--seed',type=int,default=20261210);p.add_argument('--resume',action='store_true')
    return p
def main():print(__import__('json').dumps(run(parser().parse_args()),indent=2))
