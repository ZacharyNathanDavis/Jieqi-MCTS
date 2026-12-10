"""Resumable terminal self-play, real visit labels and separate referee replay."""
import argparse,gzip,json,math,os,secrets,signal,threading,time
from concurrent.futures import ThreadPoolExecutor,as_completed
from pathlib import Path
import numpy as np
from learning.common import ROOT,read,save,sha,object_sha,output_path,lock,selected_model,fields,first,now
from learning.records import action_id,split,validate_game,load_game,replay,catalog
from runtime.engine import EngineProcess,launch_config

def decision(engine,simulations,movetime):
    feature=fields(engine.command('jqfeaturesv2','featuresv2 ')[-1])
    legal=fields(engine.command('jqlegal','legal ')[-1]);side=int(feature['side'])
    moves=legal.get('moves','').split(',');actions=[action_id(m,side) for m in moves if m]
    if int(legal['side'])!=side or int(legal['ply'])!=int(feature['ply']) or int(legal['count'])!=len(actions):raise ValueError('Engine observation/legality mismatch')
    before=time.monotonic();lines=engine.command('jqdecide','bestmove ',max(60,movetime/1000+30))
    best=first(lines,'bestmove ').split()[1];n=int(fields(first(lines,'graphtiming ') or '')['simulations'])
    root=float(first(lines,'rootvalue ').split()[1]);visits={}
    for line in lines:
        if line.startswith('rootstat '):
            stat=fields(line);action=action_id(stat['move'],side)
            if action not in actions or action in visits:raise ValueError('Invalid duplicate root action')
            visits[action]=int(stat['visits'])
    if n<1 or n>simulations or sum(visits.values())!=n or best not in moves:raise ValueError('Search visits, recommendation or budget invalid')
    if not math.isfinite(root) or not -1<=root<=1:raise ValueError('Nonfinite root value')
    return dict(ply=int(feature['ply']),side=side,features_hex=feature['hex'],legal_actions=actions,
        visit_counts=[visits.get(a,0) for a in actions],search_best_action=action_id(best,side),
        root_value=root,simulations=n,movetime_ms=movetime,decision_seconds=time.monotonic()-before),moves,best

def game_seed(base,index):return (base+7919*index)%(2**63)

def play(engine,referee,index,plan,stop,out):
    seed=game_seed(plan['seed_base'],index);rng=np.random.default_rng(seed^0xD1B54A32D192ED03)
    engine.command('jqsetup off','setup ');engine.command(f'jqseed {seed}','ok seed ')
    engine.command(f'jqsearchseed {seed^0x4A514549}','ok searchseed ')
    positions=[];moves=[];result=0;begin=time.monotonic()
    for ply in range(plan['max_plies']):
        if stop.is_set() or (out/'STOP').exists():return None
        row,legal,best=decision(engine,plan['simulations'],plan['movetime_ms'])
        if row['ply']!=ply:raise ValueError('Game cursor mismatch')
        temperature=plan['temperature'] if ply<plan['temperature_plies'] else 0
        if temperature:
            visits=np.asarray(row['visit_counts'],np.float64);positive=visits>0
            logits=np.full(len(visits),-np.inf);logits[positive]=np.log(visits[positive])/temperature
            probabilities=np.exp(logits-np.max(logits));probabilities/=probabilities.sum()
            selected=int(rng.choice(len(legal),p=probabilities));move=legal[selected]
            row['sampling_probability']=float(probabilities[selected])
        else:move=best;row['sampling_probability']=None
        row.update(chosen_action=action_id(move,row['side']),temperature=temperature)
        answer=engine.command('jqapply '+move,'apply ')[-1]
        if not answer.startswith('apply ok '):raise ValueError('Referee rejected search move')
        result=int(fields(answer)['res']);moves.append(move);positions.append(row)
        if result:break
    if result not in (1,2,3):
        save(out/'incomplete'/f'game_{index:06d}.json',dict(index=index,seed=seed,moves=moves,reason='max_plies',training_eligible=False))
        raise RuntimeError('Game reached max-plies without terminal verdict; preserved under incomplete/, not labelled as a draw. Start a new run with a higher max-plies guard.')
    for row in positions:row['outcome']=.5 if result==3 else float((result==1)==(row['side']==0))
    game=dict(schema='jieqi_public_selfplay_game_v1',index=index,seed=seed,result=result,plies=len(moves),
        positions=positions,moves=moves,plan_sha256=object_sha(plan),network_sha256=plan['network_sha256'],
        engine_sha256=plan['engine_sha256'],rulespec_sha256=plan['rulespec_sha256'],seconds=time.monotonic()-begin)
    validate_game(game);game['replay']=replay(game,referee)
    path=out/'games'/f'game_{index:06d}.json.gz';path.parent.mkdir(exist_ok=True);temporary=path.with_suffix('.tmp')
    with temporary.open('wb') as raw:
        with gzip.GzipFile(filename='',fileobj=raw,mode='wb',mtime=0) as stream:
            stream.write(json.dumps(game,separators=(',',':'),allow_nan=False).encode())
        raw.flush();os.fsync(raw.fileno())
    os.replace(temporary,path)
    return dict(index=index,seed=seed,path=path.relative_to(out).as_posix(),sha256=sha(path),rows=game['plies'],split=split(seed),result=result)

def collect(args):
    out=output_path(args.out)
    if not 1<=args.workers<=4 or args.games<1 or args.max_plies<1 or not 1<=args.simulations<=10000000 or (args.seed is not None and not 0<=args.seed<2**63):raise ValueError('Use positive game budgets, nonnegative 63-bit seeds and 1..4 workers')
    if args.movetime_ms!=1000:raise ValueError('Public self-play uses the workstation contract: 1000ms per move')
    if not math.isfinite(args.temperature) or args.temperature<0 or args.temperature_plies<0:raise ValueError('Invalid temperature')
    meta=selected_model(args.bundle);_,_,actual=launch_config(args.device,bundle=args.bundle)
    build=read(ROOT/'bin'/('windows-x64' if os.name=='nt' else 'linux-x64')/'build.json')
    with lock(out):
        previous=read(out/'plan.json') if (out/'plan.json').exists() else None
        seed_base=args.seed if args.seed is not None else previous['seed_base'] if previous else secrets.randbits(61)
        plan=dict(schema='jieqi_public_selfplay_plan_v1',games=args.games,workers=args.workers,device=actual,
            simulations=args.simulations,movetime_ms=args.movetime_ms,temperature=args.temperature,temperature_plies=args.temperature_plies,
            max_plies=args.max_plies,seed_base=seed_base,network_sha256=meta['network_sha256'],rulespec_sha256=meta['rulespec_sha256'],
            engine_sha256=build['sha256'],value_target='terminal result in side-to-move perspective; optional search blend at training',
            policy_target='unaltered true root visit counts over complete legal support')
        if previous:
            if not args.resume or previous!=plan:raise ValueError('Existing output: use --resume with unchanged dataset/model/budget settings')
        elif args.resume:raise ValueError('Resume requires plan.json')
        else:save(out/'plan.json',plan)
        if (out/'STOP').exists():raise ValueError('Remove the STOP file before resuming')
        if (out/'dataset.json').exists():catalog(out)
        existing=[]
        for path in sorted((out/'games').glob('game_*.json.gz')) if (out/'games').exists() else []:
            g=validate_game(load_game(path));index=g['index']
            if g['plan_sha256']!=object_sha(plan) or g['seed']!=game_seed(seed_base,index) or not 0<=index<args.games:raise ValueError('Foreign dataset game')
            existing.append(dict(index=index,seed=g['seed'],path=path.relative_to(out).as_posix(),sha256=sha(path),rows=g['plies'],split=split(g['seed']),result=g['result']))
        completed={r['index'] for r in existing}
        if len(completed)!=len(existing):raise ValueError('Duplicate game index')
        if existing:
            referee=EngineProcess('cpu',referee=True)
            try:
                referee.start()
                for entry in existing:replay(load_game(out/entry['path']),referee)
            finally:referee.close()
        stop=threading.Event();old_handler=signal.getsignal(signal.SIGINT)
        signal.signal(signal.SIGINT,lambda *_:stop.set())
        results=existing;mutex=threading.Lock()
        def report(state):save(out/'status.json',dict(state=state,games_done=len(results),games_total=args.games,rows=sum(r['rows'] for r in results),updated=now()))
        def worker(index,indices):
            if not indices:return
            engine=EngineProcess(actual,args.bundle);ref=EngineProcess('cpu',referee=True)
            try:
                # Initialization is serial to avoid peak cold-build memory.
                with mutex:engine.start();ref.start()
                engine.command(f'jqbudget {args.simulations} {args.movetime_ms}','budget ok')
                for game_index in indices:
                    result=play(engine,ref,game_index,plan,stop,out)
                    if result is None:return
                    with mutex:
                        results.append(result);report('COLLECTING')
                        print(json.dumps(dict(event='GAME_COMMITTED',index=game_index,rows=result['rows'],completed=len(results))),flush=True)
            finally:engine.close();ref.close()
        try:
            report('COLLECTING')
            indices=[i for i in range(args.games) if i not in completed]
            with ThreadPoolExecutor(max_workers=args.workers) as pool:
                futures=[pool.submit(worker,w,indices[w::args.workers]) for w in range(args.workers)]
                try:
                    for f in as_completed(futures):f.result()
                except BaseException:stop.set();raise
            done=len(results)==args.games
            save(out/'dataset.json',dict(schema='jieqi_public_selfplay_dataset_v1',complete=done,plan_sha256=object_sha(plan),
                games=sorted(results,key=lambda r:r['index']),rows=sum(r['rows'] for r in results),
                network_sha256=meta['network_sha256'],rulespec_sha256=meta['rulespec_sha256'],all_committed_games_replayed=True))
            report('COMPLETE' if done else 'STOPPED_RESUMABLE')
            if not done:raise RuntimeError('Stopped safely; committed complete games preserved, resume after removing STOP')
        except BaseException as exc:
            state='STOPPED_RESUMABLE' if (out/'STOP').exists() or 'Stopped safely' in str(exc) or isinstance(exc,KeyboardInterrupt) else 'FAILED_RESUMABLE'
            save(out/'status.json',dict(state=state,error=str(exc),games_done=len(results),games_total=args.games,updated=now()))
            raise
        finally:signal.signal(signal.SIGINT,old_handler)
    return catalog(out)

def parser():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--out',type=Path,required=True)
    p.add_argument('--bundle',type=Path);p.add_argument('--device',choices=['auto','cpu','cuda','tensorrt'],default='auto')
    p.add_argument('--games',type=int,default=100);p.add_argument('--workers',type=int,default=4)
    p.add_argument('--movetime-ms',type=int,default=1000);p.add_argument('--simulations',type=int,default=10000000)
    p.add_argument('--temperature',type=float,default=1);p.add_argument('--temperature-plies',type=int,default=8)
    p.add_argument('--max-plies',type=int,default=2000);p.add_argument('--seed',type=int);p.add_argument('--resume',action='store_true')
    return p

def main():collect(parser().parse_args())
