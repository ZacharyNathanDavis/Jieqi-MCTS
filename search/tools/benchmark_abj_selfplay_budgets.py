"""Local ABJ production cost and matched observer-history label stability."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from collections import Counter
from dataclasses import asdict
import hashlib
import json
import math
from pathlib import Path
import random
import re
import shutil
import statistics
import subprocess
import sys
import threading
import time
import zlib

from graph_runtime import UciProcess
from convert_abj_records_to_network_v2 import ABJ_RECORD, game_groups, validate_game
from produce_abj_policy_until import verify_policy
from analyze_abj_root_candidates import parse_search, fen_signature

ROOT=Path(__file__).resolve().parents[2]
BUDGETS=[10000,25000,50000,100000,200000,400000,800000]

def digest(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def save(path,value):
    temporary=path.with_suffix(path.suffix+'.tmp')
    temporary.write_text(json.dumps(value,indent=2,ensure_ascii=False),encoding='utf-8')
    temporary.replace(path)

def char(code):
    c='.KRNBACPX'[code&15]
    return c.lower() if code>>4 else c

def move(code):
    a,b=code&127,(code>>7)&127
    return f'{chr(97+a%9)}{a//9}{chr(97+b%9)}{b//9}'

def fen(record):
    ranks=[]
    for rank in range(9,-1,-1):
        text='';empty=0
        for code in record.board[rank*9:rank*9+9]:
            if not code:empty+=1
            else:
                if empty:text+=str(empty);empty=0
                text+=char(code)
        if empty:text+=str(empty)
        ranks.append(text)
    pool=''
    for side in range(2):
        for slot in (0,3,4,5,1,2):
            count=record.urn[side*6+slot]
            if count:pool+=char((slot+2)|(side<<4))+str(count)
    return '/'.join(ranks)+f' {"b" if record.stm else "w"} {pool or "-"} {record.no_capture} {record.ply//2+1}'

def observer_histories(game):
    """Recover public reveals and only the capturer's private identity suffix.

    Captured identity is inferred from that same observer's next inventory,
    subtracting the intervening opponent public reveal. It is never supplied
    to the noncapturing observer. Every selected final FEN is engine-checked.
    """
    tokens=[[],[]]
    histories=[]
    for i in range(len(game)-2):
        record=game[i]
        histories.append('position startpos'+(' moves '+' '.join(tokens[record.stm]) if tokens[record.stm] else ''))
        a,b=record.move&127,(record.move>>7)&127
        suffix=''
        if record.board[a]&15==8:suffix=char(game[i+1].board[b])
        cap=''
        if record.board[b]&15==8:
            victim=1-record.stm
            delta=[record.urn[victim*6+j]-game[i+2].urn[victim*6+j] for j in range(6)]
            nxt=game[i+1]
            na,nb=nxt.move&127,(nxt.move>>7)&127
            if nxt.board[na]&15==8:
                reveal_type=game[i+2].board[nb]&15
                delta[reveal_type-2]-=1
            assert sum(delta)==1 and sorted(delta)==[0,0,0,0,0,1],(i,delta)
            cap=char((delta.index(1)+2)|(victim<<4))
        for observer in range(2):
            tokens[observer].append(move(record.move)+suffix+(cap if observer==record.stm else ''))
    return histories

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--workers',type=int,default=4)
    parser.add_argument('--sweeps',type=int,default=3)
    parser.add_argument('--games-per-sweep',type=int,default=8)
    parser.add_argument('--reference-nodes',type=int,default=3200000)
    args=parser.parse_args()
    assert 1<=args.workers<=4
    out=args.out.resolve();out.mkdir(parents=True,exist_ok=False)
    from abj_teacher_runtime import teacher_paths, verify_active_teacher
    teacher=verify_active_teacher()
    engine,weights=teacher_paths(producer=True)
    shutil.copy2(engine,out/'abjchess.exe');shutil.copy2(weights,out/weights.name)
    engine=out/'abjchess.exe';weights=out/weights.name
    save(out/'plan.json',dict(budgets=BUDGETS,workers=args.workers,sweeps=args.sweeps,
        games_per_sweep=args.games_per_sweep,reference_nodes=args.reference_nodes,
        engine_sha256=digest(engine),weights_sha256=digest(weights),hash_mb=1,random_plies=0,
        policy_topk=1,maxply=400,seed_base=202611219100,production_unchanged=True,
        quality_protocol='Matched full observer history, fresh hash per search; deeper same-engine reference is not ground truth'))
    all_games={b:[] for b in BUDGETS};runs=[]
    started=time.monotonic()
    def progress(stage,**x):
        value=dict(stage=stage,elapsed=time.monotonic()-started,pid=__import__('os').getpid(),**x)
        save(out/'progress.json',value);print(json.dumps(value),flush=True)
    for sweep in range(args.sweeps):
        order=BUDGETS.copy();random.Random(1729+sweep).shuffle(order)
        for budget in order:
            stem=f'n{budget}_s{sweep}'
            progress('SELFPLAY',sweep=sweep,budget=budget,completed_runs=len(runs))
            cmd=f'selfplay games {args.games_per_sweep} nodes {budget} threads {args.workers} seed {202611219100+sweep*1000003} random 0 hash 1 maxply 400 policyout {stem}.policy.bin policytopk 1 evalfile {weights.name} out {stem}.records.bin'
            begin=time.monotonic()
            result=subprocess.run([str(engine)],input=cmd+'\nquit\n',cwd=out,text=True,
                stdout=subprocess.PIPE,stderr=subprocess.STDOUT,timeout=1200,
                creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
            elapsed=time.monotonic()-begin
            (out/(stem+'.log')).write_text(result.stdout,encoding='utf-8')
            assert result.returncode==0 and 'selfplay done' in result.stdout,result.stdout[-2000:]
            raw=out/(stem+'.records.bin');policy=out/(stem+'.policy.bin')
            count=raw.stat().st_size//ABJ_RECORD.size
            with raw.open('rb') as stream:games=list(game_groups(stream,count))
            assert len(games)==args.games_per_sweep
            winners=Counter();depths=[]
            for game in games:
                winner,_=validate_game(game);winners[str(winner)]+=1
                depths.extend(r.flags>>3 for r in game)
            verify_policy(raw,policy,count,1)
            all_games[budget].extend(games)
            row=dict(budget=budget,sweep=sweep,games=len(games),positions=count,seconds=elapsed,
                positions_per_second=count/elapsed,games_per_hour=len(games)*3600/elapsed,
                mean_depth=statistics.mean(depths),mean_plies=count/len(games),outcomes=dict(winners),
                raw_sha256=digest(raw),policy_sha256=digest(policy),command=cmd)
            runs.append(row);save(out/'selfplay_runs.json',runs)
            print(json.dumps(row),flush=True)
    progress('BUILDING_COMMON_CORPUS')
    corpus=[];seen=set()
    for budget in BUDGETS:
        games=sorted(all_games[budget],key=lambda g:hashlib.sha256(repr(g).encode()).hexdigest())
        selected=0
        for game in games:
            histories=observer_histories(game)
            for phase,index in [('opening',6),('middle',max(16,int(len(game)*.45))),('late',int(len(game)*.8))]:
                if index>=len(histories):continue
                rec=game[index];f=fen(rec)
                key=hashlib.sha256((histories[index]+f).encode()).hexdigest()
                if key in seen:continue
                seen.add(key)
                corpus.append(dict(id=len(corpus),source_budget=budget,phase=phase,fen=f,
                    history_command=histories[index],ply=rec.ply,dark=sum((p&15)==8 for p in rec.board)))
            selected+=1
            if selected==4:break
    save(out/'positions.json',corpus)
    local=threading.local();engines=[];guard=threading.Lock();results=[]
    def get_engine():
        if not hasattr(local,'uci'):
            uci=UciProcess(engine,cwd=out,name='abj-budget-probe')
            uci.command('uci','uciok')
            for name,value in [('Threads',1),('Hash',1),('EvalFile',str(weights)),('ChaseRule','skyrule')]:
                uci.send(f'setoption name {name} value {value}')
            ready=uci.command('isready','readyok')
            assert any('CRC-32 ok' in s for s in ready),ready
            with guard:engines.append(uci)
            local.uci=uci
        return local.uci
    def search(pos,budget,forced=None):
        uci=get_engine();uci.send('ucinewgame');uci.send(pos['history_command']);uci.send('d')
        display=uci.command('isready','readyok')
        assert not any('bad move' in s or 'bad fen' in s for s in display),display
        parsed=next(s[4:] for s in display if s.startswith('fen '))
        assert fen_signature(parsed)==fen_signature(pos['fen']) and parsed.split()[3:]==pos['fen'].split()[3:],(parsed,pos)
        start=time.monotonic()
        command=f'go nodes {budget}'+(f' searchmoves {forced}' if forced else '')
        lines=uci.command(command,'bestmove ',timeout=120)
        parsed=parse_search(lines)
        assert parsed['info'] is not None and parsed['bestmove']!='0000',lines
        if forced:assert parsed['bestmove']==forced
        return dict(**parsed,seconds=time.monotonic()-start,requested_nodes=budget)
    def compare(pos):
        rows={}
        order=BUDGETS.copy();random.Random(pos['id']+998).shuffle(order)
        for budget in order:rows[str(budget)]=search(pos,budget)
        reference=search(pos,args.reference_nodes)
        # Independently force distinct candidates at the same reference budget.
        # Include the reference move itself so comparable forced-search scores
        # do not mix unrestricted and restricted root search effects.
        forced={}
        for candidate in sorted({r['bestmove'] for r in rows.values()}|{reference['bestmove']}):
            forced[candidate]=search(pos,args.reference_nodes,candidate)
        value=dict(position=pos,searches=rows,reference=reference,forced=forced)
        save(out/f'quality_{pos["id"]:04d}.json',value)
        with guard:
            results.append(value)
            progress('QUALITY',completed_positions=len(results),total_positions=len(corpus))
        return value
    try:
        with ThreadPoolExecutor(max_workers=args.workers) as pool:list(pool.map(compare,corpus))
    finally:
        for uci in engines:uci.close()
    aggregate=[]
    for budget in BUDGETS:
        group=[r for r in runs if r['budget']==budget]
        games=sum(r['games'] for r in group);positions=sum(r['positions'] for r in group);seconds=sum(r['seconds'] for r in group)
        agreement=[];value_errors=[];regrets=[];negative=[];cp_cases=0
        for r in results:
            choice=r['searches'][str(budget)];reference=r['reference']
            agreement.append(choice['bestmove']==reference['bestmove'])
            probability=lambda info:1/(1+math.exp(-max(-16000,min(16000,info['score']))/409.39899034)) if info['score_type']=='cp' else float(info['score']>0)
            value_errors.append(abs(probability(choice['info'])-probability(reference['info'])))
            a=r['forced'][reference['bestmove']]['info'];b=r['forced'][choice['bestmove']]['info']
            if a['score_type']==b['score_type']=='cp' and a['bound']==b['bound']=='exact':
                gap=a['score']-b['score'];regrets.append(max(0,gap));negative.append(gap<0);cp_cases+=1
        aggregate.append(dict(budget=budget,games=games,positions=positions,seconds=seconds,
            positions_per_second=positions/seconds,positions_per_hour=positions/seconds*3600,
            games_per_hour=games/seconds*3600,mean_plies=positions/games,
            mean_depth=sum(r['mean_depth']*r['positions'] for r in group)/positions,
            reference_move_agreement=statistics.mean(agreement),value_probability_mae=statistics.mean(value_errors),
            cp_comparable_positions=cp_cases,mean_nonnegative_forced_gap_cp=statistics.mean(regrets) if regrets else None,
            forced_gap_ge50=sum(x>=50 for x in regrets)/len(regrets) if regrets else None,
            forced_gap_ge100=sum(x>=100 for x in regrets)/len(regrets) if regrets else None,
            forced_reference_reversal_fraction=statistics.mean(negative) if negative else None))
    save(out/'summary.json',dict(state='COMPLETE',seconds=time.monotonic()-started,positions=len(corpus),
        selfplay=runs,aggregate=aggregate,reference_nodes=args.reference_nodes,
        limitations=['24 games per budget are a production pilot, not a head-to-head strength gate.',
            'Reference is a deeper search of the same engine, not truth; cp regret is a heuristic.',
            'Common probes clear hash; production retains search history within each game.',
            'UCI reported nodes refer to printed completed iterations and may not equal the final stop counter.',
            'Training improvement per GPU hour is not measured; recommendations concern teacher production tradeoffs.']))
    progress('COMPLETE',aggregate=aggregate)

if __name__=='__main__':main()
