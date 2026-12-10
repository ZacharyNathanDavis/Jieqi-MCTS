"""Audit changed choices with the same fixed ABJ teacher used in SP1 retest."""
import gzip
import time
import experiment as e
from review_game_with_abj import fen_signature,parse_search

OUT=e.HERE/'teacher_8m';OUT.mkdir(exist_ok=True)
ENGINE=e.HERE.parent/'20261127_jqe21_abj_review/official_abj/abjchess-windows-x86-64.exe'
WEIGHTS=ENGINE.with_name('abjchess-20261030.nnue')
cases={(x['game'],x['ply']):x for x in e.read(e.HERE/'cases.json') if x['eligible']}
groups=e.read(e.HERE/'study.json');legacy,halving=groups[0]['rows'],groups[1]['rows']
choices={}
for a,b in zip(legacy,halving):
    assert (a['game'],a['ply'],a['search_seed'])==(b['game'],b['ply'],b['search_seed'])
    if a['bestmove']!=b['bestmove']:
        choices.setdefault((a['game'],a['ply']),set()).update([a['bestmove'],b['bestmove']])
for key,case in cases.items():
    if case['split']=='known':choices.setdefault(key,set()).update(case['focus'])
prior_identity=e.read(e.SP/'teacher_8m/identity.json')
assert e.sha(ENGINE)==prior_identity['engine_sha256'] and e.sha(WEIGHTS)==prior_identity['nnue_sha256']
e.save(OUT/'identity.json',dict(prior_identity,source='same fixed teacher, not latest20261127',
    purpose='paired changed actions under identical observer history; no strength claim'))
engine=e.UciProcess(ENGINE,cwd=ENGINE.parent,name='ABJ-fixed-20261031')
results=[]
try:
    engine.command('uci','uciok')
    for key,value in [('Threads',1),('Hash',32),('EvalFile',WEIGHTS),('ChaseRule','skyrule')]:engine.send(f'setoption name {key} value {value}')
    engine.command('isready','readyok')
    for key,moves in sorted(choices.items()):
        case=cases[key]
        for move in sorted(moves):
            path=OUT/f'g{key[0]}_p{key[1]}_{move}.json'
            previous=e.SP/'teacher_8m'/path.name
            if path.exists():results.append(e.read(path));continue
            if previous.exists():
                item=e.read(previous)
                assert fen_signature(item['observer_fen'])==fen_signature(case['fen']) and item['node_budget']==8388608
                item=dict(item,reused_from=str(previous),source_sha256=e.sha(previous))
                e.save(path,item);results.append(item)
                print(key,move,'reused matching teacher receipt',flush=True);continue
            assert move in case['legal']
            engine.send('ucinewgame');engine.send(case['history_command'])
            ready=engine.command('isready','readyok');assert not any('illegal' in x.lower() or 'error' in x.lower() for x in ready)
            engine.send('d');board=engine.command('isready','readyok')
            fen=next(x[4:] for x in board if x.startswith('fen '));assert fen_signature(fen)==fen_signature(case['fen'])
            command='go nodes 8388608 searchmoves '+move;start=time.perf_counter()
            lines=engine.command(command,'bestmove ',timeout=180);parsed=parse_search(lines);info=parsed.get('info')
            usable=bool(parsed['bestmove']==move and info and info['score_type']=='cp' and info['bound']=='exact' and abs(info['score'])<8000)
            item=dict(game=key[0],ply=key[1],move=move,node_budget=8388608,parsed=parsed,
                usable_exact_cp=usable,accepted=parsed['bestmove']==move,observer_fen=case['fen'],abj_fen=fen,
                seconds=time.perf_counter()-start,ordinary_score_limitation='mate/native rule shortcuts and bounds excluded')
            e.save(path,item);results.append(item)
            with gzip.open(path.with_suffix('.log.gz'),'wt',encoding='utf-8') as f:
                f.write('\n'.join(['> ucinewgame','> '+case['history_command'],*ready,'> d',*board,'> '+command,*lines])+'\n')
            e.save(OUT/'progress.json',results)
            print(key,move,info,flush=True)
finally:engine.close()
e.save(OUT/'results.json',results)
print('COMPLETE teacher',len(results),'unique actions',flush=True)
