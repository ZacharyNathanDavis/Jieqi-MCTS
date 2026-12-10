import json,sys,gzip,hashlib
from pathlib import Path
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1]
sys.path.insert(0,str(ROOT/'search/tools'));sys.path.insert(0,str(ROOT/'maintenance/20261207_chance_fast_plan'))
from graph_runtime import UciProcess
from prepare_fast import environment,protect
def read(p):return json.loads(Path(p).read_text(encoding='utf-8'))
def cells(pieces):
    b=['.']*90
    for square,p in pieces.items():b[(9-int(square[1]))*9+ord(square[0])-97]=p
    return ''.join(b)
def main():
    runtime=protect();args=list(read(ROOT/'maintenance/20261205_abj_epoch04_positions/searches/epoch04_r2/startup.json')['args'])
    args[args.index('--model')+1]=runtime['model'];args.remove('--graph-feedback-pipeline');args+=['--graph-contract-checks']
    env=environment();env['JIEQI_UI_CONTINUOUS']='0'
    e=UciProcess(HERE/'build/jieqi_root_policy.exe',args,cwd=ROOT,env=env,name='Editor check')
    checks={};alllogs=[]
    try:
        alllogs+=e.command('isready','readyok',timeout=120)
        full=cells(dict(e0='K',e9='k',e4='P',a0='R',a9='r'))
        mixed=cells(dict(e0='K',e9='k',e4='P',b2='X',h2='X',b7='x',h7='x'))
        for text,side,r,b in [(full,'red','000000','000000'),(full,'black','000000','000000'),(mixed,'red','101000','010001'),(mixed,'black','101000','010001')]:
            out=e.command(f'jqsetup {text} {side} {r} {b} 7351','setup ');alllogs+=out;assert out[-1]=='setup ok',out
            alllogs+=e.command('jqbudget 512 0','budget ok')
            alllogs+=e.command('jqsearchseed 20261208','ok searchseed')
            lines=e.command('jqdecide','bestmove ',timeout=60);alllogs+=lines
            assert lines[-1].split()[1]!='(none)'
            checks[('mixed' if text==mixed else 'revealed')+'_'+side]=True
        before=e.command('jieqifen public','fen ')[-1]
        for text,side,r,b,reason in [(cells(dict(e0='K',e9='k')),'red','000000','000000','facing_kings'),
            (full,'red','100000','000000','pool_dark_count_mismatch'),
            (cells(dict(e0='K',e9='k',e4='P',d4='X')),'red','100000','000000','dark_must_stay_at_start')]:
            line=e.command(f'jqsetup {text} {side} {r} {b} 82','setup ')[-1];assert line=='setup error '+reason,line
            assert e.command('jieqifen public','fen ')[-1]==before
        checks['invalid_setup_transactional']=True
        # Hidden identities of the actual referee seed cannot alter search inputs/results at a fixed search seed.
        outputs=[]
        for seed in [11,98]:
            assert e.command(f'jqsetup {mixed} red 101000 010001 {seed}','setup ')[-1]=='setup ok'
            e.command('jqbudget 512 0','budget ok');e.command('jqsearchseed 99','ok searchseed')
            lines=e.command('jqdecide','bestmove ',timeout=60);alllogs+=lines
            outputs.append([x for x in lines if x.startswith(('rootstat ','bestmove '))])
        assert outputs[0]==outputs[1];checks['referee_hidden_assignment_invariance']=True
        e.command('jqsetup off','setup ');e.command('jqseed 123','ok seed');assert 'xxxxkxxxx/' in e.command('jieqifen public','fen ')[-1]
        checks['normal_new_game_restored']=True
    finally:e.close()
    with gzip.open(HERE/'engine_check.log.gz','wt',encoding='utf-8') as f:f.write('\n'.join(alllogs))
    (HERE/'engine_check.json').write_text(json.dumps(dict(state='PASS',checks=checks),indent=2),encoding='utf-8');print(checks,flush=True)
if __name__=='__main__':main()
