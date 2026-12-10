"""Custom setup off must preserve the previous UI fixed-budget searches exactly."""
import json,sys,gzip,hashlib
from pathlib import Path
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1]
sys.path.insert(0,str(ROOT/'search/tools'));sys.path.insert(0,str(ROOT/'maintenance/20261207_chance_fast_plan'))
from graph_runtime import UciProcess
from prepare_fast import environment,protect
def read(p):return json.loads(Path(p).read_text(encoding='utf-8'))
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def main():
    runtime=protect();cases=read(ROOT/'maintenance/20261208_ar_bts/positions.json')[:2];records={}
    args=list(read(ROOT/'maintenance/20261205_abj_epoch04_positions/searches/epoch04_r2/startup.json')['args'])
    args[args.index('--model')+1]=runtime['model'];args.remove('--graph-feedback-pipeline')
    env=environment();env['JIEQI_UI_CONTINUOUS']='0'
    for mode,exe in [('original',ROOT/'maintenance/20261208_playable_ui/build/jieqi_root_policy.exe'),('setup_off',HERE/'build/jieqi_root_policy.exe')]:
        e=UciProcess(exe,args,cwd=ROOT,env=env,name='UI parity')
        try:
            startup=e.command('isready','readyok',timeout=120)
            for c in cases:
                e.command('jqseed '+str(c['seed']),'ok seed')
                for m in c['moves']:assert e.command('jqapply '+m,'apply ')[-1].startswith('apply ok')
                e.command('jqbudget 1024 0','budget ok');e.command('jqsearchseed 20261208','ok searchseed')
                lines=e.command('jqdecide','bestmove ',timeout=60)
                signature=[l for l in lines if l.startswith(('rootstat ','bestmove ','rootvalue '))]
                assert not any(l.startswith('uianalysis ') for l in lines)
                records[mode,c['id']]=signature
                with gzip.open(HERE/f'parity_{mode}_{c["id"]}.log.gz','wt',encoding='utf-8') as f:f.write('\n'.join(startup+lines))
        finally:e.close()
    assert all(records['original',c['id']]==records['setup_off',c['id']] for c in cases)
    for p,h in read(HERE/'protected.json').items():assert sha(p)==h,p
    (HERE/'parity.json').write_text(json.dumps(dict(state='PASS',cases=len(cases),fixed_sims=1024,root_N_Q_move_identical=True,setup_off_no_extra_output=True,protected_files=594),indent=2),encoding='utf-8')
    print('SETUP_OFF_PARITY_PASS',len(cases),flush=True)
if __name__=='__main__':main()
