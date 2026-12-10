"""Sequential fixed-network root allocation experiments, no production writes."""
from pathlib import Path
import argparse
import hashlib
import json
import os
import subprocess
import sys

HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1]
PARENT=HERE.parent/'20261128_search_policy_weights'
SP=HERE.parent/'20261128_sp01_position_retest'
MODEL=SP/'sp01_sdpa8100.onnx';RULES=ROOT/'search/production_v2_20261114/rulespec.yaml'
sys.path.insert(0,str(ROOT/'search/tools'))
from graph_runtime import UciProcess

def read(p):return json.loads(p.read_text(encoding='utf-8-sig'))
def save(p,d):p.write_text(json.dumps(d,indent=2)+'\n',encoding='utf-8')
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def external(m):return m[0]+str(9-int(m[1]))+m[2]+str(9-int(m[3]))
def env(halving=False,cpu=False):
    e=os.environ.copy()
    for k in ('JIEQI_SEPARATE_POLICY_VISITS','JIEQI_SEMANTIC_SNAPSHOT','JIEQI_SEMANTIC_ROOT_ONLY','JIEQI_ORT_PROFILE_PREFIX'):e.pop(k,None)
    e.update(JIEQI_ROOT_HALVING='1' if halving else '0',JIEQI_QUALITY_MODE='diag',JIEQI_QUALITY_TRACE='0',
        JIEQI_TEST_CPU='1' if cpu else '0',JIEQI_TRT_ASYNC='1',JIEQI_TRT_POLICY_GATHER='1',
        JIEQI_SHARED_SPLIT_ROWS='0',JIEQI_GRAPH_STAGE_PROFILE='0',JIEQI_PIPELINE_PROFILE='0',
        JIEQI_TRT_ENGINE_CACHE_PATH=str(Path('D:/JieqiSP01Retest_20261128')/(sha(MODEL)+'_b32')),
        JIEQI_TRT_TIMING_CACHE_PATH=str(Path('D:/JieqiSP01Retest_20261128/timing.cache')))
    e['PATH']=os.pathsep.join([str(ROOT/'search/production_v2_20261114'),'D:/JieqiTensorRT_ort1202/runtime/tensorrt_libs','D:/cuda_dll',e.get('PATH','')])
    if cpu:e.pop('JIEQI_TRT_ASYNC',None);e.pop('JIEQI_TRT_POLICY_GATHER',None)
    return e

def suite():
    assert sha(MODEL)==read(HERE/'parameters_locked.json')['model_sha256']
    result=read(SP/'cases.json')
    for c in result:c['split']='known'
    previous={x['game'] for x in read(HERE.parent/'20261128_search_quality_implementation/holdout_locked.json')}
    previous|={x[0] for x in read(PARENT/'locked.json')['new_holdout']}
    config=read(HERE/'parameters_locked.json')
    assert not previous.intersection(config['new_holdout_games'])
    pending=[]
    for gid in config['new_holdout_games']:
        p=ROOT/f'search/experiments/nbt3_epoch03_feedback_vs_jqe_300_1s_20261127/game_{gid:03d}.json'
        game=read(p)
        for f in config['fractions']:
            pending.append(dict(game=gid,ply=max(2,min(len(game['moves'])-2,int(len(game['moves'])*f))),
                source=str(p),game_sha256=sha(p),deal_seed=game['seed'],family='jqe_arena_holdout',
                split='holdout',focus=[],selection=f'precommitted game and fraction {f}'))
    save(HERE/'holdout_before_search.json',pending)
    ref=UciProcess(HERE/'build/jieqi_root_policy.exe',['--truth-only','--cpu','--rulespec',RULES],cwd=ROOT,env=env(cpu=True))
    try:
        ref.command('isready','readyok')
        for case in pending:
            game=read(Path(case['source']));ref.command(f"jqseed {case['deal_seed']}",'ok seed')
            terminal=None
            for ply,move in enumerate(game['moves'][:case['ply']]):
                reply=ref.command('jqapply '+move,'apply ')[-1]
                assert reply.startswith('apply ok '),reply
                fields=dict(t.split('=',1) for t in reply.split() if '=' in t)
                if int(fields.get('res',0))!=0:terminal=dict(ply=ply+1,result=int(fields['res']));break
            case['eligible']=terminal is None
            if terminal:case['rule_terminal_before_target']=terminal
            else:
                side='black' if case['ply']%2 else 'red';case['side']=side
                case['fen']=ref.command('jqteacherfen '+side,'teacherfen ')[-1][11:]
                case['history_command']=ref.command('jqteacher '+side,'teacher ')[-1][8:]
                fields=dict(t.split('=',1) for t in ref.command('jqlegal','legal ')[-1].split() if '=' in t)
                case['legal']=fields['moves'].split(',')
                case['features_hex']=ref.command('jqfeaturesv2','featuresv2 ')[-1].split(' hex=',1)[1]
            result.append(case)
    finally:ref.close()
    save(HERE/'cases.json',result)
    original={(x['game'],x['ply'],x['repeat']):x for x in read(SP/'baseline_sp01/workload.json')}
    work=[]
    for repeat in range(3):
        for i,c in enumerate(result):
            if not c['eligible']:continue
            if c['split']=='known':row=dict(original[(c['game'],c['ply'],repeat)])
            else:row=dict(game=c['game'],ply=c['ply'],repeat=repeat,seed=c['deal_seed'],
                search_seed=713908311+1009*i+1000003*repeat,moves=read(Path(c['source']))['moves'][:c['ply']])
            row['split']=c['split'];work.append(row)
    save(HERE/'workload_locked.json',work)
    print('LOCKED',len(result),'positions',len(work),'root seeds',flush=True)

def run(tag,rows,halving=False,sims=4096,mode='pipeline',cpu=False,parent=False):
    out=HERE/tag;out.mkdir(exist_ok=False)
    save(out/'workload.json',rows)
    tsv=out/'workload.tsv';tsv.write_text(''.join(f"{r['game']}\t{r['seed']}\t{r['search_seed']}\t{','.join(r['moves'])}\n" for r in rows),encoding='utf-8')
    executable=(PARENT if parent else HERE)/'build/probe.exe'
    command=[str(executable),str(MODEL),str(RULES),str(tsv),str(sims),mode,'0','3','1']
    with (out/'rows.jsonl').open('w',encoding='utf-8') as stdout,(out/'stderr.log').open('w',encoding='utf-8') as stderr:
        p=subprocess.run(command,cwd=ROOT,env=env(halving,cpu),stdout=stdout,stderr=stderr,timeout=1800,
            creationflags=subprocess.BELOW_NORMAL_PRIORITY_CLASS|subprocess.CREATE_NO_WINDOW)
    if p.returncode:raise RuntimeError((out/'stderr.log').read_text(errors='replace')[-4000:])
    result=[json.loads(x) for x in (out/'rows.jsonl').read_text().splitlines() if x.startswith('{')]
    assert len(result)==len(rows)
    for r,w in zip(result,rows):
        assert (r['game'],r['ply'],r['search_seed'])==(w['game'],w['ply'],w['search_seed'])
        assert r['simulations']==sims==sum(a['visits'] for a in r['roots'])
        r['split']=w.get('split','contract');r['bestmove']=external(r['bestmove'])
        for a in r['roots']:
            a['move']=external(a['move'])
            for reply in a.get('replies',[]):reply['move']=external(reply['move'])
        assert r['bestmove'] in {a['move'] for a in r['roots']}
        assert all(a['coherent'] for a in r['roots'])
    stages=[]
    for line in (out/'stderr.log').read_text(errors='replace').splitlines():
        if line.startswith('rootshalving '):
            item=json.loads(line[len('rootshalving '):])
            for a in item['active']:a['move']=external(a['move'])
            item['survivors']=[external(m) for m in item['survivors']]
            if item['winner']:item['winner']=external(item['winner'])
            stages.append(item)
    # Probe warms up with a separate key; retain it in logs, exclude from rows.
    by_seed={w['search_seed'] for w in rows};stages=[x for x in stages if x['search_seed'] in by_seed]
    if halving:
        for r in result:
            phases=[x for x in stages if x['search_seed']==r['search_seed']]
            assert phases and phases[-1]['completed']==sims and phases[-1]['winner']==r['bestmove']
    else:assert not stages
    save(out/'normalized.json',result);save(out/'stages.json',stages)
    save(out/'identity.json',dict(halving=halving,sims=sims,execution_mode=mode,cpu=cpu,
        model_sha256=sha(MODEL),executable_sha256=sha(executable),rules_sha256=sha(RULES),
        source_identity_sha256=sha((PARENT if parent else HERE)/'build_identity.json'),single_search_process=True,
        verification=False,separate_policy=False,final_guard=False))
    print(tag,len(result),'roots',round(sum(x['elapsed_us'] for x in result)/1e6,3),'s',flush=True)
    return result

def parity_view(rows):return [{k:r[k] for k in ('game','ply','search_seed','bestmove','simulations','roots')} for r in rows]

def contracts():
    results=[]
    for name,args in [('graph_core',[str(HERE/'build/graph_chance_unit.exe'),str(ROOT/'network_epoch4_52p625.onnx'),str(ROOT/'search/rulespec.yaml')]),
        ('quality',[str(HERE/'build/test_quality.exe')]),('halving',[str(HERE/'build/test_halving.exe')])]:
        p=subprocess.run(args,cwd=ROOT,env=env(cpu=True),capture_output=True,text=True,encoding='utf-8',errors='replace',timeout=300)
        (HERE/(name+'.log')).write_text(p.stdout+p.stderr,encoding='utf-8');assert p.returncode==0,(name,p.stdout[-2000:],p.stderr[-2000:])
        results.append(dict(name=name,passed=True))
    save(HERE/'contracts.json',results)
    work=[x for x in read(HERE/'workload_locked.json') if x['split']=='known' and x['repeat']==0]
    a=run('parity_parent',work,sims=1024,mode='base',parent=True)
    b=run('parity_off',work,sims=1024,mode='base')
    assert parity_view(a)==parity_view(b)
    boundary=[]
    for sims in [1,7,31,33,65,257]:
        value=run('boundary_'+str(sims),work[:1],True,sims=sims)
        boundary.append(dict(sims=sims,passed=True))
    save(HERE/'parity.json',dict(passed=True,disabled_full_root_parity=True,roots=len(work),boundaries=boundary))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('phase',choices=['suite','contracts','study','final-parity']);args=p.parse_args()
    if args.phase=='suite':suite()
    elif args.phase=='contracts':contracts()
    elif args.phase=='final-parity':
        work=[x for x in read(HERE/'workload_locked.json') if x['split']=='known' and x['repeat']==0]
        a=run('final_parity_parent',work,sims=1024,mode='base',parent=True)
        b=run('final_parity_off',work,sims=1024,mode='base')
        assert parity_view(a)==parity_view(b)
        save(HERE/'final_parity.json',dict(passed=True,disabled_full_root_parity=True,roots=len(work),
            final_executable_sha256=sha(HERE/'build/probe.exe'),source_identity_sha256=sha(HERE/'build_identity.json')))
    else:
        work=read(HERE/'workload_locked.json');groups=[]
        for method in ['legacy','halving']:
            rows=run('study_'+method,work,halving=method=='halving')
            groups.append(dict(method=method,rows=rows));save(HERE/'study_progress.json',groups)
        save(HERE/'study.json',groups)
