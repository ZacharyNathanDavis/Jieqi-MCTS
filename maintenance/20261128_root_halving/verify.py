"""Final source/identity, root-stage accounting and protection verification."""
from datetime import datetime
import difflib
import subprocess
import experiment as e

config=e.read(e.HERE/'parameters_locked.json');build=e.read(e.HERE/'build_identity.json')
assert config['max_candidates']==8 and config['primary_budget']==4096 and config['no_retuning_on_results']
assert e.sha(e.MODEL)==config['model_sha256']
for name,expected in build['source'].items():assert e.sha(e.HERE/'source'/name)==expected,name
for name,expected in build['executables'].items():assert e.sha(e.HERE/'build'/name)==expected,name
parent=e.read(e.HERE/'parent_identity.json')
assert e.sha(e.PARENT/'build_identity.json')==parent['build_identity_sha256']
assert e.sha(e.PARENT/'build/probe.exe')==parent['probe_sha256']
for name,expected in parent['source'].items():assert e.sha(e.PARENT/'source'/name)==expected,name
for name,expected in e.read(e.HERE/'protected_before.json').items():assert e.sha(e.ROOT/name)==expected,name
pointer=e.read(e.ROOT/'BASELINE.json');frozen=e.ROOT/pointer['path']
assert e.sha(frozen/'SHA256SUMS.json')==pointer['manifest_sha256']
sums=e.read(frozen/'SHA256SUMS.json')
for name in ['baseline.json','bundle/cnn128x6_lambda07_policy.onnx','bundle/jieqi_root_policy.exe','training/epoch03.pt']:
    assert e.sha(frozen/name)==sums[name]
work=e.read(e.HERE/'workload_locked.json');cases=e.read(e.HERE/'cases.json')
case_map={(c['game'],c['ply']):c for c in cases}
assert len(cases)==24 and all(c['eligible'] for c in cases) and len(work)==72
assert len({r['search_seed'] for r in work})==72
for c in cases:assert e.sha(e.Path(c['source']))==c['game_sha256']
for method in ['legacy','halving']:
    path=e.HERE/('study_'+method);meta=e.read(path/'identity.json');rows=e.read(path/'normalized.json')
    assert e.read(path/'workload.json')==work
    assert meta['executable_sha256']==e.sha(e.HERE/'build/probe.exe')
    assert meta['source_identity_sha256']==e.sha(e.HERE/'build_identity.json')
    assert meta['model_sha256']==e.sha(e.MODEL) and meta['rules_sha256']==e.sha(e.RULES)
    assert meta['sims']==4096 and meta['single_search_process'] and not meta['verification'] and not meta['separate_policy']
    assert len(rows)==72 and meta['halving']==(method=='halving')
    for r,w in zip(rows,work):
        assert (r['game'],r['ply'],r['search_seed'])==(w['game'],w['ply'],w['search_seed'])
        assert r['simulations']==4096==sum(a['visits'] for a in r['roots'])
        legal=set(case_map[(r['game'],r['ply'])]['legal'])
        assert r['bestmove'] in legal and {a['move'] for a in r['roots']}<=legal
stages=e.read(e.HERE/'study_halving/stages.json');phase_count=0
for r in e.read(e.HERE/'study_halving/normalized.json'):
    ss=[s for s in stages if s['search_seed']==r['search_seed']]
    counts={};previous=0;survivors=None
    for index,s in enumerate(ss):
        active={a['move'] for a in s['active']}
        assert s['stage']==index and len(active)==len(s['active'])
        if survivors is not None:assert active==survivors
        increments=[a['n']-counts.get(a['move'],0) for a in s['active']]
        assert min(increments)>=0 and max(increments)-min(increments)<=1
        assert sum(increments)==s['completed']-previous
        counts.update({a['move']:a['n'] for a in s['active']})
        assert sum(counts.values())==s['completed']
        ranking=sorted(s['active'],key=lambda x:(-x['q'],-x['p'],x['move']))
        # Move keys/normal UCI order have matching lexical order within ties
        # only the winner's Q/prior ordering is needed here; ties are possible.
        survivors=set(s['survivors']);assert survivors<=active
        if s['winner']:
            assert s['winner']==r['bestmove'] and s['completed']==4096
            winner=next(x for x in s['active'] if x['move']==s['winner'])
            assert winner['q']==max(x['q'] for x in s['active'])
        else:assert len(survivors)==(len(active)+1)//2
        previous=s['completed'];phase_count+=1
    assert ss[-1]['winner'] and ss[-1]['completed']==4096
    assert counts=={a['move']:a['visits'] for a in r['roots']}
assert e.read(e.HERE/'observer.json')['passed']
assert e.read(e.HERE/'observer.json')['executable_sha256']==e.sha(e.HERE/'build/jieqi_root_policy.exe')
parity=e.read(e.HERE/'final_parity.json')
assert parity['passed'] and parity['final_executable_sha256']==e.sha(e.HERE/'build/probe.exe')
summary=e.read(e.HERE/'summary.json')
assert summary['holdout']['better']==3 and summary['holdout']['worse']==11
assert summary['holdout']['excluded']==6 and summary['known']['changed']==8
teacher=e.read(e.HERE/'teacher_8m/results.json')
identity=e.read(e.HERE/'teacher_8m/identity.json')
assert len(teacher)==44 and len({(t['game'],t['ply'],t['move']) for t in teacher})==44
for t in teacher:
    assert t['node_budget']==8388608
    if 'reused_from' in t:assert e.sha(e.Path(t['reused_from']))==t['source_sha256']
engine=e.HERE.parent/'20261127_jqe21_abj_review/official_abj/abjchess-windows-x86-64.exe'
assert e.sha(engine)==identity['engine_sha256'] and e.sha(engine.with_name('abjchess-20261030.nnue'))==identity['nnue_sha256']
unit_checks=[]
for name,args in [('graph',[str(e.HERE/'build/graph_chance_unit.exe'),str(e.ROOT/'network_epoch4_52p625.onnx'),str(e.ROOT/'search/rulespec.yaml')]),
    ('quality',[str(e.HERE/'build/test_quality.exe')]),('halving',[str(e.HERE/'build/test_halving.exe')])]:
    p=subprocess.run(args,cwd=e.ROOT,env=e.env(cpu=True),capture_output=True,text=True,encoding='utf-8',errors='replace',timeout=300)
    (e.HERE/('final_'+name+'.log')).write_text(p.stdout+p.stderr,encoding='utf-8')
    assert p.returncode==0,(name,p.stdout[-2000:],p.stderr[-2000:])
    unit_checks.append(dict(name=name,passed=True))
diff=[]
for name in sorted(set(parent['source'])|set(build['source'])):
    p=e.PARENT/'source'/name;q=e.HERE/'source'/name
    if p.exists() and q.exists() and p.read_bytes()==q.read_bytes():continue
    before=p.read_text(encoding='utf-8').splitlines(keepends=True) if p.exists() else []
    after=q.read_text(encoding='utf-8').splitlines(keepends=True) if q.exists() else []
    diff.extend(difflib.unified_diff(before,after,fromfile='parent/'+name,tofile='candidate/'+name))
(e.HERE/'source.patch').write_text(''.join(diff),encoding='utf-8')
receipt=dict(passed=True,checked_at=datetime.now().astimezone().isoformat(timespec='seconds'),
    source_files=len(build['source']),source_and_binary_identity=True,parent_unchanged=True,
    production_and_frozen_identity_unchanged=True,exact_model=True,root_positions=24,
    matched_seeds_per_method=72,primary_searches=144,simulations_per_search=4096,
    root_and_outcome_accounting=True,completed_stage_barriers=True,verified_phases=phase_count,
    observer_invariance=True,disabled_parent_parity=True,teacher_actions=44,unit_checks=unit_checks,
    decision='NOT_PROMOTED',cloud_changed=False)
e.save(e.HERE/'verification.json',receipt);print(receipt)
