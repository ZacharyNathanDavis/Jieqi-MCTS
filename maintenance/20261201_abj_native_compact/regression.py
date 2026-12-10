"""Matched replay of all 254 roots against the exact existing V3 cache."""
import sys,time,json
from pathlib import Path
from native_adapter import reduce
from trace_data import HERE,ROOT,read,save,parse_fen,sha
from make_dataset import load_lines,advance,split
from collect import validate_identity

def main():
 fixture=HERE.parent/'20261201_abj_storage_compare'
 results=read(fixture/'results.json');checks=[]
 start=time.perf_counter()
 for case in results['cases']:
  collection=Path(case['collection']);plan=read(collection/'plan.json')
  for game in collection.glob('worker_*/traces/game_*.jsonl.zst'):
   rows=load_lines(game);seed=rows[0]['seed'];views=[parse_fen(rows[1]['fen']) for _ in range(2)];progress=0
   for i,row in enumerate(rows[1:-1]):
    if row['trace']:
     trace=game.parent/(row['trace']+'.zst');cache=fixture/'cases'/case['name']/'root_cache'/f'g{seed}_p{i:03d}.jsonl.zst'
     expected=load_lines(cache)[0]['root_result']
     context=dict(game_seed=seed,split=split(seed),actual_ply=i,teacher_engine_sha256=plan['engine_sha256'],teacher_weights_sha256=plan['weights_sha256'])
     t=time.perf_counter();out=reduce(trace,root_no_progress=progress,root_views=views,context=context)
     elapsed=time.perf_counter()-t
     if out['samples']!=expected['samples']:
      save(HERE/'regression_failure.json',dict(case=case['name'],seed=seed,ply=i,expected=expected,out=out))
      raise AssertionError(f'Label mismatch {case["name"]} {seed} ply{i}')
     assert out['search_end']==expected['search_end'] and out['root_extras']==expected['root_extras']
     checks.append(dict(case=case['name'],seed=seed,ply=i,seconds=elapsed,rows=len(out['samples'])))
     if i%20==0 or case['name']=='high100k':print('MATCH',case['name'],i,round(elapsed,4),flush=True)
    side=row['side'];first,capture=advance(views[side],row,True);other,_=advance(views[side^1],row,False);views[side]=first;views[side^1]=other
    progress=0 if capture or row['reveal'] else progress+1
 validate_identity()
 save(HERE/'regression.json',dict(status='PASS',roots=len(checks),samples=sum(c['rows'] for c in checks),checks=checks,seconds=time.perf_counter()-start,
  all_selected_labels_equal=True,search_end_and_extras_equal=True,production_unchanged=True))
 print('ALL ROOTS PASS',len(checks),flush=True)
if __name__=='__main__':main()
