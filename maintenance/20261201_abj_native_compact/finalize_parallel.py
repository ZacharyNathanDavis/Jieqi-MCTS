"""Bounded game-group finalization; independent observers/splits are preserved."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import argparse,copy,subprocess,sys,time
from trace_data import HERE,read,save,sha,need

COUNTS=['games','rows','actual_roots','internal_rows','searches_validated','legacy_records_cross_checked','events_validated','Q_labels','pair_labels',
 'strong_response_rows','reveal_successor_rows','reveal_condition_labels','reveal_complete_means','correction_labels','see_labels','see_nonzero',
 'see_negative','dark_threat_labels','dark_attacked_labels','dark_positive_loss_labels','tactical_roots']

def finalize(collection,output,workers=4):
 collection=Path(collection).resolve();output=Path(output).resolve();need(not output.exists(),'Final dataset already exists')
 need(1<=workers<=4,'Finalizers limited to 1..4');output.mkdir(parents=True)
 source=read(collection/'manifest.json');plan=read(collection/'plan.json')
 need(source['state']=='COMPLETE' and sha(collection/'plan.json')==source['plan_sha256'],'Uncommitted source')
 ids=[int(folder.name.split('_')[-1]) for folder in sorted(collection.glob('worker_*')) if folder.is_dir()]
 def one(worker):
  destination=output/f'worker_{worker:02d}'
  result=subprocess.run([sys.executable,str(HERE/'make_dataset.py'),str(collection),str(destination),'--worker-id',str(worker)],
   stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,encoding='utf-8')
  if result.returncode:raise RuntimeError(result.stdout[-3000:])
  return destination,read(destination/'manifest.json')
 start=time.perf_counter()
 with ThreadPoolExecutor(max_workers=min(workers,len(ids))) as pool:parts=list(pool.map(one,ids))
 result=copy.deepcopy(parts[0][1]);entries=[];seen=set()
 for folder,manifest in parts:
  for e in manifest['entries']:
   need(e['game_seed'] not in seen,'Duplicated game in finalized groups');seen.add(e['game_seed'])
   need(sha(folder/e['path'])==e['sha256'],'Final sample changed')
   entries.append(dict(e,path=str(Path(folder.name)/e['path'])))
 for key in COUNTS:result[key]=sum(m[key] for _,m in parts)
 result.update(entries=entries,finalization=dict(workers=min(workers,len(ids)),seconds=time.perf_counter()-start,
  groups=[dict(path=str(folder.relative_to(output)/'manifest.json'),sha256=sha(folder/'manifest.json')) for folder,_ in parts]))
 need(result['games']==source['games'] and result['actual_roots']==source['plies'],'Incomplete finalization')
 save(output/'manifest.json',result);print('FINALIZED',result['games'],result['rows'],result['finalization'],flush=True)
 return result

if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('collection',type=Path);p.add_argument('output',type=Path);p.add_argument('--workers',type=int,default=4);a=p.parse_args();finalize(a.collection,a.output,a.workers)
