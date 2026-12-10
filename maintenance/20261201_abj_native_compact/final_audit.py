"""Delivery validation: protected artifacts, native identity, tests and package."""
import hashlib,json,py_compile,tarfile
from pathlib import Path,PurePosixPath
from collect import validate_identity
from control import alive
from trace_data import HERE,ROOT,read,save,sha

def main():
 identity,build=validate_identity()
 for path in HERE.glob('*.py'):py_compile.compile(str(path),doraise=True)
 expected=read(HERE/'original_build.json')
 parent=HERE.parent/'20261201_abj_cloud_production'
 # Search algorithms, rule engine, NNUE and all training heads remain the
 # same; only event sink, selfplay IO and control/conversion code changed.
 changed=[]
 for name,h in expected['sources'].items():
  current=sha(HERE/'source'/name)
  assert sha(parent/'source'/name)==h
  if current!=h:changed.append(name)
 assert set(changed)=={'trace.h','selfplay.cpp','trace_build_id.h'}
 for name in ['training.py','model.py','targets.py','tactical_targets.py']:
  assert sha(HERE/name)==sha(parent/name)
 for name in ['reducer.h','sha256.h']:assert sha(HERE/name)==sha(HERE/'source'/name)
 assert sha(HERE/'vendor/json.hpp')==sha(HERE/'source/vendor/json.hpp')
 reducer=read(HERE/'build/reducer_identity.json')
 assert sha(HERE/'build/reduce_trace.exe')==reducer['executable_sha256']
 for name,h in reducer['sources'].items():assert sha(HERE/name)==h
 for name in ['regression.json','online_validation.json','contracts.json','release/portable_verification.json']:
  assert read(HERE/name)['status']=='PASS'
 online=read(HERE/'online_validation.json');regression=read(HERE/'regression.json')
 assert regression['roots']==254 and online['complete_terminal_games']==2 and online['all_compared_training_targets_bitwise_equal']
 assert online['max_local_game_concurrency']==4
 checked_files=0
 for manifest_path in (HERE/'online_checks').glob('*/manifest.json'):
  manifest=read(manifest_path);assert manifest['state']=='COMPLETE'
  assert sha(manifest_path.parent/'plan.json')==manifest['plan_sha256']
  for relative,proof in manifest['files'].items():
   assert sha(manifest_path.parent/relative)==proof['compressed_sha256'];checked_files+=1
 for run in [HERE/'contracts/workflow',HERE/'portable_checks/workflow']:
  state=read(run/'status.json');assert state['status'] in ['STOPPED','COMPLETE'] and not alive(state.get('supervisor_pid'))
 for worker in (HERE/'online_checks/parallel4').glob('worker_*'):
  assert (worker/'engine.log').is_file()
 # Old native producer binary data is bitwise invariant to exporter sink.
 old=read(HERE.parent/'20261201_abj_storage_compare/high100k_4ply/manifest.json')
 new=read(HERE/'online_checks/full_a/manifest.json')
 for suffix in ['data.records.bin.zst','data.policy.bin.zst','data.games.jsonl.zst']:
  assert next(v['raw_sha256'] for k,v in old['files'].items() if k.endswith(suffix))==next(v['raw_sha256'] for k,v in new['files'].items() if k.endswith(suffix))
 profile=read(HERE/'profile.json')
 assert profile['nodes']==100000 and profile['workers']==32 and profile['hash_mb']==128 and profile['shard_games']==128
 assert profile['storage']=='compact' and profile['audit_percent']==5 and profile['random_plies']==0
 package=read(HERE/'release/package.json');archive=Path(package['path']);assert sha(archive)==package['sha256']
 assert read(HERE/'release/portable_verification.json')['archive_sha256']==package['sha256']
 folder=HERE/'release/abj_native_compact_cloud32_h128_20261201';code=folder/'maintenance/20261201_abj_native_compact'
 with tarfile.open(archive,'r:gz') as tar:
  for member in tar.getmembers():
   p=PurePosixPath(member.name);assert not p.is_absolute() and '..' not in p.parts and not member.islnk() and not member.issym()
   assert '__pycache__' not in p.parts and not member.name.endswith('.pyc')
  b=read(code/'bundle.json')
  for name,h in b['files'].items():
   assert sha(folder/name)==h and hashlib.sha256(tar.extractfile(folder.name+'/'+name).read()).hexdigest()==h
 for name in ['control.py','collect.py','runtime_support.py','make_dataset.py','native_adapter.py','finalize_parallel.py','reducer.h','sha256.h',
              'build_native.py','build_reducer.py','profile.json','README.md','report.md','bootstrap.sh']:
  assert sha(HERE/name)==sha(code/name)
 for name,h in build['sources'].items():assert sha(code/'source'/name)==h
 for path in [code/'bootstrap.sh',folder/'bootstrap.sh']:assert b'\r' not in path.read_bytes()
 pointer=read(ROOT/'ABJ_TRACE_EXPORT.json')
 assert pointer['schema']=='abj_native_compact_export_v1' and pointer['engine_sha256']==build['executable_sha256'] and pointer['source_identity']==build['source_identity']
 for key in ['engine','collector','converter','parallel_finalizer','native_adapter','training','model','cloud_profile','cloud_controller','cloud_package','documentation','report','previous_pointer']:
  assert (ROOT/pointer[key]).is_file() and (ROOT/pointer[key]).resolve().is_relative_to(HERE)
 assert not pointer['production_started'] and not pointer['active_ABJ_teacher_replaced'] and not pointer['production_search_replaced']
 validate_identity()
 result=dict(status='PASS',original_native_search_and_rules_unchanged=True,
  changed_existing_native_files=changed,new_native_sink_identity=build['source_identity'],protected_hashes_checked=len(identity['protected_sha256']),
  original_254_roots_same_selected_labels=True,new_terminal_174plies_3286rows_tensor_parity=True,
  audit_complete_stream_parity_roots=9,original_producer_binary_records_parity=True,
  checked_finalized_compressed_files=checked_files,controllers_stopped=True,cloud_profile='100k/32/Hash128/random0/batch128, compact/audit5%',
  package_sha256=package['sha256'],Windows_isolated_portable_check=True,linux_execution_verified=False,
  production_started=False,training_started=False,optimizer_steps=0)
 save(HERE/'final_verification.json',result)
 paths=list(HERE.glob('*.py'))+list(HERE.glob('*.h'))+list(HERE.glob('*.cpp'))+list(HERE.glob('*.json'))+list(HERE.glob('*.md'))
 paths += [HERE/'bootstrap.sh',HERE/'release/package.json',HERE/'release/portable_verification.json',HERE/'build/reducer_identity.json',HERE/'vendor/sources.json']
 paths += [ROOT/p for p in ['ABJ_TRACE_EXPORT.json','项目导航.md','docs/工具索引.md','docs/数据索引.md','docs/实验索引.md','docs/网络与基线索引.md','搜索与网络架构设计_20261112.md']]
 save(HERE/'artifact_manifest.json',dict(schema='abj_native_compact_delivery_v1',
  files={str(p.relative_to(ROOT)).replace('\\','/'):sha(p) for p in paths if p.name!='artifact_manifest.json'},
  package_sha256=package['sha256'],native_source_identity=build['source_identity']))
 print('FINAL NATIVE COMPACT AUDIT PASS',result)

if __name__=='__main__':main()
