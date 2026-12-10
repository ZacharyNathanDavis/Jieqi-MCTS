"""Portable native compact package, retaining the previous full-storage bundle."""
from pathlib import Path
import json,shutil,tarfile
from trace_data import HERE,ROOT,read,save,sha
from collect import validate_identity

def main():
 identity,build=validate_identity();name='abj_native_compact_cloud32_h128_20261201';folder=HERE/'release'/name
 if folder.exists():raise FileExistsError('Native release already exists')
 code=folder/'maintenance/20261201_abj_native_compact';code.mkdir(parents=True)
 names=['collect.py','control.py','runtime_support.py','profile.json','trace_data.py','targets.py','tactical_targets.py',
  'make_dataset.py','training.py','model.py','native_adapter.py','finalize_parallel.py','upgrade_dataset.py',
  'prepare.py','build_only.py','build_native.py','build_reducer.py','reduce_main.cpp','reducer.h','sha256.h',
  'bootstrap.sh','source_identity.json','return_sites.json','README.md','report.md']
 for n in names:shutil.copyfile(HERE/n,code/n)
 shutil.copytree(HERE/'vendor',code/'vendor');shutil.copytree(HERE/'source',code/'source')
 (code/'build').mkdir();shutil.copyfile(build['executable'],code/'build/abj-trace.exe')
 shutil.copyfile(HERE/'build/reduce_trace.exe',code/'build/reduce_trace.exe')
 save(code/'build.json',dict(build,executable='build/abj-trace.exe'))
 (folder/'weights').mkdir();weight=ROOT/identity['teacher']['weights'];shutil.copyfile(weight,folder/'weights'/weight.name)
 save(code/'identity.json',dict(identity,protected_sha256={},teacher=dict(identity['teacher'],weights='weights/'+weight.name)))
 tools=folder/'search/tools';tools.mkdir(parents=True)
 for n in ['convert_abj_records_to_network_v2.py','jieqi_nbt3_network.py','jieqi_nbt_transformer.py','jieqi_action_map2550.json']:
  shutil.copyfile(ROOT/'search/tools'/n,tools/n)
 aux=folder/'maintenance/20261129_aux_supervision';aux.mkdir()
 for n in ['model.py','config.json']:shutil.copyfile(ROOT/'maintenance/20261129_aux_supervision'/n,aux/n)
 licensing=ROOT/'search/third_party/abj_20261127/upstream/AB-JChess-26ed809bed760f112455f17126983ed5bf1e51bc'
 target=folder/'licenses';target.mkdir()
 for filename in ['LICENSE','Copying.txt','AUTHORS','THIRD_PARTY_NOTICES.md','LICENSE-jqe-MIT.txt']:
  for i,path in enumerate(list(licensing.rglob(filename))[:2]):shutil.copyfile(path,target/(str(i)+'_'+filename))
 (target/'json-MIT.txt').write_text('nlohmann/json 3.8.0, MIT. Full license is embedded at the beginning of source/vendor/json.hpp and vendor/json.hpp.\n',encoding='utf-8')
 (folder/'bootstrap.sh').write_text('#!/usr/bin/env bash\nset -euo pipefail\nexec bash "$(dirname -- "$0")/maintenance/20261201_abj_native_compact/bootstrap.sh" "$@"\n',encoding='utf-8',newline='\n')
 (folder/'RUN.txt').write_text('bash bootstrap.sh\nBuild and two complete smoke games precede background pinned32 production.\nHash128, nodes100000, compact, audit5percent. No training.\n',encoding='utf-8')
 files={str(p.relative_to(folder)).replace('\\','/'):sha(p) for p in folder.rglob('*') if p.is_file() and '__pycache__' not in p.parts and 'runtime' not in p.relative_to(folder).parts and p.suffix!='.pyc' and p.name not in ['build.json','reducer_identity.json']}
 save(code/'bundle.json',dict(schema='abj_native_compact_bundle_v1',files=files,source_identity=build['source_identity'],weights_sha256=sha(weight)))
 archive=HERE/'release'/(name+'.tar.gz')
 with tarfile.open(archive,'w:gz',compresslevel=6) as f:f.add(folder,arcname=name,filter=lambda m:None if 'runtime' in Path(m.name).parts or '__pycache__' in Path(m.name).parts or m.name.endswith('.pyc') else m)
 save(HERE/'release/package.json',dict(path=str(archive),sha256=sha(archive),bytes=archive.stat().st_size,source_files=len(files)))
 print(read(HERE/'release/package.json'))
if __name__=='__main__':main()
