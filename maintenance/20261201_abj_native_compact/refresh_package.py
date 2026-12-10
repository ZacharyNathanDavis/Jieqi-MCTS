"""Refresh the in-turn staging bundle after portable fixes; retain old receipt."""
from pathlib import Path
import shutil,tarfile
from trace_data import HERE,read,save,sha
def main():
 release=HERE/'release';folder=release/'abj_native_compact_cloud32_h128_20261201';code=folder/'maintenance/20261201_abj_native_compact'
 previous=read(release/'package.json')
 if not (release/'initial_package_receipt.json').exists():save(release/'initial_package_receipt.json',previous)
 for p in code.glob('*'):
  if p.is_file() and p.name not in ['identity.json','bundle.json','build.json'] and (HERE/p.name).is_file():shutil.copyfile(HERE/p.name,p)
 for name in ['online_validation.json','contracts.json','metrics.json','regression.json']:
  shutil.copyfile(HERE/name,code/name)
 shutil.copyfile(HERE/'build/reduce_trace.exe',code/'build/reduce_trace.exe')
 shutil.copyfile(HERE/'build/reducer_identity.json',code/'build/reducer_identity.json')
 b=read(code/'bundle.json');b['files']={str(p.relative_to(folder)).replace('\\','/'):sha(p) for p in folder.rglob('*') if p.is_file() and '__pycache__' not in p.parts and 'runtime' not in p.relative_to(folder).parts and p.suffix!='.pyc' and p.name not in ['bundle.json','build.json','reducer_identity.json']}
 save(code/'bundle.json',b)
 archive=Path(previous['path'])
 with tarfile.open(archive,'w:gz',compresslevel=6) as tar:tar.add(folder,arcname=folder.name,filter=lambda m:None if 'runtime' in Path(m.name).parts or '__pycache__' in Path(m.name).parts or m.name.endswith('.pyc') else m)
 save(release/'package.json',dict(path=str(archive),sha256=sha(archive),bytes=archive.stat().st_size,source_files=len(b['files'])))
 print(read(release/'package.json'))
if __name__=='__main__':main()
