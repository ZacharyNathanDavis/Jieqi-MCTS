"""Build a small source-complete Linux CPU-only ABJ production upload."""
from pathlib import Path
import hashlib
import json
import shutil
import sys
import tarfile

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'cloud/abj_cpu'))
from patch_affinity import patch

def main():
    source=ROOT/'search/experiments/abj_soft_policy_20261115/source'
    target=ROOT/'cloud_upload/abj_cpu_100k_pinned32_20261122'
    if target.exists():raise FileExistsError('package staging already exists: '+str(target))
    target.mkdir(parents=True)
    shutil.copytree(source/'abjchess/src',target/'source')
    (target/'licenses').mkdir()
    for name,origin in [('GPL-3.0.txt',source/'LICENSE'),('THIRD_PARTY_NOTICES.md',source/'THIRD_PARTY_NOTICES.md'),
                        ('AUTHORS',source/'abjchess/AUTHORS'),('LICENSE-jqe-MIT.txt',source/'abjchess/LICENSE-jqe-MIT.txt')]:
        shutil.copy2(origin,target/'licenses'/name)
    upstream=hashlib.sha256((target/'source/selfplay.cpp').read_bytes()).hexdigest()
    patch(target/'source/selfplay.cpp')
    (target/'weights').mkdir()
    weights=ROOT/'search/experiments/abj_soft_policy_20261115/build_windows_avx2_bounded/smoke/abjchess-20261030.nnue'
    shutil.copy2(weights,target/'weights'/weights.name)
    for path in (ROOT/'cloud/abj_cpu').glob('*'):
        if path.suffix in ('.py','.sh','.md'):shutil.copy2(path,target/path.name)
    shutil.copy2(ROOT/'search/tools/convert_abj_records_to_network_v2.py',target/'convert_abj_records_to_network_v2.py')
    for path in target.rglob('*'):
        if path.is_file() and path.suffix in ('.py','.sh','.md','.cpp','.h','.inc','.txt'):
            text=path.read_text(encoding='utf-8')
            path.write_text(text,encoding='utf-8',newline='\n')
    metadata=dict(schema='abj_cpu_upload_v1',date='2026-11-22',default_workers=32,default_nodes=100000,
                  upstream_selfplay_sha256=upstream,weights_sha256=hashlib.sha256(weights.read_bytes()).hexdigest(),
                  changes=['optional cpus list pins each native worker before Searcher allocation',
                           'optional gameinfo records actual per-game RNG seed and record offset; unchanged go()/NNUE and labels'],
                  files={str(p.relative_to(target)).replace('\\','/'):hashlib.sha256(p.read_bytes()).hexdigest()
                         for p in sorted(target.rglob('*')) if p.is_file()})
    (target/'PACKAGE.json').write_text(json.dumps(metadata,indent=2)+'\n',encoding='utf-8',newline='\n')
    archive=target.with_suffix('.tar.gz')
    with tarfile.open(archive,'w:gz') as bundle:bundle.add(target,arcname=target.name)
    sha=hashlib.sha256(archive.read_bytes()).hexdigest()
    archive.with_suffix(archive.suffix+'.sha256').write_text(sha+'  '+archive.name+'\n',encoding='ascii')
    print(json.dumps(dict(archive=str(archive),bytes=archive.stat().st_size,sha256=sha)))

if __name__=='__main__':main()
