"""Build a source-only portable training bundle, with the pinned SP1 checkpoint."""
import hashlib
import json
from pathlib import Path
import shutil
import tarfile

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
NAME = 'abj_route_training_20261205'


def main():
    release = HERE / 'release'; stage = release / NAME
    stage.mkdir(parents=True,exist_ok=True)
    files = [f'maintenance/20261205_abj_route_training/{name}' for name in
        ('train_model.py','losses.py','data.py','train.py','control.py')]
    files += [f'maintenance/20261201_abj_native_compact/{name}.py' for name in
        ('training','tactical_targets','trace_data','make_dataset','native_adapter','targets','root_label_sources','action_table','model')]
    files += ['maintenance/20261129_aux_supervision/model.py','maintenance/20261202_nbt3_readout/model.py',
        'maintenance/20261204_nbt3_route_readout/expanded_model.py']
    files += [f'search/tools/{name}' for name in ('jieqi_nbt3_network.py','jieqi_nbt_transformer.py',
        'nbt_inference_export.py','jieqi_action_map2550.json')]
    hashes = {}
    for rel in files:
        target = stage/rel; target.parent.mkdir(parents=True,exist_ok=True); shutil.copyfile(ROOT/rel,target)
        hashes[rel] = hashlib.sha256(target.read_bytes()).hexdigest()
    pairs = [(HERE/'bootstrap.sh','bootstrap.sh'), (HERE/'README.md','README.md'),
        (ROOT/'maintenance/20261128_epoch06_sp01_download/downloads/abj_epoch06_sp_epoch01.pt','weights/abj_epoch06_sp_epoch01.pt')]
    for source, rel in pairs:
        target = stage/rel; target.parent.mkdir(parents=True,exist_ok=True); shutil.copyfile(source,target)
        hashes[rel] = hashlib.sha256(target.read_bytes()).hexdigest()
    (stage/'bundle.json').write_text(json.dumps(dict(schema='abj_route_training_bundle_v1',files=hashes),indent=2)+'\n',encoding='utf-8')
    archive = release/(NAME+'.tar.gz')
    with tarfile.open(archive,'w:gz',compresslevel=6) as tar:
        for path in sorted(stage.rglob('*')):
            if path.is_file() and '__pycache__' not in path.parts:
                tar.add(path,arcname=str(Path(NAME)/path.relative_to(stage)),recursive=False)
    report = dict(path=str(archive),bytes=archive.stat().st_size,sha256=hashlib.sha256(archive.read_bytes()).hexdigest(),
        file_count=len(hashes)+1,epochs=5,loader_workers=12,cpu_threads=4,training_data_included=False)
    (release/'package.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(report,ensure_ascii=False))


if __name__=='__main__':
    main()
