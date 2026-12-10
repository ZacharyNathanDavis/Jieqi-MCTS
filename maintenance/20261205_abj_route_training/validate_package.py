"""Exercise the actual archive in an independent directory and detached CLI."""
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tarfile
import time

HERE = Path(__file__).resolve().parent


def call(args, expected=0):
    result = subprocess.run(args, capture_output=True, text=True, encoding='utf-8', errors='replace')
    if (expected == 0 and result.returncode != 0) or (expected != 0 and result.returncode == 0):
        raise RuntimeError(str(args) + '\n' + result.stdout[-3000:] + result.stderr[-3000:])
    return result.stdout + result.stderr


def main():
    report = json.loads((HERE/'validation.json').read_text(encoding='utf-8'))
    check = Path(report['checks']); dest = check/'portable'; dest.mkdir(exist_ok=True)
    archive = HERE/'release/abj_route_training_20261205.tar.gz'
    with tarfile.open(archive) as tar:
        tar.extractall(dest, filter='data')
    root = dest/'abj_route_training_20261205'
    code = root/'maintenance/20261205_abj_route_training'
    data = dest/'relocated_data'; shutil.copytree(check/'fixture',data)
    output = dest/'run'
    command = [sys.executable,str(code/'control.py')]
    extras = ['--data',str(data/'index.json'),'--device','cpu','--epochs','1','--batch','4',
        '--microbatch','2','--loader-workers','2','--cpu-threads','4','--warmup-steps','1']
    source = code/'losses.py'; original = source.read_bytes()
    source.write_bytes(original+b'\n# checksum regression\n')
    failure = call([*command,'start','--out',str(output),*extras],expected=1)
    assert 'Training package changed:' in failure
    source.write_bytes(original)
    launched = call([*command,'start','--out',str(output),*extras])
    assert '"state": "STARTED"' in launched
    conflict = call([*command,'start','--out',str(output),*extras],expected=1)
    assert 'holds' in conflict or 'running' in conflict or 'BlockingIOError' in conflict
    deadline = time.monotonic()+120
    while time.monotonic() < deadline:
        state = json.loads(call([*command,'status','--out',str(output)]))
        if state.get('state') in ('COMPLETE','FAILED_RESUMABLE') and not state['supervisor_alive']:
            break
        time.sleep(.5)
    else:
        call([*command,'stop','--out',str(output)])
        raise TimeoutError('Detached package regression did not finish')
    assert state['state']=='COMPLETE', (state,(output/'train.log').read_text(encoding='utf-8')[-6000:])
    assert state['step']==2 and state['epoch']==1
    assert (output/'network_best.pt').is_file()
    exit_status = json.loads((output/'exit.json').read_text())
    assert exit_status['exit_code']==0
    report = dict(status='PASS',archive=str(archive),portable_root=str(root),
        independent_archive_CPU_training=True,relocated_training_only_data=True,
        original_producer_and_trajectory_not_required=True,detached_start_lock_handoff=True,
        duplicate_start_rejected=True,changed_bundle_rejected=True,
        multiprocessing_workers=2,completed_epochs=1,optimizer_steps=2,
        cloud_GPU_not_tested_locally=True)
    (HERE/'deployment_validation.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(report,ensure_ascii=False,indent=2))


if __name__=='__main__':
    main()
