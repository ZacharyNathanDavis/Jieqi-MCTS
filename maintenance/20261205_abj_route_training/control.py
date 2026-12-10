"""Standard-library start/stop/status control; closing SSH leaves training alive."""
import argparse
import contextlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

HERE = Path(__file__).resolve().parent
DEFAULT_OUT = '/root/autodl-tmp/abj_route_training_20261205'


@contextlib.contextmanager
def file_lock(path, blocking=False):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('a+b') as stream:
        if os.name == 'nt':
            import msvcrt
            stream.seek(0); stream.write(b'0'); stream.flush(); stream.seek(0)
            while True:
                try:
                    msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1); break
                except OSError:
                    if not blocking:
                        raise RuntimeError('Another process holds ' + str(path))
                    time.sleep(.1)
        else:
            import fcntl
            fcntl.flock(stream, fcntl.LOCK_EX | (0 if blocking else fcntl.LOCK_NB))
        try:
            yield
        finally:
            if os.name == 'nt':
                stream.seek(0); msvcrt.locking(stream.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                fcntl.flock(stream, fcntl.LOCK_UN)


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def save(path, value):
    temp = Path(str(path) + f'.{os.getpid()}.tmp')
    temp.write_text(json.dumps(value, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
    os.replace(temp, path)


def alive(pid):
    if not isinstance(pid, int) or pid <= 0:
        return False
    if os.name == 'nt':
        import ctypes
        kernel = ctypes.windll.kernel32
        handle = kernel.OpenProcess(0x1000, False, pid)
        if not handle:
            return False
        code = ctypes.c_ulong()
        ok = kernel.GetExitCodeProcess(handle, ctypes.byref(code))
        kernel.CloseHandle(handle)
        return bool(ok and code.value == 259)
    try:
        os.kill(pid, 0)
        proc = Path(f'/proc/{pid}/stat')
        return not proc.exists() or proc.read_text().split(') ', 1)[1][0] != 'Z'
    except ProcessLookupError:
        return False


def status(out):
    launch = read(out / 'launch.json') if (out / 'launch.json').exists() else {}
    value = read(out / 'status.json') if (out / 'status.json').exists() else dict(state='NOT_STARTED')
    value.update(out=str(out), supervisor_pid=launch.get('pid'), supervisor_alive=alive(launch.get('pid')),
        trainer_alive=alive(value.get('pid')), stop_requested=(out / 'STOP').exists())
    if value.get('state') in ('TRAINING', 'VALIDATING', 'RESUMED', 'CHECKING_DATA', 'EPOCH_COMPLETE') and not value['supervisor_alive'] and not value['trainer_alive']:
        value['observed_state'] = 'INTERRUPTED_RESUME_WITH_START'
    print(json.dumps(value, indent=2, ensure_ascii=False))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('command', choices=('start', 'status', 'stop', '_run'))
    p.add_argument('--out', default=DEFAULT_OUT)
    args, extra = p.parse_known_args()
    out = Path(args.out).resolve(); out.mkdir(parents=True, exist_ok=True)
    if args.command == 'status':
        status(out); return
    if args.command == 'stop':
        (out / 'STOP').write_text('Save after a complete optimizer step.\n', encoding='utf-8')
        print('STOP_REQUESTED: saves a complete checkpoint after the current step; validation can stop between groups'); return
    if args.command == '_run':
        # The parent still holds this lock while writing launch.json. Wait.
        with file_lock(out / 'start.lock', blocking=True):
            pass
        with file_lock(out / 'supervisor.lock', blocking=False):
            code = subprocess.call([sys.executable, '-u', str(HERE / 'train.py'), '--out', str(out), *extra])
            save(out / 'exit.json', dict(exit_code=code, finished=time.time()))
            sys.exit(code)
    with file_lock(out / 'start.lock', blocking=False):
        # Lock tests also cover trainers started directly without this control.
        with file_lock(out / 'supervisor.lock', blocking=False), file_lock(out / 'train.lock', blocking=False):
            pass
        launch = read(out / 'launch.json') if (out / 'launch.json').exists() else {}
        previous = read(out / 'status.json') if (out / 'status.json').exists() else {}
        if alive(launch.get('pid')) or alive(previous.get('pid')):
            raise RuntimeError('An existing trainer is still running; use status/stop')
        if not extra and launch.get('training_args'):
            extra = launch['training_args']
        if (out / 'latest.pt').exists() and not extra:
            raise ValueError('Resume requires the original launch arguments')
        # Perform real-label GPU forward/backward before returning STARTED.
        command = [sys.executable, '-u', str(HERE / 'train.py'), '--out', str(out), *extra]
        print('PREFLIGHT: checking package, dataset, GPU and real-label backward (0 updates)', flush=True)
        subprocess.run([*command, '--preflight'], check=True)
        (out / 'STOP').unlink(missing_ok=True)
        if (out / 'latest.pt').exists():
            print('RESUMING latest complete optimizer step; original dataset and schedule required', flush=True)
        with (out / 'train.log').open('a', encoding='utf-8') as log:
            options = dict(stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT, close_fds=True)
            if os.name == 'nt':
                options['creationflags'] = subprocess.CREATE_NEW_PROCESS_GROUP | subprocess.DETACHED_PROCESS
            else:
                options['start_new_session'] = True
            process = subprocess.Popen([sys.executable, '-u', str(HERE / 'control.py'), '_run', '--out', str(out), *extra], **options)
        save(out / 'launch.json', dict(pid=process.pid, training_args=extra, started=time.time()))
        print(json.dumps(dict(state='STARTED', pid=process.pid, out=str(out), log=str(out / 'train.log'),
            command=command, note='Run status for training progress; loss is not a strength result'), ensure_ascii=False))


if __name__ == '__main__':
    main()
