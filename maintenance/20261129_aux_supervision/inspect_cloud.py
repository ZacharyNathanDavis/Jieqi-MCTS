"""Read-only inventory for the auxiliary-head calibration request."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path('/localdisk-tmp/jieqi-nbt3-abj-20261126')
EXT = ROOT / 'conditional_extension_20261128'


def read(path):
    return json.loads(path.read_text()) if path.is_file() else None


def main():
    out = dict(python=sys.executable, roots={}, processes=[])
    for p in [Path('/localdisk-tmp'), ROOT, EXT, Path('/root'), Path('/data'), Path('/mnt'),
              Path('/workspace'), Path('/opt/conda/envs')]:
        out['roots'][str(p)] = dict(exists=p.exists(), names=[x.name for x in p.iterdir()] if p.is_dir() else [])
    for name in ['cnn_selfplay_from_epoch06', 'cnn_selfplay_finetune']:
        p = EXT / name
        out[name] = dict(exists=p.is_dir(), summary=read(p / 'summary.json'),
                         cache_manifest=read(p / 'cache/manifest.json'))
        if (p / 'cache/games.json').exists():
            games = read(p / 'cache/games.json')
            out[name].update(games_count=len(games), first_game=games[0])
        for file in ['selfplay_epoch01.pt', 'selfplay_epoch02.pt', 'best.pt']:
            path = p / file
            if path.is_file():
                out[name][file] = dict(bytes=path.stat().st_size, sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    for pid in Path('/proc').iterdir():
        if not pid.name.isdigit():
            continue
        try:
            args = (pid / 'cmdline').read_bytes().split(b'\0')
            if any(x.endswith((b'/selfplay_followup.py', b'/epoch02.py', b'/train_nbt_abj.py')) for x in args):
                out['processes'].append(dict(pid=int(pid.name), command=[x.decode(errors='replace') for x in args if x]))
        except OSError:
            pass
    out['gpu'] = subprocess.run(['nvidia-smi', '--query-gpu=name,memory.total,memory.used,utilization.gpu',
                                '--format=csv,noheader'], capture_output=True, text=True).stdout
    out['disk'] = subprocess.run(['df', '-h'], capture_output=True, text=True).stdout
    try:
        import torch
        out['torch'] = [torch.__version__, torch.cuda.is_available(), torch.cuda.is_bf16_supported()]
    except ImportError:
        out['torch'] = 'not installed in default Python'
    for path in [ROOT / 'training_process.json', EXT / 'cnn_selfplay_from_epoch06/training_process.json']:
        out[str(path)] = read(path)
    out['python_candidates'] = [str(path) for pattern in ['/localdisk-tmp/*/bin/python*', '/opt/*/bin/python*',
        '/root/miniconda3/bin/python*', '/localdisk-tmp/*/.venv/bin/python*'] for path in Path('/').glob(pattern.lstrip('/'))]
    out['backups'] = {}
    for base in ['/root/jieqi_data', '/root/jieqi_platform_shadow_backup', '/root/jieqi_training_platform_v1', '/data/default']:
        p = Path(base)
        out['backups'][base] = dict(resolved=str(p.resolve()), exists=p.exists(),
            top=[dict(name=x.name, directory=x.is_dir(), bytes=x.stat().st_size if x.is_file() else None)
                 for x in p.iterdir()] if p.is_dir() else [])
        if p.is_dir():
            out['backups'][base]['subdirs'] = {x.name: [y.name for y in x.iterdir()][:30]
                for x in p.iterdir() if x.is_dir() and not x.is_symlink()}
    out['archive_games'] = {}
    import tarfile
    for path in Path('/root').glob('*training*.tar.gz'):
        with tarfile.open(path) as archive:
            names = archive.getnames()
        games = [x for x in names if '/game_' in x and x.endswith('.jsonl.gz')]
        out['archive_games'][str(path)] = dict(bytes=path.stat().st_size, games=len(games),
            first_names=names[:12], first_game=games[:1], last_game=games[-1:],
            plans=[x for x in names if x.endswith('/plan.json')][:12])
    print(json.dumps(out))


if __name__ == '__main__':
    main()
