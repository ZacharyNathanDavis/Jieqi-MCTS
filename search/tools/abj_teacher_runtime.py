"""Canonical ABJ teacher paths; historical callers may still pass explicit files."""
import hashlib
import json
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parents[2]


def teacher_paths(producer=False):
    manifest = json.loads((ROOT / 'ABJ_TEACHER.json').read_text(encoding='utf-8'))
    if manifest.get('schema') != 'jieqi_abj_teacher_v1':
        raise ValueError('Unsupported ABJ teacher manifest')
    key = 'producer_executable' if producer else 'analysis_executable'
    return ROOT / manifest[key], ROOT / manifest['weights']


def weight_filename(path):
    name = Path(path).name
    if not re.fullmatch(r'[A-Za-z0-9_.-]+', name):
        raise ValueError('ABJ selfplay network filename must be an ASCII token without spaces')
    return name


def network_load_confirmed(lines):
    """Accept explicit loads of raw/checked big or small nets, reject errors."""
    return (not any('ERROR' in line or 'failed to load' in line for line in lines)
            and any('EvalFile loaded ' in line for line in lines)
            and any(line.startswith('info string net type ') for line in lines))


def verify_active_teacher():
    manifest = json.loads((ROOT / 'ABJ_TEACHER.json').read_text(encoding='utf-8'))
    for key in ['analysis_executable', 'producer_executable', 'weights']:
        digest = hashlib.sha256((ROOT / manifest[key]).read_bytes()).hexdigest()
        if digest != manifest[key + '_sha256']:
            raise ValueError(f'Active ABJ teacher identity mismatch: {key}')
    return manifest
