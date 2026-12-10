"""Reload actual one-epoch artifacts and verify frozen/base/Q identities."""
import json
from pathlib import Path
import sys

import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'search/tools'), str(HERE)]
from model import AuxiliaryNBT3
from network_model_factory import load_checkpoint_model
from data import sha
from train import save_json


def main():
    output = HERE / 'local_heads_epoch01'
    summary = json.loads((output / 'summary.json').read_text(encoding='utf-8'))
    request = json.loads((output / 'request.json').read_text(encoding='utf-8'))
    parent = torch.load(request['parent'], map_location='cpu', weights_only=False)
    saved = torch.load(output / 'aux_resume.pt', map_location='cpu', weights_only=False)
    heads = torch.load(output / 'heads_epoch01.pt', map_location='cpu', weights_only=False)
    if (summary['state'] != 'COMPLETE' or summary['epochs'] != 1 or summary['steps'] != 147
            or summary['positions'] != 150094 or saved['epoch'] != 1):
        raise ValueError('One-epoch completion does not match the request')
    for name, value in parent['state_dict'].items():
        if not torch.equal(value, saved['state_dict']['base.' + name]):
            raise ValueError(f'Original parameter changed: {name}')
    torch.manual_seed(20261129)
    initial = AuxiliaryNBT3(load_checkpoint_model(parent, 'cpu'))
    for name, value in initial.action_q.state_dict().items():
        if not torch.equal(value, saved['state_dict']['action_q.' + name]):
            raise ValueError('Unlabeled action-Q parameters changed')
    changed = [name for name, value in initial.state_dict().items()
               if not torch.equal(value, saved['state_dict'][name])]
    if not changed or any(name.startswith(('base.', 'action_q.')) for name in changed):
        raise ValueError('Changed parameter scope invalid')
    for name, value in heads['auxiliary_state_dict'].items():
        if not torch.equal(value, saved['state_dict'][name]):
            raise ValueError('Separate head checkpoint differs from full checkpoint')
    if any(summary['original_pv_probe_max_abs'].values()):
        raise ValueError('Original inference outputs changed')
    if sha(output / 'heads_epoch01.pt') != summary['heads_sha256'] or sha(output / 'aux_resume.pt') != summary['resume_sha256']:
        raise ValueError('Training artifact hash mismatch')
    metrics = {name: dict(before=summary['initial_validation'][name], after=value,
        relative_change=(value / summary['initial_validation'][name] - 1) if summary['initial_validation'][name] else None)
        for name, value in summary['final_validation'].items()}
    verification = dict(passed=True, epochs=1, steps=147, train_positions=150094, validation_positions=15727,
        changed_tensors=changed, original_model_unchanged=True, unsupported_q_head_unchanged=True,
        separate_head_checkpoint_matches=True, original_pv_max_abs=summary['original_pv_probe_max_abs'],
        metrics=metrics, production_replaced=False)
    save_json(HERE / 'local_calibration_verification.json', verification)
    print(json.dumps(verification, indent=2))


if __name__ == '__main__':
    main()
