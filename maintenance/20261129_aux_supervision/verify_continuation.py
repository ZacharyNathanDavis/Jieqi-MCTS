"""Independent reload of each continued head checkpoint and original model."""
import json
from pathlib import Path
import sys

import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'search/tools'), str(HERE)]
from data import sha
from train import save_json


def main():
    output = HERE / 'local_heads_epochs02_04'
    read = lambda path: json.loads(Path(path).read_text(encoding='utf-8'))
    request, summary = read(output / 'request.json'), read(output / 'summary.json')
    history = read(output / 'history.json')
    initial = torch.load(HERE / 'local_heads_epoch01/aux_resume.pt', map_location='cpu', weights_only=False)
    if (summary['state'] != 'COMPLETE' or summary['additional_epochs'] != 3
            or summary['cumulative_epochs'] != 4 or summary['total_steps'] != 588
            or summary['continuation_train_positions'] != 450282
            or [row['epoch'] for row in history] != [1, 2, 3, 4]):
        raise ValueError('Did not complete exactly three additional epochs')
    frozen = {n: v for n, v in initial['state_dict'].items() if n.startswith(('base.', 'action_q.'))}
    checks = []
    for epoch, row in zip([2, 3, 4], history[1:]):
        heads_path, resume_path = output / f'heads_epoch{epoch:02d}.pt', output / f'aux_resume_epoch{epoch:02d}.pt'
        heads = torch.load(heads_path, map_location='cpu', weights_only=False)
        state = torch.load(resume_path, map_location='cpu', weights_only=False)
        if (sha(heads_path) != row['heads_sha256'] or sha(resume_path) != row['resume_sha256']
                or state['epoch'] != epoch or state['steps'] != epoch * 147):
            raise ValueError('Wrong continued epoch/step/artifact identity')
        if any(not torch.equal(v, state['state_dict'][n]) for n, v in frozen.items()):
            raise ValueError('Original model or unlabeled Q changed')
        if any(not torch.equal(v, state['state_dict'][n]) for n, v in heads['auxiliary_state_dict'].items()):
            raise ValueError('Separate head and full state disagree')
        optimizer_steps = {int(v['step']) for v in state['optimizer']['state'].values() if 'step' in v}
        if optimizer_steps != {epoch * 147}:
            raise ValueError('Optimizer state did not continue all prior batches')
        if any(row['original_pv_probe_max_abs'].values()):
            raise ValueError('Original P/V inference changed')
        if any(row['validation'][k] != history[0]['validation'][k] for k in ('value', 'policy')):
            raise ValueError('Original P/V validation changed')
        checks.append(dict(epoch=epoch, optimizer_steps=epoch * 147, frozen_tensors_unchanged=True,
            heads_sha256=row['heads_sha256'], resume_sha256=row['resume_sha256'], validation=row['validation']))
    expected_best = min(history, key=lambda row: row['validation']['auxiliary_objective'])
    if summary['best_epoch'] != expected_best['epoch'] or sha(output / 'best_heads.pt') != expected_best['heads_sha256']:
        raise ValueError('Best head file selection does not match validation history')
    report = dict(passed=True, additional_epochs=3, cumulative_epochs=4, total_steps=588,
        continuation_train_positions=450282, checks=checks,
        best_epoch=expected_best['epoch'], best_auxiliary_objective=expected_best['validation']['auxiliary_objective'],
        original_network_unchanged=True, unlabeled_q_unchanged=True, production_replaced=False)
    save_json(HERE / 'continuation_verification.json', report)
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
