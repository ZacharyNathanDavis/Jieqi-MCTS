"""Bounded real-data smoke: prepare, four GPU steps, strip/export/reload."""
import copy
import gzip
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import torch
import onnxruntime as ort

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'search/tools'), str(HERE)]
from data import GameDataset, action_q_labels, decode, read_game, sha, split_for_seed
from model import AuxiliaryNBT3
from network_model_factory import load_checkpoint_model
from train import save_json


def main():
    torch.set_num_threads(2)
    config = json.loads((HERE / 'config.json').read_text(encoding='utf-8'))
    source = Path('E:/jieqi_graph_selfplay_20261119_until2300')
    plan = json.loads((source / 'plan.json').read_text(encoding='utf-8'))
    entries = []
    counts = {'train': 0, 'validation': 0}
    for path in sorted(source.glob('game_*.jsonl.gz')):
        header, rows = read_game(path)
        split = split_for_seed(header['seed'])
        if counts[split] >= {'train': 3, 'validation': 1}[split]:
            continue
        counts[split] += 1
        entries.append(dict(path=str(path), sha256=sha(path), seed=str(header['seed']), plies=len(rows),
            split=split, generation=0, **{k: plan[k] for k in ('model_sha256', 'engine_sha256', 'rulespec_sha256')},
            plan_sha256=sha(source / 'plan.json')))
        if counts == {'train': 3, 'validation': 1}:
            break
    if counts != {'train': 3, 'validation': 1}:
        raise ValueError('Need disjoint whole-game smoke data')
    data_dir = HERE / 'smoke_data'
    data_dir.mkdir(exist_ok=False)
    manifest = dict(schema='nbt3_aux_game_manifest_v1', entries=entries,
        rulespec_sha256=plan['rulespec_sha256'], validation_fraction=.1,
        positions=sum(e['plies'] for e in entries), games=4,
        scope='bounded pipeline verification only; three old CNN training games and one deal holdout')
    save_json(data_dir / 'manifest.json', manifest)
    # The main and future-board losses see only real trajectory labels.
    cmd = [sys.executable, str(HERE / 'train.py'), 'train', '--manifest', str(data_dir / 'manifest.json'),
        '--out', str(HERE / 'smoke_train'), '--max-steps', '4', '--batch-size', '32', '--device', 'cuda']
    with (HERE / 'smoke_train.log').open('w', encoding='utf-8') as f:
        subprocess.run(cmd, cwd=ROOT, stdout=f, stderr=subprocess.STDOUT, check=True, timeout=300)
    cmd = [sys.executable, str(HERE / 'train.py'), 'export',
        '--checkpoint', str(HERE / 'smoke_train/best_base.pt'), '--output', str(HERE / 'smoke_export/model.onnx')]
    with (HERE / 'smoke_export.log').open('w', encoding='utf-8') as f:
        subprocess.run(cmd, cwd=ROOT, stdout=f, stderr=subprocess.STDOUT, check=True, timeout=300)
    base = load_checkpoint_model(torch.load(HERE / 'smoke_train/best_base.pt', map_location='cpu', weights_only=False), 'cpu').eval()
    dataset = GameDataset(data_dir / 'manifest.json', config)
    batch = dataset.batch(dataset.ids['validation'][:7])
    # Compare stripped post-update P/V against ORT using actual unseen game inputs.
    options = ort.SessionOptions()
    options.intra_op_num_threads = 2
    session = ort.InferenceSession(str(HERE / 'smoke_export/model.onnx'), sess_options=options, providers=['CPUExecutionProvider'])
    with torch.no_grad():
        expected_value, expected_policy = base.forward_full(batch['board'], batch['globals'])
    actual = session.run(None, {session.get_inputs()[0].name: batch['board'].numpy(),
                               session.get_inputs()[1].name: batch['globals'].numpy()})
    errors = [float(np.max(np.abs(a - b.detach().numpy()))) for a, b in zip(actual, (expected_value, expected_policy))]
    if errors[0] > 1e-5 or errors[1] > 2e-4 or actual[1].shape != (7, 8100):
        raise ValueError(f'Stripped export mismatch {errors}')
    # Genuine Q gradient test uses its original observation, no invented terminal labels.
    row = json.loads((HERE / 'runtime_root/row.json').read_text(encoding='utf-8'))
    identity = row['action_q_provenance']
    q, mask, support = action_q_labels(row, identity, config['q_min_visits'])
    board, globals_ = decode(row['features_hex'])
    aux = AuxiliaryNBT3(copy.deepcopy(base)).cuda().train()
    prediction = aux(torch.tensor(board[None], device='cuda'), torch.tensor(globals_[None], device='cuda'))['action_q']
    actions = aux.base.encode_actions(torch.tensor([row['legal_actions']], dtype=torch.long, device='cuda'))
    pred = prediction.gather(1, actions).squeeze(0)
    w = torch.tensor(np.sqrt(support) * mask, device='cuda')
    q_loss = ((pred - torch.tensor(q, device='cuda')).square() * w).sum() / w.sum()
    q_loss.backward()
    q_gradient = float(aux.action_q.query.weight.grad.abs().sum())
    if not torch.isfinite(q_loss) or q_gradient <= 0:
        raise ValueError('Real root Q failed backward')
    report = dict(passed=True, mode='pipeline smoke only; not formal model training or strength evidence',
        games=counts, actual_training_steps=4, manifest_sha256=sha(data_dir / 'manifest.json'),
        export_outputs=[dict(name=o.name, shape=o.shape) for o in session.get_outputs()],
        onnx_sha256=sha(HERE / 'smoke_export/model.onnx'), value_max_abs=errors[0], policy_max_abs=errors[1],
        actual_root_q_labels=int(mask.sum()), actual_root_q_loss=float(q_loss.detach()), q_head_gradient_l1=q_gradient,
        no_inventory_target=True, production_replaced=False)
    save_json(HERE / 'pipeline_verification.json', report)
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
