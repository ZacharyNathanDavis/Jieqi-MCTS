#!/usr/bin/env python3
"""Evaluate locked CNN checkpoints on a new ABJ batch, bootstrapping whole games."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from train_cnn_v2_candidate import (
    JieqiNet, open_dataset, load_batch, result_targets,
    target_probabilities, calibration_error,
)


def sha256(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def trajectory_hashes(path):
    # Whole recorded trajectories, including observer boards/actions/labels.
    # Hidden starting identities are absent, so this is not an exact deal audit.
    raw = np.memmap(path, dtype=np.uint8, mode='r').reshape(-1, 112)
    ply = raw[:, 107].astype(np.uint16) + (raw[:, 108].astype(np.uint16) << 8)
    # Raw layout: board90, stm1, urn12, score2, result1, flags1, ply2, move2, clock1.
    starts = np.flatnonzero(ply == 0)
    if not len(starts) or starts[0] != 0:
        raise ValueError('invalid raw game boundaries')
    ends = np.r_[starts[1:], len(raw)]
    return {hashlib.sha256(raw[a:b].tobytes()).hexdigest() for a, b in zip(starts, ends)}


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset', type=Path, required=True)
    parser.add_argument('--training-run', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        raise SystemExit('refusing to overwrite existing independent evaluation')
    args.out.mkdir(parents=True)
    torch.set_num_threads(8)
    device = torch.device('cuda')
    rows, _, _, meta = open_dataset(args.dataset)
    train_raw = next(args.training_run.glob('abj_nodes5120_games10000*.bin'))
    training_games = trajectory_hashes(train_raw)
    independent_games = trajectory_hashes(args.dataset.parent / 'records.bin')
    duplicates = training_games & independent_games
    if duplicates:
        raise ValueError(f'{len(duplicates)} exact recorded trajectories overlap training batch')
    checkpoints = {
        'result_value': args.training_run / 'training_20261113/lambda0_value/best.pt',
        'mixed_value': args.training_run / 'training_20261113/lambda07_value/best.pt',
        'joint': args.training_run / 'training_policy_retry_20261113/lambda07_policy/best.pt',
    }
    gids = np.asarray(rows['gid']).astype(np.int64)
    counts = np.bincount(gids).astype(np.float64)
    game_losses = {}
    report = {
        'protocol': 'new_seed_1000_games_no_training_or_selection_v1',
        'dataset': {key: meta[key] for key in ('games', 'records', 'nodes', 'threads', 'seed')},
        'dataset_sha256': sha256(args.dataset),
        'all_records_evaluated': len(rows), 'exact_recorded_trajectory_overlap': 0,
        'limitations': [
            'Different production seed, same ABJ teacher and selfplay distribution.',
            'Raw data omits initial hidden assignments; exact hidden deal disjointness cannot be certified.',
            'Common public openings and similar observations can occur in both batches.',
            'All checkpoints and calibration K were fixed before this batch; no retraining or selection here.',
            'Policy metrics use all 8100 actions without legal masking.',
        ], 'models': {},
    }
    for name, path in checkpoints.items():
        checkpoint = torch.load(path, map_location='cpu', weights_only=False)
        model = JieqiNet(checkpoint['channels'], checkpoint['blocks'], checkpoint['policy_dim'])
        model.load_state_dict(checkpoint['state_dict'])
        model.to(device).eval()
        pred, result, mixed = [], [], []
        ce, correct = 0.0, 0
        for start in range(0, len(rows), 256):
            ids = np.arange(start, min(start + 256, len(rows)))
            board, glob, score, outcome, action = load_batch(rows, ids, device)
            with torch.autocast('cuda', dtype=torch.float16):
                p, logits = model(board, glob)
            pred.append(p.float().cpu().numpy())
            result.append(result_targets(outcome).cpu().numpy())
            mixed.append(target_probabilities(score, outcome, checkpoint['score_scale_k'],
                                               checkpoint['target_mix']).cpu().numpy())
            if checkpoint['policy_weight']:
                ce += float(F.cross_entropy(logits.float(), action, reduction='sum'))
                correct += int((logits.argmax(1) == action).sum())
        p, y, t = map(np.concatenate, (pred, result, mixed))
        losses = (p.astype(np.float64) - y) ** 2
        game_losses[name] = np.bincount(gids, weights=losses)
        report['models'][name] = {
            'checkpoint_sha256': sha256(path), 'epoch': checkpoint['epoch'],
            'K': checkpoint['score_scale_k'], 'target_mix': checkpoint['target_mix'],
            'result_brier': float(losses.mean()),
            'mixed_mse': float(np.mean((p - t) ** 2)),
            'ece_10_bins': calibration_error(p, y),
            'policy_ce': ce / len(rows) if checkpoint['policy_weight'] else None,
            'policy_top1': correct / len(rows) if checkpoint['policy_weight'] else None,
        }
        np.savez_compressed(args.out / f'{name}_predictions.npz', p=p, y=y, gid=gids)
        print(json.dumps({name: report['models'][name]}), flush=True)
        del model
    rng = np.random.default_rng(20261118)
    weights = rng.multinomial(len(counts), np.full(len(counts), 1 / len(counts)), size=10000)
    report['paired_game_bootstrap'] = {}
    for a, b in [('mixed_value', 'result_value'), ('joint', 'mixed_value')]:
        delta = game_losses[a] - game_losses[b]
        replicates = (weights @ delta) / (weights @ counts)
        report['paired_game_bootstrap'][f'{a}_minus_{b}'] = {
            'brier_delta': float(delta.sum() / counts.sum()),
            'percentile_95_ci': np.quantile(replicates, [0.025, 0.975]).tolist(),
            'resamples': 10000, 'unit': 'whole game; record-weighted Brier',
        }
    (args.out / 'evaluation.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    print(json.dumps(report['paired_game_bootstrap']), flush=True)


if __name__ == '__main__':
    main()
