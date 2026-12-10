"""Real-label CPU loss, cursor, optimizer resume and portable-package checks."""
import copy
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
import train as trainer
from data import Catalog, Games, TeacherDataset, sha, game_loader, groups
from losses import WEIGHTS, denominators, numerators, objective
from train_model import initialize
import numpy as np
import torch
import zstandard
from training import extended_teacher_loss
from root_label_sources import HEADER as HEADER_V4


def call(command):
    result = subprocess.run(command, capture_output=True, text=True, encoding='utf-8', errors='replace')
    if result.returncode:
        raise RuntimeError('Command failed: ' + str(command) + '\n' + result.stdout[-5000:] + result.stderr[-5000:])
    return result.stdout


def main():
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument('--data', default=str(ROOT / 'maintenance/20261205_abj_train_only/checks/1796401116581693600/training_instance/index.json'))
    args = p.parse_args()
    torch.set_num_threads(4)
    target = HERE / 'checks' / str(time.time_ns()); target.mkdir(parents=True)
    catalog = Catalog(args.data)
    protected = {str(catalog.index): sha(catalog.index), str(ROOT / 'BASELINE.json'): sha(ROOT / 'BASELINE.json')}
    fixture = target / 'fixture'; fixture.mkdir()
    manifests = []
    for split in ('train', 'validation'):
        game = next(g for g in catalog.games if g['split'] == split)
        ds = TeacherDataset(game['path']); rows = ds.game(0)
        # Preserve actual row contents, V4 targets and masks. Only select rows
        # for a small independent training regression fixture.
        ids = np.linspace(0, len(rows) - 1, 8, dtype=int).tolist()
        selected = [copy.deepcopy(rows[i]) for i in ids]
        from make_dataset import load_lines
        header = load_lines(ds.entries[0]['path'])[0]
        header = dict(header, schema=HEADER_V4)
        payload = '\n'.join(json.dumps(r, separators=(',', ':')) for r in [header, *selected]) + '\n'
        folder = fixture / split; folder.mkdir()
        sample = folder / 'training.jsonl.zst'; sample.write_bytes(zstandard.ZstdCompressor().compress(payload.encode()))
        m = copy.deepcopy(json.loads(Path(game['path']).read_text(encoding='utf-8')))
        e = m['entries'][0]; e.update(path=sample.name, sha256=sha(sample), rows=len(selected)); e.pop('root_overlay', None)
        m['schema'] = 'abj_teacher_dataset_tactics_v4'
        trainer.save_json(folder / 'manifest.json', m)
        manifests.append(dict(path=f'{split}/manifest.json', sha256=sha(folder / 'manifest.json')))
        protected[game['path']] = sha(game['path']); protected[ds.entries[0]['path']] = sha(ds.entries[0]['path'])
        ds.game.cache_clear()
    index = fixture / 'index.json'
    trainer.save_json(index, dict(schema='abj_teacher_dataset_index_v4', complete=True, manifests=manifests))
    small = Catalog(index)
    batch = TeacherDataset(index).batch(range(16), mirror=True, seed=123)
    torch.manual_seed(9)
    shapes = dict(value=(16,), policy=(16,2550), wdl=(16,3), short_value=(16,2), value_error=(16,2),
        action_q=(16,2550), soft_policy=(16,2550), future_board=(16,2,17,90), moves_left=(16,),
        reveal_probe_value=(16,2550,6), search_correction=(16,2), see_exchange=(16,2550), dark_threat_loss=(16,90))
    outputs = {k: torch.randn(shape, requires_grad=True) for k, shape in shapes.items()}
    original, original_losses, _ = extended_teacher_loss(outputs, batch)
    den = denominators(batch); num = numerators(outputs, batch); actual = objective(num, den)
    max_error = max(abs(float(original_losses[k].detach()) - float((num[k]/den[k].clamp_min(1e-12)).detach())) for k in WEIGHTS)
    torch.testing.assert_close(original, actual, rtol=2e-6, atol=2e-6)
    for k in WEIGHTS:
        torch.testing.assert_close(original_losses[k], num[k]/den[k].clamp_min(1e-12), rtol=2e-6, atol=2e-6)
    original.backward(); reference_grads = {k: v.grad.clone() for k,v in outputs.items()}
    for v in outputs.values():
        v.grad = None
    split_loss = 0
    for lo,hi in [(0,3),(3,11),(11,16)]:
        part = {k: v[lo:hi] for k,v in batch.items()}; o = {k: v[lo:hi] for k,v in outputs.items()}
        split_loss = split_loss + objective(numerators(o, part), den)
    split_loss.backward()
    torch.testing.assert_close(actual, split_loss, rtol=2e-6, atol=2e-6)
    for k,v in outputs.items():
        torch.testing.assert_close(v.grad, reference_grads[k], rtol=5e-6, atol=2e-6)
    # Workers produce exactly the same row permutation/mirror tensors.
    games = small.ordered('train', 0, 20261205); cursor = dict(game=0,row=0)
    direct = list(game_loader(games, cursor, 'train', 0, 20261205, 0))
    parallel = list(game_loader(games, cursor, 'train', 0, 20261205, 2))
    for a,b in zip(direct,parallel):
        for key in a['tensors']:
            assert torch.equal(a['tensors'][key],b['tensors'][key]), key
    # Save/recreate a mid-game cursor with prefetched data discarded.
    full_groups = list(groups(direct, cursor, 3)); resume_cursor = full_groups[0][1]
    resumed = list(groups(game_loader(games, resume_cursor, 'train', 0, 20261205, 0), resume_cursor, 3))
    assert len(resumed) == len(full_groups)-1
    for (a,ac),(b,bc) in zip(full_groups[1:],resumed):
        assert ac == bc
        for pa,pb in zip(a,b):
            for key in pa:
                assert torch.equal(pa[key],pb[key]), key
    initial = ROOT / 'maintenance/20261128_epoch06_sp01_download/downloads/abj_epoch06_sp_epoch01.pt'
    common = [sys.executable, '-u', str(HERE/'train.py'), '--data', str(index), '--init', str(initial),
        '--device','cpu','--cpu-threads','4','--loader-workers','0','--epochs','2','--batch','4','--microbatch','2', '--warmup-steps','1']
    full = target/'full'; resumed_out = target/'resumed'
    call([*common,'--out',str(full)])
    call([*common,'--out',str(resumed_out),'--max-steps','1'])
    first = torch.load(resumed_out/'latest.pt', map_location='cpu',weights_only=False)
    assert first['step']==1 and first['cursor']==dict(game=0,row=4)
    call([*common,'--out',str(resumed_out)])
    one = torch.load(full/'latest.pt',map_location='cpu',weights_only=False)
    two = torch.load(resumed_out/'latest.pt',map_location='cpu',weights_only=False)
    assert one['step']==two['step']==4 and one['epoch']==two['epoch']==2
    for key in one['state_dict']:
        torch.testing.assert_close(one['state_dict'][key],two['state_dict'][key],rtol=0,atol=0)
    assert one['history']==two['history']
    from expanded_model import load
    inferred = load(torch.load(full/'network_best.pt',map_location='cpu',weights_only=False)).eval()
    net = initialize(initial).eval(); net.load_state_dict(one['state_dict'],strict=True)
    with torch.no_grad():
        x = batch['board'][:2]; g = batch['globals'][:2]
        final = load(torch.load(full/'network_epoch02.pt',map_location='cpu',weights_only=False)).eval()
        expected = net(x,g); pv = final(x,g)
        torch.testing.assert_close(pv[0],expected['value'],rtol=0,atol=0)
        torch.testing.assert_close(pv[1],expected['policy'],rtol=0,atol=0)
    # Full optimizer state can restart after interruption at the train/val boundary.
    boundary = target/'boundary'
    call([*common,'--out',str(boundary),'--test-interrupt-during-validation'])
    before = torch.load(boundary/'latest.pt',map_location='cpu',weights_only=False)
    assert before['step']==2 and before['cursor']==dict(game=1,row=0)
    call([*common,'--out',str(boundary)])
    after = torch.load(boundary/'latest.pt',map_location='cpu',weights_only=False)
    for key in one['state_dict']:
        torch.testing.assert_close(one['state_dict'][key],after['state_dict'][key],rtol=0,atol=0)
    # Corruption must be rejected before a sample participates in optimization.
    sample = fixture/'train/training.jsonl.zst'; original_bytes = sample.read_bytes()
    sample.write_bytes(original_bytes+b'corrupt')
    try:
        Games(small.ordered('train',0,20261205),0,'train',0,20261205)[0]
    except ValueError:
        rejected = True
    else:
        raise AssertionError('Corrupt samples accepted')
    sample.write_bytes(original_bytes)
    assert all(sha(path)==h for path,h in protected.items())
    report = dict(status='PASS', checks=str(target), all_16_loss_terms_match=True, max_loss_error=max_error,
        microbatch_loss_and_gradients_match=True, multiprocessing_rows_and_mirrors_identical=True,
        exact_midgame_cursor=True, two_epoch_full_vs_resume_weights_bitwise_identical=True,
        validation_boundary_resume_weights_bitwise_identical=True, inference_checkpoint_PV_identical=True,
        corrupted_sample_rejected=rejected, protected_original_files=len(protected),
        local_device='CPU', local_GPU_training_tested=False, cloud_training_started=False)
    trainer.save_json(HERE/'validation.json',report)
    print(json.dumps(report,ensure_ascii=False,indent=2))


if __name__ == '__main__':
    main()
