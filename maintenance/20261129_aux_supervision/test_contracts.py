"""CPU semantic tests and actual-weight GPU forward/backward preflight."""
import copy
import hashlib
import json
from pathlib import Path
import sys
import time
import unittest
import tempfile

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'search/tools'), str(HERE)]
from data import (decode, public_cells, short_targets, mirror_actions, action_q_labels,
                  read_game, sha, FULL_TO_COMPACT, split_for_seed, GameDataset)
from model import AuxiliaryNBT3, supervised_loss
from network_model_factory import load_checkpoint_model
from produce_graph_selfplay import action_q_record, action_id

CONFIG = json.loads((HERE / 'config.json').read_text(encoding='utf-8'))
FIXTURE = ROOT / 'maintenance/20261127_mistboard_rules/release_game/game_000000.jsonl.gz'


def batch_fixture(device='cpu', count=2):
    _, rows = read_game(FIXTURE)
    lengths = [len(r['legal_actions']) for r in rows[:count]]
    width = max(lengths)
    batch = dict(board=[], globals=[], compact_actions=[], counts=[], outcome=[],
        short_value=[], future_board=[], future_mask=[], moves_left=[], q=[], q_mask=[], q_support=[])
    targets = short_targets(rows, CONFIG['short_lambdas'])
    for t, row in enumerate(rows[:count]):
        board, g = decode(row['features_hex'])
        actions = np.array(row['legal_actions'], 'i8')
        n = len(actions)
        batch['board'].append(board)
        batch['globals'].append(g)
        batch['compact_actions'].append(np.pad(FULL_TO_COMPACT[actions], (0, width - n)))
        batch['counts'].append(np.pad(np.array(row['visit_counts'], 'f4'), (0, width - n)))
        batch['outcome'].append(np.int64(row['outcome']))
        batch['short_value'].append(targets[t])
        batch['future_board'].append(np.stack([public_cells(decode(rows[t+h]['features_hex'])[0],
            rows[t+h]['side'] != row['side']) for h in CONFIG['future_plies']]))
        batch['future_mask'].append(np.ones(2, 'f4'))
        batch['moves_left'].append(np.float32(np.log1p(len(rows) - t)))
        for key, dtype in [('q', 'f4'), ('q_support', 'f4'), ('q_mask', bool)]:
            batch[key].append(np.zeros(width, dtype=dtype))
    batch = {k: torch.tensor(np.asarray(v), device=device) for k, v in batch.items()}
    batch['legal_mask'] = torch.arange(width, device=device)[None] < torch.tensor(lengths, device=device)[:, None]
    batch['weight'] = torch.ones(count, device=device)
    return batch


class Contracts(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        torch.manual_seed(20261129)
        cls.state = torch.load(ROOT / CONFIG['parent_checkpoint'], map_location='cpu', weights_only=False)
        cls.base = load_checkpoint_model(cls.state, 'cpu').eval()

    def test_identity(self):
        self.assertEqual(sha(ROOT / CONFIG['parent_checkpoint']),
            '5d05aa1ea16ef153194daabd76d004e23c9be0a444bd9c28b1848e28535a2ee9')
        self.assertEqual(sum(p.numel() for p in self.base.parameters()), 2542545)

    def test_base_outputs_exact(self):
        aux = AuxiliaryNBT3(copy.deepcopy(self.base)).eval()
        batch = batch_fixture()
        with torch.no_grad():
            value, policy = self.base(batch['board'], batch['globals'])
            out = aux(batch['board'], batch['globals'])
        self.assertTrue(torch.equal(value, out['value']))
        self.assertTrue(torch.equal(policy, out['policy']))
        self.assertEqual(set(out), {'value', 'policy', 'wdl', 'short_value', 'soft_policy',
            'action_q', 'value_error', 'future_board', 'moves_left'})
        stripped = load_checkpoint_model(aux.base_checkpoint(), 'cpu').eval()
        self.assertEqual(set(stripped.state_dict()), set(self.base.state_dict()))
        self.assertFalse(any('inventory' in n or 'hidden' in n for n, _ in aux.named_parameters()))

    def test_same_actor_td_and_terminal_tail(self):
        rows = [dict(outcome=2 if i % 2 == 0 else 0, root_value=v)
                for i, v in enumerate([-.2, .9, .6, -.8, -.4])]
        td = short_targets(rows, [.5, .875])
        self.assertAlmostEqual(td[0, 0], .5 * .8 + .5 * (.5 * .3 + .5 * 1), places=6)
        rows[1]['root_value'] = -.95
        rows[3]['root_value'] = .95
        np.testing.assert_array_equal(td[::2], short_targets(rows, [.5, .875])[::2])
        np.testing.assert_array_equal(td[-1], [1, 1])
        np.testing.assert_array_equal(td[-2], [0, 0])

    def test_public_board_actor_transform(self):
        board = np.zeros((18, 10, 9), 'f4')
        board[0, 0, 1] = 1
        board[15, 3, 4] = 1
        cells = public_cells(board, True).reshape(10, 9)
        self.assertEqual(cells[9, 1], 8)
        self.assertEqual(cells[6, 4], 15)
        self.assertEqual(np.count_nonzero(cells), 2)
        # Coordinates/globals never become public target classes.
        board[16:] = 1
        np.testing.assert_array_equal(cells.reshape(90), public_cells(board, True))

    def test_mirror_actions_all_geometry(self):
        actions = np.flatnonzero(FULL_TO_COMPACT >= 0)
        np.testing.assert_array_equal(actions, mirror_actions(mirror_actions(actions)))
        self.assertTrue((FULL_TO_COMPACT[mirror_actions(actions)] >= 0).all())

    def test_split_depends_only_on_deal(self):
        self.assertEqual(split_for_seed(640115), split_for_seed('640115'))
        self.assertEqual({split_for_seed(i) for i in range(100)}, {'train', 'validation'})

    def test_config_valid_and_invalid(self):
        from train import validate_config
        validate_config(CONFIG)
        bad = copy.deepcopy(CONFIG)
        bad['future_plies'] = [1]
        with self.assertRaises(ValueError):
            validate_config(bad)
        bad = copy.deepcopy(CONFIG)
        bad['short_lambdas'] = [float('nan'), .5]
        with self.assertRaises(ValueError):
            validate_config(bad)

    def test_q_collection_provenance_and_filter(self):
        identity = dict(model_sha256='model', engine_sha256='engine', rulespec_sha256='rules')
        legal = [action_id(m, 0) for m in ['a0a1', 'b0b1', 'c0c1']]
        text = ['rootstat move=a0a1 visits=100 mean=0.4 stddev=0 score=0.4',
                'rootstat move=b0b1 visits=2 mean=-0.2 stddev=0 score=-0.2']
        features = '00' * 260
        labels = action_q_record(text, legal, 0, features, 102, 234, identity)
        row = dict(legal_actions=legal, visit_counts=[100, 2, 0], features_hex=features,
            simulations=102, search_seed=234, **labels)
        q, mask, support = action_q_labels(row, identity, 16)
        np.testing.assert_array_equal(mask, [True, False, False])
        self.assertAlmostEqual(q[0], .4)
        self.assertEqual(support[0], 100)
        bad = copy.deepcopy(row)
        bad['action_q_provenance']['model_sha256'] = 'wrong'
        with self.assertRaises(ValueError):
            action_q_labels(bad, identity, 16)
        bad = copy.deepcopy(row)
        bad['action_q_provenance']['graph_transposition_stop'] = True
        with self.assertRaises(ValueError):
            action_q_labels(bad, identity, 16)
        bad = copy.deepcopy(row)
        bad['features_hex'] = '01' * 260
        with self.assertRaises(ValueError):
            action_q_labels(bad, identity, 16)

    def test_legacy_q_mask_and_all_gradients(self):
        aux = AuxiliaryNBT3(copy.deepcopy(self.base)).train()
        batch = batch_fixture()
        out = aux(batch['board'], batch['globals'])
        total, losses, metrics = supervised_loss(out, batch, CONFIG)
        self.assertEqual(metrics['q_labeled_actions'], 0)
        self.assertEqual(float(losses['action_q']), 0)
        self.assertEqual(float(losses['q_pair']), 0)
        total.backward()
        self.assertEqual(float(aux.action_q.query.weight.grad.abs().sum()), 0)
        for head in ('wdl', 'short', 'error', 'moves_left', 'future', 'soft_policy'):
            self.assertGreater(sum(float(p.grad.abs().sum()) for p in getattr(aux, head).parameters()), 0)
        self.assertGreater(float(aux.base.stem.weight.grad.abs().sum()), 0)

    def test_head_calibration_freezes_all_original_tensors(self):
        aux = AuxiliaryNBT3(copy.deepcopy(self.base)).train()
        parameters = aux.freeze_for_head_calibration()
        before = {name: value.clone() for name, value in aux.base.state_dict().items()}
        q_before = {name: value.clone() for name, value in aux.action_q.state_dict().items()}
        optimizer = torch.optim.AdamW(parameters, lr=.001)
        batch = batch_fixture()
        prediction = aux(batch['board'], batch['globals'])
        with torch.no_grad():
            initial_aux = aux.wdl.weight.clone()
        loss, _, _ = supervised_loss(prediction, batch, CONFIG)
        loss.backward()
        self.assertTrue(all(p.grad is None for p in aux.base.parameters()))
        self.assertTrue(all(p.grad is None for p in aux.action_q.parameters()))
        optimizer.step()
        for name, value in aux.base.state_dict().items():
            self.assertTrue(torch.equal(value, before[name]))
        for name, value in aux.action_q.state_dict().items():
            self.assertTrue(torch.equal(value, q_before[name]))
        self.assertFalse(torch.equal(initial_aux, aux.wdl.weight))

    def test_q_pair_and_padding_gradient(self):
        aux = AuxiliaryNBT3(copy.deepcopy(self.base)).train()
        batch = batch_fixture()
        batch['q_mask'][:, :2] = True
        batch['q_support'][:, :2] = 100
        batch['q'][:, 0], batch['q'][:, 1] = .5, -.5
        out = aux(batch['board'], batch['globals'])
        total, losses, metrics = supervised_loss(out, batch, CONFIG)
        self.assertEqual(metrics['q_pairs'], 2)
        (losses['action_q'] + losses['q_pair']).backward()
        self.assertGreater(float(aux.action_q.query.weight.grad.abs().sum()), 0)
        self.assertTrue(torch.isfinite(total))
        # Predictions on padding and impossible actions cannot affect CE or Q.
        fake = {k: v.detach().clone() for k, v in out.items()}
        used = torch.zeros_like(fake['policy'], dtype=torch.bool)
        used.scatter_(1, batch['compact_actions'], batch['legal_mask'])
        for name in ('policy', 'soft_policy', 'action_q'):
            fake[name][~used] = 1e5
        t2, _, _ = supervised_loss(fake, batch, CONFIG)
        torch.testing.assert_close(total.detach(), t2)

    def test_missing_future_has_zero_gradient(self):
        aux = AuxiliaryNBT3(copy.deepcopy(self.base)).train()
        batch = batch_fixture()
        batch['future_mask'].zero_()
        _, losses, _ = supervised_loss(aux(batch['board'], batch['globals']), batch, CONFIG)
        self.assertEqual(float(losses['future_board']), 0)
        losses['future_board'].backward()
        self.assertEqual(float(aux.future.weight.grad.abs().sum()), 0)

    def test_dataset_future_masks_mirror_and_split_guards(self):
        # Synthetic two-ply games isolate target semantics, not playing strength.
        import gzip
        with tempfile.TemporaryDirectory() as temp:
            directory = Path(temp)
            entries = []
            seeds = [next(i for i in range(100) if split_for_seed(i) == split)
                     for split in ('train', 'validation')]
            for seed in seeds:
                pieces = np.zeros((16, 10, 9), dtype='u1')
                pieces[0, 1, 2] = 1
                raw = np.packbits(pieces.flatten(), bitorder='little').tobytes() + np.zeros(20, '<f4').tobytes()
                rows = [dict(gid=seed, seed=seed, search_seed=seed+100, side=t%2, ply=t,
                    outcome=2 if t == 0 else 0, root_value=.2, features_hex=raw.hex(),
                    legal_actions=[action_id('a0a1', t%2)], visit_counts=[32], chosen_action=action_id('a0a1', t%2),
                    root_visit_total=32, simulations=32) for t in range(2)]
                path = directory / f'{seed}.jsonl.gz'
                with gzip.open(path, 'wt', encoding='utf-8') as f:
                    f.write(json.dumps(dict(type='game', seed=seed, gid=seed, search_seed=seed+100,
                        plies=2, result=1, moves=['a0a1', 'a0a1'])) + '\n')
                    for row in rows:
                        f.write(json.dumps(row) + '\n')
                entries.append(dict(path=str(path), sha256=sha(path), seed=str(seed), plies=2,
                    split=split_for_seed(seed), generation=0, rulespec_sha256='rule'))
            manifest = dict(schema='nbt3_aux_game_manifest_v1', entries=entries,
                            validation_fraction=.1, rulespec_sha256='rule')
            path = directory / 'manifest.json'
            path.write_text(json.dumps(manifest), encoding='utf-8')
            cfg = copy.deepcopy(CONFIG)
            cfg['future_plies'] = [1, 12]
            dataset = GameDataset(path, cfg)
            sample = dataset.sample(0)
            np.testing.assert_array_equal(sample['future_mask'], [1, 0])
            cells = sample['future_board'][0].reshape(10, 9)
            self.assertEqual(cells[8, 2], 8)
            mirrored = dataset.sample(0, True)
            np.testing.assert_array_equal(mirrored['future_board'].reshape(2, 10, 9),
                                         sample['future_board'].reshape(2, 10, 9)[:, :, ::-1])
            np.testing.assert_array_equal(dataset.sample(1)['future_mask'], [0, 0])
            # Extra private/truth fields are not read by any target constructor.
            dataset.game(0)[0][0]['hidden_world'] = {'secret': 'R'}
            after = dataset.sample(0)
            for k in sample:
                np.testing.assert_array_equal(sample[k], after[k])
            manifest['entries'][1]['seed'] = manifest['entries'][0]['seed']
            path.write_text(json.dumps(manifest), encoding='utf-8')
            with self.assertRaises(ValueError):
                GameDataset(path, cfg)


def gpu_preflight():
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA unavailable; preflight cannot fall back')
    torch.set_num_threads(2)
    torch.manual_seed(CONFIG['seed'])
    state = torch.load(ROOT / CONFIG['parent_checkpoint'], map_location='cpu', weights_only=False)
    model = AuxiliaryNBT3(load_checkpoint_model(state, 'cuda')).cuda().train()
    parent = copy.deepcopy(model.base).eval().requires_grad_(False)
    optimizer = torch.optim.AdamW(model.parameters(), lr=CONFIG['learning_rate'])
    report = dict(gpu=torch.cuda.get_device_name(0), torch=torch.__version__,
        parent_sha256=sha(ROOT / CONFIG['parent_checkpoint']), batches=[])
    for size in [2, 8, 32]:
        source = batch_fixture('cuda', 2)
        batch = {k: v.repeat((size // 2,) + (1,) * (v.ndim - 1)) for k, v in source.items()}
        batch['q_mask'][:, :2] = True
        batch['q_support'][:, :2] = 100
        batch['q'][:, 0], batch['q'][:, 1] = .5, -.5
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()
        started = time.perf_counter()
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast('cuda', dtype=torch.bfloat16):
            out = model(batch['board'], batch['globals'])
            with torch.no_grad():
                pv = parent(batch['board'], batch['globals'])
        loss, components, coverage = supervised_loss(out, batch, CONFIG, pv)
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1, error_if_nonfinite=True)
        optimizer.step()
        torch.cuda.synchronize()
        report['batches'].append(dict(size=size, loss=float(loss.detach()), gradient_norm=float(norm),
            seconds=time.perf_counter()-started, peak_allocated_mib=torch.cuda.max_memory_allocated()/2**20,
            coverage=coverage, losses={k: float(v.detach()) for k, v in components.items()},
            q_labels='synthetic gradient fixture, not teacher strength evidence'))
    report['passed'] = True
    report['training_started'] = False
    (HERE / 'gpu_preflight.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    if '--gpu' in sys.argv:
        gpu_preflight()
    else:
        unittest.main()
