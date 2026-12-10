"""Independent geometry, attention, gradient and checkpoint contracts."""
import copy
from pathlib import Path
import sys
import unittest

import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'tools'))
from jieqi_nbt_transformer import (CONFIG, ARCHITECTURE, JieqiNBTTransformer, PublicRelations,
                                   LearnedRoPE2D, SpatialRMSNorm, checkpoint)
from network_model_factory import architecture_metadata, load_checkpoint_model


class NBTContracts(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def test_public_geometry_matches_scalar_oracle_for_every_pair(self):
        generator = torch.Generator().manual_seed(8)
        board = torch.zeros(2, 18, 10, 9)
        board[:, 14] = (torch.rand((2, 10, 9), generator=generator) < .3).float()
        actual = PublicRelations()(board)
        for batch in range(2):
            occupied = board[batch, 14].tolist()
            for source in range(90):
                y, x = divmod(source, 9)
                for target in range(90):
                    v, u = divmod(target, 9)
                    expected = [float(y == v and x != u), float(x == u and y != v), 0., 0., 0., 0., 0.]
                    if source != target and (y == v or x == u):
                        middle = ([(y, c) for c in range(min(x, u) + 1, max(x, u))] if y == v else
                                  [(r, x) for r in range(min(y, v) + 1, max(y, v))])
                        count = sum(occupied[r][c] for r, c in middle)
                        expected[2 + min(int(count), 2)] = 1.
                    dy, dx = v - y, u - x
                    if (abs(dy), abs(dx)) in ((2, 1), (1, 2)):
                        leg_y = y + (dy // abs(dy) if abs(dy) == 2 else 0)
                        leg_x = x + (dx // abs(dx) if abs(dx) == 2 else 0)
                        expected[5] = occupied[leg_y][leg_x]
                    if abs(dy) == abs(dx) == 2:
                        expected[6] = occupied[y + dy // 2][x + dx // 2]
                    self.assertEqual(actual[batch, source, target].tolist(), expected)

    def test_occupancy_identity_reflection_and_no_history_cache(self):
        board = torch.zeros(2, 18, 10, 9)
        board[0, 14, 3, 5] = board[0, 2, 7, 4] = 1.
        board[1, 15, 5, 1] = 1.
        rel = PublicRelations()
        before = rel(board)
        permuted = board.clone()
        permuted[0, 14, 3, 5] = 0.
        permuted[0, 7, 3, 5] = 1.
        permuted[:, 16:] = torch.randn_like(permuted[:, 16:])
        torch.testing.assert_close(before, rel(permuted), rtol=0, atol=0)
        ids = torch.arange(90).reshape(10, 9).flip(-1).flatten()
        torch.testing.assert_close(before, rel(board.flip(-1))[:, ids][:, :, ids], rtol=0, atol=0)
        rel(torch.zeros_like(board))
        torch.testing.assert_close(before, rel(board), rtol=0, atol=0)

    def test_rope_dot_product_invariant_under_translation(self):
        torch.manual_seed(4)
        rope = LearnedRoPE2D()
        q, k = torch.randn(2, 4, 90, 32), torch.randn(2, 4, 90, 32)
        a, b = rope(q, k)
        expected = a @ b.transpose(-2, -1)
        with torch.no_grad():
            rope.coords.add_(torch.tensor([2., -3.]))
        a, b = rope(q, k)
        torch.testing.assert_close(a @ b.transpose(-2, -1), expected, rtol=3e-5, atol=3e-5)
        self.assertTrue((rope.frequencies[..., 0] != 0).all() and (rope.frequencies[..., 1] != 0).all())

    def test_all_trunk_layers_get_finite_nonzero_initial_gradients(self):
        torch.manual_seed(5)
        model = JieqiNBTTransformer().train()
        board, glob = torch.randn(2, 18, 10, 9), torch.randn(2, 20)
        value, logits = model(board, glob)
        (value.sum() + logits[:, 123].sum()).backward()
        for name, parameter in model.named_parameters():
            self.assertIsNotNone(parameter.grad, name)
            self.assertTrue(torch.isfinite(parameter.grad).all(), name)
            self.assertGreater(float(parameter.grad.abs().sum()), 0., name)
        self.assertFalse(any(isinstance(m, nn.modules.batchnorm._BatchNorm) for m in model.modules()))

    def test_explicit_export_attention_matches_sdpa_with_nonzero_relation(self):
        torch.manual_seed(9)
        model = JieqiNBTTransformer().eval()
        for outer in model.blocks:
            for attention in outer.attention:
                with torch.no_grad():attention.relation_weight.normal_(0, .2)
        board, glob = torch.randn(2, 18, 10, 9), torch.randn(2, 20)
        with torch.no_grad():
            expected = model(board, glob)
            for outer in model.blocks:
                for attention in outer.attention:attention.export_attention = True
            actual = model(board, glob)
            # Batch membership and train/eval mode must not change predictions.
            solo = model(board[:1], glob[:1])
            model.train();training = model(board, glob)
        for a, b, c, d in zip(expected, actual, solo, training):
            torch.testing.assert_close(a, b, atol=2e-5, rtol=2e-5)
            torch.testing.assert_close(b[:1], c, atol=2e-5, rtol=2e-5)
            torch.testing.assert_close(b, d, atol=0, rtol=0)

    def test_relation_bias_is_soft_bounded_and_can_select_public_blockers(self):
        model = JieqiNBTTransformer()
        attention = model.blocks[0].attention[0]
        with torch.no_grad():attention.relation_weight[0, 3] = 2.
        board = torch.zeros(2, 18, 10, 9);board[1, 14, 4, 4] = 1.
        bias = attention.relation_bias(model.relations(board))
        self.assertTrue(torch.isfinite(bias).all())
        self.assertLessEqual(float(bias.detach().abs().max()), CONFIG['relation_bound'])
        self.assertGreater(float(bias[1, 0, 36, 44].detach()), float(bias[0, 0, 36, 44].detach()))

    def test_factory_roundtrip_and_malformed_identity_rejected(self):
        model = JieqiNBTTransformer().eval()
        data = checkpoint(model, trained=False)
        restored = load_checkpoint_model(data, 'cpu').eval()
        self.assertEqual(architecture_metadata(data)['architecture'], ARCHITECTURE)
        for name, value in model.state_dict().items():
            torch.testing.assert_close(value, restored.state_dict()[name], rtol=0, atol=0)
        for bad in ({**data, 'channels': 128}, {**data, 'architecture': 'unknown'},
                    {**data, 'model_config': {**CONFIG, 'head_dim': 64}}):
            with self.assertRaises(ValueError):load_checkpoint_model(bad, 'cpu')
        bad = {**data, 'state_dict': dict(data['state_dict'])}
        del bad['state_dict']['blocks.0.attention.0.qkv.weight']
        with self.assertRaises(RuntimeError):load_checkpoint_model(bad, 'cpu')
        metadata = architecture_metadata(data);metadata['model_config']['blocks'] = 1
        self.assertEqual(data['model_config']['blocks'], 6)

    def test_spatial_norm_has_one_scale_per_sample(self):
        x = torch.randn(2, 90, 256)
        n = SpatialRMSNorm(256)
        y = n(x)
        torch.testing.assert_close(y.square().mean((1, 2)), torch.ones(2), atol=2e-6, rtol=2e-6)


if __name__ == '__main__':unittest.main(verbosity=2)
