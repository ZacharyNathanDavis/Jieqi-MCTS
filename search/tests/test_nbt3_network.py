"""NBT3 shape, gradient, geometry and export contracts before random timing."""
import copy
from pathlib import Path
import sys
import unittest
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
from jieqi_nbt3_network import CONFIG, JieqiNBT3, NBT3Export, action_map, checkpoint
from network_model_factory import load_checkpoint_model, prepare_checkpoint_export


class NBT3Contracts(unittest.TestCase):
    @classmethod
    def setUpClass(cls):torch.set_num_threads(2)

    def inputs(self):
        torch.manual_seed(112626)
        board=torch.zeros(2,18,10,9)
        board[:,14]=(torch.rand(2,10,9)<.3).float()
        board[:,16]=torch.linspace(-1,1,10)[:,None]
        board[:,17]=torch.linspace(-1,1,9)[None,:]
        return board,torch.rand(2,20)

    def test_widths_parameters_gradients_and_legacy_logits(self):
        model=JieqiNBT3()
        self.assertEqual(sum(p.numel() for p in model.parameters()),2542545)
        self.assertEqual(len(model.blocks),4)
        self.assertTrue(all(len(b.attention)==3 for b in model.blocks))
        board,g=self.inputs()
        value,policy=model(board,g)
        self.assertEqual(tuple(policy.shape),(2,2550))
        ref_value,full=model.forward_full(board,g)
        torch.testing.assert_close(value,ref_value,rtol=0,atol=0)
        torch.testing.assert_close(policy,full[:,action_map()],rtol=0,atol=0)
        (value.sum()+policy[:,117].sum()).backward()
        for name,p in model.named_parameters():
            self.assertIsNotNone(p.grad,name)
            self.assertTrue(torch.isfinite(p.grad).all(),name)
            self.assertGreater(float(p.grad.abs().sum()),0,name)

    def test_checkpoint_identity_and_lowered_parity(self):
        torch.manual_seed(26)
        model=JieqiNBT3().eval()
        with torch.no_grad():
            for b in model.blocks:
                for a in b.attention:a.relation_weight.normal_(0,.2)
        blob=checkpoint(model,trained=False)
        restored=load_checkpoint_model(blob,'cpu').eval()
        board,g=self.inputs()
        with torch.no_grad():
            reference=model(board,g)
            reloaded=restored(board,g)
            native=NBT3Export(model,compact=True)(board,g)
            legacy=prepare_checkpoint_export(model)(board,g)
        for a,b,c in zip(reference,reloaded,native):
            torch.testing.assert_close(a,b,rtol=0,atol=0)
            torch.testing.assert_close(a,c,rtol=3e-5,atol=3e-5)
        # The compatibility factory now uses equivalent standard SDPA, whose
        # floating-point reduction order can differ from explicit attention.
        torch.testing.assert_close(native[1],legacy[1][:,action_map()],rtol=3e-5,atol=3e-5)
        frozen=NBT3Export(model)
        self.assertFalse(frozen.training)
        with self.assertRaises(RuntimeError):frozen.train()
        for bad in [dict(blob,blocks=6),dict(blob,model_config=dict(CONFIG,ffn_dim=384))]:
            with self.assertRaises(ValueError):load_checkpoint_model(bad,'cpu')

    def test_action_map_mirror_and_full_inverse(self):
        actions=action_map();inverse={a:i for i,a in enumerate(actions)}
        model=JieqiNBT3()
        ids=model.encode_actions(torch.tensor(actions))
        torch.testing.assert_close(ids,torch.arange(2550),rtol=0,atol=0)
        padded=torch.tensor([[actions[0],-1],[actions[1],0]])
        mask=torch.tensor([[True,False],[True,False]])
        torch.testing.assert_close(model.encode_actions(padded,mask),torch.tensor([[0,0],[1,0]]))
        with self.assertRaises(ValueError):model.encode_actions(torch.tensor([0]))
        with self.assertRaises(ValueError):model.encode_actions(torch.tensor([8100]))
        for a in actions:
            s,t=divmod(a,90)
            reflect=lambda x:(x//9)*9+8-x%9
            self.assertIn(reflect(s)*90+reflect(t),inverse)
        self.assertNotIn(0,inverse)

    def test_split_half_export_preserves_nonzero_weights_and_source(self):
        torch.manual_seed(112627)
        model=JieqiNBT3().eval()
        with torch.no_grad():
            for b in model.blocks:
                for a in b.attention:
                    a.relation_weight.normal_(0,.2)
                    a.norm.weight.uniform_(.7,1.3)
        saved={k:v.clone() for k,v in model.state_dict().items()}
        board,g=self.inputs()
        original=NBT3Export(model,compact=False)
        candidate=NBT3Export(model,compact=False,split_half_rope=True)
        with torch.no_grad():
            for a,b in zip(original(board,g),candidate(board,g)):
                torch.testing.assert_close(a,b,rtol=3e-5,atol=3e-5)
            # A second, different input checks that frozen tables do not freeze
            # observer-dependent relationships or the actual network input.
            board=board.flip(-1).contiguous()
            for a,b in zip(original(board,g*.5),candidate(board,g*.5)):
                torch.testing.assert_close(a,b,rtol=3e-5,atol=3e-5)
        for k,v in model.state_dict().items():
            torch.testing.assert_close(v,saved[k],rtol=0,atol=0)
        self.assertFalse(candidate.training)
        self.assertTrue(all(not p.requires_grad for p in candidate.parameters()))
        with self.assertRaises(RuntimeError):candidate.train()

    def test_sdpa_lowering_retains_public_bias_and_source(self):
        torch.manual_seed(112628)
        model=JieqiNBT3().eval()
        with torch.no_grad():
            for b in model.blocks:
                for a in b.attention:a.relation_weight.normal_(0,.2)
        board,g=self.inputs()
        with torch.no_grad():
            for a,b in zip(NBT3Export(model,compact=False)(board,g),
                           NBT3Export(model,compact=False,sdpa_attention=True)(board,g)):
                torch.testing.assert_close(a,b,rtol=3e-5,atol=3e-5)
        with self.assertRaises(ValueError):
            NBT3Export(model,split_half_rope=True,sdpa_attention=True)

    def test_ffn_lowerings_preserve_source_and_nontrivial_norms(self):
        torch.manual_seed(112629)
        model=JieqiNBT3().eval()
        with torch.no_grad():
            for b in model.blocks:
                for a in b.attention:a.relation_weight.normal_(0,.2)
                for f in b.ffn:f.norm.weight.uniform_(.7,1.3)
        source={k:v.clone() for k,v in model.state_dict().items()}
        board,g=self.inputs()
        with torch.no_grad():
            reference=NBT3Export(model,compact=False,sdpa_attention=True)(board,g)
            for layout in ['separate','interleaved']:
                export=NBT3Export(model,compact=False,sdpa_attention=True,ffn_layout=layout)
                for a,b in zip(reference,export(board,g)):
                    torch.testing.assert_close(a,b,rtol=3e-5,atol=3e-5)
                with self.assertRaises(RuntimeError):export.train()
        for k,v in model.state_dict().items():torch.testing.assert_close(v,source[k],rtol=0,atol=0)
        with self.assertRaises(ValueError):NBT3Export(model,ffn_layout='unknown')


if __name__=='__main__':unittest.main(verbosity=2)
