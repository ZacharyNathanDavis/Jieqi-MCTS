"""Exhaustive binary LUT oracle and complete-network lowering equivalence."""
from pathlib import Path
import sys,unittest
import torch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
from jieqi_nbt_transformer import JieqiNBTTransformer, LearnedRoPE2D
from nbt_inference_export import FrozenNBTExport, FrozenAttention, PackedPublicRelations, relation_table

class InferenceExportTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):torch.set_num_threads(2)

    def test_all_128_relation_patterns_at_nonzero_weights(self):
        model=JieqiNBTTransformer()
        codes=torch.arange(128)
        bits=((codes[:,None]>>torch.arange(7))&1).float()
        for block in model.blocks:
            for attention in block.attention:
                with torch.no_grad():attention.relation_weight.normal_(0,.4)
                expected=attention.relation_bias(bits.reshape(1,1,128,7)).squeeze(0).squeeze(1).t()
                torch.testing.assert_close(relation_table(attention),expected,atol=1e-7,rtol=1e-6)

    def test_full_output_and_rope_match_for_changed_binary_boards(self):
        torch.manual_seed(20261123)
        model=JieqiNBTTransformer().eval()
        for block in model.blocks:
            for attention in block.attention:
                attention.export_attention=True
                with torch.no_grad():attention.relation_weight.normal_(0,.15)
        board=torch.zeros(3,18,10,9)
        occupied=torch.rand(3,10,9)<.35
        kinds=torch.randint(0,16,(3,10,9))
        for plane in range(16):board[:,plane]=(occupied&(kinds==plane)).float()
        board[:,16:]=torch.randn(3,2,10,9)
        glob=torch.randn(3,20)
        with torch.no_grad():
            a=model(board,glob)
            for packed,flatten in ((False,False),(True,False),(True,True)):
                frozen=FrozenNBTExport(model,packed=packed,flatten_token_gemms=flatten)
                b=frozen(board,glob)
                for x,y in zip(a,b):torch.testing.assert_close(x,y,atol=3e-6,rtol=3e-5)
            q,k=torch.randn(3,4,90,32),torch.randn(3,4,90,32)
            original=model.blocks[0].attention[0]
            expected=original.rope(q,k)
            lower=FrozenAttention(original)
            for x,y in zip(expected,(lower.rotate(q),lower.rotate(k))):torch.testing.assert_close(x,y,atol=0,rtol=0)
        with self.assertRaises(RuntimeError):frozen.train()

    def test_direct_packed_code_matches_all_pairs(self):
        model=JieqiNBTTransformer()
        board=torch.zeros(12,18,10,9)
        board[1,:16]=1
        board[2:,0]=(torch.rand(10,10,9)<.45).float()
        expected=(model.relations(board)*(2**torch.arange(7))).sum(-1).long()
        actual=PackedPublicRelations(model.relations)(board)
        torch.testing.assert_close(actual,expected,atol=0,rtol=0)

if __name__=='__main__':unittest.main(verbosity=2)
