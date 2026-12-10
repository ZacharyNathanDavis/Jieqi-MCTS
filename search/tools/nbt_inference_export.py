"""Weight-preserving NBT inference export: binary relation LUT and Gather RoPE.

The first sixteen observer-v3 planes are binary occupancy, so the seven public
relations are binary too. Their small nonlinear head therefore has exactly 128
possible inputs. Tables are rebuilt from each checkpoint, never trained or
shared across weights. This module is an inference lowering, not a new model.
"""
import copy

import torch
from torch import nn
from torch.nn import functional as F

from jieqi_nbt_transformer import Attention, JieqiNBTTransformer


def relation_table(attention):
    code = torch.arange(128, device=attention.relation_weight.device)
    bits = ((code[:, None] >> torch.arange(7, device=code.device)) & 1).float()
    return attention.relation_bound * F.linear(bits, attention.relation_weight).tanh()


class FlattenedTokenLinear(nn.Module):
    """Expose BxS token projections as one two-dimensional GEMM."""
    def __init__(self, source):
        super().__init__()
        self.weight = source.weight
        self.bias = source.bias

    def forward(self, x):
        if x.ndim != 3:
            return F.linear(x, self.weight, self.bias)
        batch, tokens, channels = x.shape
        result = F.linear(x.reshape(batch * tokens, channels), self.weight, self.bias)
        return result.reshape(batch, tokens, self.weight.shape[0])


def flatten_token_linears(module):
    for name, child in list(module.named_children()):
        if isinstance(child, nn.Linear):
            setattr(module, name, FlattenedTokenLinear(child))
        else:
            flatten_token_linears(child)


class FrozenAttention(nn.Module):
    def __init__(self, source):
        super().__init__()
        self.norm, self.qkv, self.output = source.norm, source.qkv, source.output
        self.heads, self.head_dim = source.heads, source.head_dim
        with torch.no_grad():
            self.register_buffer('table', relation_table(source).detach().clone())
            c, s = source.rope.rotation_tables()
            self.register_buffer('cosine', c.repeat_interleave(2, -1).detach().clone())
            sign = torch.tensor([-1., 1.], device=s.device).repeat(self.head_dim // 2)
            self.register_buffer('sine_signed', (s.repeat_interleave(2, -1) * sign).detach().clone())
            swap = torch.arange(self.head_dim, device=s.device).reshape(-1, 2).flip(-1).flatten()
            self.register_buffer('swap', swap)

    def rotate(self, x):
        return x * self.cosine + x.index_select(-1, self.swap) * self.sine_signed

    def project_heads(self, x):
        q, k, v = self.qkv(self.norm(x)).chunk(3, -1)
        def head(t):return t.reshape(x.shape[0], 90, self.heads, self.head_dim).transpose(1, 2)
        q, k, v = head(q), head(k), head(v)
        q, k = self.rotate(q), self.rotate(k)
        return q, k, v

    def forward(self, x, code):
        q, k, v = self.project_heads(x)
        bias = F.embedding(code, self.table).permute(0, 3, 1, 2)
        # Keep the same scaling, softmax precision and all 90 tokens.
        logits = (q @ k.transpose(-2, -1)).float() / self.head_dim ** .5
        weights = (logits + bias.float()).softmax(-1).to(v.dtype)
        y = (weights @ v).transpose(1, 2).reshape(x.shape[0], 90, -1)
        return x + self.output(y)


class PackedRotaryAttention(FrozenAttention):
    """Rotate Q/K in one packed projection; V has the identity rotation."""
    def __init__(self, source):
        super().__init__(source)
        c = self.cosine[0].transpose(0, 1)
        s = self.sine_signed[0].transpose(0, 1)
        self.register_buffer('packed_cosine', torch.stack((c, c, torch.ones_like(c)), 1)[None])
        self.register_buffer('packed_sine', torch.stack((s, s, torch.zeros_like(s)), 1)[None])

    def project_heads(self, x):
        qkv = self.qkv(self.norm(x)).reshape(x.shape[0], 90, 3, self.heads, self.head_dim)
        qkv = qkv * self.packed_cosine + qkv.index_select(-1, self.swap) * self.packed_sine
        return qkv.permute(2, 0, 3, 1, 4).unbind(0)


class SDPAPackedRotaryAttention(PackedRotaryAttention):
    """Equivalent standard SDPA export pattern; all public biases retained."""
    def forward(self, x, code):
        q, k, v = self.project_heads(x)
        bias = F.embedding(code, self.table).permute(0, 3, 1, 2).to(q.dtype)
        y = F.scaled_dot_product_attention(q, k, v, attn_mask=bias,
                                         dropout_p=0., is_causal=False)
        return x + self.output(y.transpose(1, 2).reshape(x.shape[0], 90, -1))


class SplitHalfRotaryAttention(FrozenAttention):
    """Inference-only Q/K channel permutation, with no rotation of V.

    Store each Q/K head as [even channels, odd channels]. RoPE then uses two
    contiguous slices instead of Gather. Dot products are unchanged because
    Q and K receive the same permutation; V and the output projection keep
    their original order. Checkpoint tensors are copied, never rewritten.
    """
    def __init__(self, source):
        super().__init__(source)
        d, h = self.head_dim, self.heads
        perm = torch.cat((torch.arange(0, d, 2), torch.arange(1, d, 2)))
        with torch.no_grad():
            weight = source.qkv.weight.detach().clone().reshape(3, h, d, -1)
            weight[:2] = weight[:2].index_select(2, perm.to(weight.device))
            self.qkv = copy.deepcopy(source.qkv)
            self.qkv.weight.copy_(weight.reshape_as(self.qkv.weight))
            c, s = source.rope.rotation_tables()
            # [1,90,2,H,D/2], shared across the two Q/K projections.
            self.register_buffer('pair_cosine', c.permute(0, 2, 1, 3).unsqueeze(2))
            self.register_buffer('pair_sine', s.permute(0, 2, 1, 3).unsqueeze(2))

    def project_heads(self, x):
        m, half = self.heads * self.head_dim, self.head_dim // 2
        projected = self.qkv(self.norm(x))
        qk = projected[..., :2*m].reshape(x.shape[0], 90, 2, self.heads, self.head_dim)
        even, odd = qk[..., :half], qk[..., half:]
        rotated = torch.cat((even*self.pair_cosine - odd*self.pair_sine,
                             even*self.pair_sine + odd*self.pair_cosine), -1)
        q, k = rotated.permute(2, 0, 3, 1, 4).unbind(0)
        v = projected[..., 2*m:].reshape(x.shape[0], 90, self.heads, self.head_dim).transpose(1, 2)
        return q, k, v


class PackedPublicRelations(nn.Module):
    """Compute the same seven-bit code without the [B,90,90,7] temporary."""
    def __init__(self, relations):
        super().__init__()
        self.geometry = copy.deepcopy(relations)

    def forward(self, board):
        r = self.geometry
        occupied = board[:, :16].float().sum(1).clamp(0., 1.).flatten(1)
        grid = occupied.reshape(-1, 10, 9)
        rp = (grid @ r.row_prefix).flatten(1)
        cp = (r.col_prefix @ grid).flatten(1)
        h = (rp[:, :, None] - rp[:, None, :]).abs() - torch.where(
            r.later_col[None], occupied[:, :, None], occupied[:, None, :])
        v = (cp[:, :, None] - cp[:, None, :]).abs() - torch.where(
            r.later_row[None], occupied[:, :, None], occupied[:, None, :])
        count = torch.where(r.horizontal[None], h, torch.where(r.vertical[None], v, 0.))
        aligned = (r.horizontal | r.vertical)[None]
        base = r.horizontal.float() + 2 * r.vertical.float()
        ray = torch.where(count < .5, 4., torch.where(count < 1.5, 8., 16.)) * aligned
        leg = occupied.index_select(1, r.leg).reshape(-1, 90, 90) * r.horse
        eye = occupied.index_select(1, r.eye).reshape(-1, 90, 90) * r.elephant
        return (base + ray + 32 * leg + 64 * eye).long()


class SeparateProjectionFFN(nn.Module):
    """KataGo-like separate value/gate projections, inference-only A/B."""
    def __init__(self, source):
        super().__init__()
        self.norm, self.down = source.norm, source.down
        weight = source.up_gate.weight.detach()
        hidden, width = weight.shape[0] // 2, weight.shape[1]
        self.value = nn.Linear(width, hidden, bias=False)
        self.gate = nn.Linear(width, hidden, bias=False)
        with torch.no_grad():
            self.value.weight.copy_(weight[:hidden])
            self.gate.weight.copy_(weight[hidden:])

    def forward(self, x):
        normalized = self.norm(x)
        return x + self.down(F.silu(self.value(normalized)) * self.gate(normalized))


class InterleavedProjectionFFN(nn.Module):
    """Adjacent value/gate channels instead of two contiguous half tensors."""
    def __init__(self, source):
        super().__init__()
        self.norm, self.down = source.norm, source.down
        self.up_gate = copy.deepcopy(source.up_gate)
        self.hidden = source.up_gate.weight.shape[0] // 2
        with torch.no_grad():
            weight = source.up_gate.weight.reshape(2, self.hidden, -1)
            self.up_gate.weight.copy_(weight.transpose(0, 1).reshape_as(self.up_gate.weight))

    def forward(self, x):
        projected = self.up_gate(self.norm(x)).reshape(x.shape[0], 90, self.hidden, 2)
        value, gate = projected.unbind(-1)
        return x + self.down(F.silu(value) * gate)


class FrozenNBTExport(nn.Module):
    def __init__(self, model, packed=False, flatten_token_gemms=False, split_half_rope=False,
                 sdpa_attention=False, ffn_layout='reference'):
        super().__init__()
        if not isinstance(model, JieqiNBTTransformer):raise TypeError('NBT model required')
        if split_half_rope and sdpa_attention:
            raise ValueError('choose one independent attention lowering')
        if ffn_layout not in ('reference', 'separate', 'interleaved'):
            raise ValueError('unknown inference FFN layout')
        self.model = copy.deepcopy(model).cpu().eval()
        if flatten_token_gemms:
            flatten_token_linears(self.model)
        for block in self.model.blocks:
            lower = SplitHalfRotaryAttention if split_half_rope else (PackedRotaryAttention if packed else FrozenAttention)
            if sdpa_attention:lower = SDPAPackedRotaryAttention
            block.attention = nn.ModuleList([lower(a) for a in block.attention])
            if ffn_layout != 'reference':
                lower_ffn = SeparateProjectionFFN if ffn_layout == 'separate' else InterleavedProjectionFFN
                block.ffn = nn.ModuleList([lower_ffn(f) for f in block.ffn])
        self.code_builder = PackedPublicRelations(self.model.relations) if packed else None
        self.register_buffer('bit_weights', (2 ** torch.arange(7)).float())
        self.requires_grad_(False)
        self.eval()

    def train(self, mode=True):
        if mode:raise RuntimeError('frozen LUT/position tables are inference-only; train the original NBT model')
        return super().train(False)

    def forward(self, board, global_input):
        model = self.model
        if self.code_builder is None:
            code = (model.relations(board) * self.bit_weights).sum(-1).long()
        else:
            code = self.code_builder(board)
        g = model.global_encoder(global_input)
        x = model.stem(board).flatten(2).transpose(1, 2) + g[:, None]
        for block in model.blocks:x = block(x, code)
        x = F.silu(model.final_norm(x))
        value = model.value_head(torch.cat((x.mean(1), x.amax(1), g), -1)).squeeze(1).sigmoid()
        q, k = model.policy_query(x), model.policy_key(x)
        logits = (q @ k.transpose(-2, -1)) / model.model_config['policy_dim'] ** .5
        logits = logits + model.policy_from_bias(x) + model.policy_to_bias(x).transpose(1, 2)
        return value, logits.reshape(-1, 8100)
