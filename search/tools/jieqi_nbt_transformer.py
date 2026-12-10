"""Independent observer-only NBT2-256/128x6 Transformer research candidate.

KataGo-style nested residual layout, fixed variance scales at the outer
projections, token RMSNorm inside attention/FFN, and spatial RMSNorm at the tip.
Public relation bias and the directed source/destination head are Jieqi
adaptations. No sampled hidden identities, legal masks, batch statistics,
LayerScale, or zero-initialized trunk projections are consumed here.
"""
import copy
import math

import torch
from torch import nn
from torch.nn import functional as F

ARCHITECTURE = 'jieqi_nbt2_transformer_v1'
CONFIG = dict(channels=256, mid_channels=128, blocks=6, inner_blocks=2,
              attention_heads=4, head_dim=32, ffn_dim=384, policy_dim=64,
              global_hidden=128, value_hidden=256, rms_epsilon=1e-6,
              normalization='fixed_variance_outer_token_rms_inner_spatial_rms_tip',
              rope='per_layer_per_head_mixed_2d', rope_frequency_min=.02,
              rope_frequency_max=1., relation_features=7, relation_bound=2.,
              dropout=0., input_encoding='observer_v3_18x10x9_plus20',
              action_encoding='source90_plus_destination', value='expected_score_0_1')


def validate_config(config):
    if config != CONFIG:
        raise ValueError('incompatible NBT2 model_config; variants require explicit architecture versioning')


class RMSNorm(nn.Module):
    """Per-token RMS across channels; FP32 reduction without running stats."""
    def __init__(self, width, eps=1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(width))
        self.eps = eps

    def forward(self, x):
        y = x.float()
        y = y * torch.rsqrt(y.square().mean(-1, keepdim=True) + self.eps)
        return (y * self.weight).to(x.dtype)


class SpatialRMSNorm(RMSNorm):
    """One RMS across all 90 tokens and channels, independently per sample."""
    def forward(self, x):
        y = x.float()
        y = y * torch.rsqrt(y.square().mean((1, 2), keepdim=True) + self.eps)
        return (y * self.weight).to(x.dtype)


class FixedScaleBias(nn.Module):
    def __init__(self, width, scale):
        super().__init__()
        self.bias = nn.Parameter(torch.zeros(width))
        self.scale = float(scale)

    def forward(self, x):
        return x * self.scale + self.bias


class LearnedRoPE2D(nn.Module):
    """Q/K rotation with a learned two-component frequency per head/pair."""
    def __init__(self, heads=4, head_dim=32, low=.02, high=1.):
        super().__init__()
        if head_dim % 4:
            raise ValueError('head_dim must be divisible by four')
        frequency = torch.empty(heads, head_dim // 2, 2).uniform_(math.log(low), math.log(high)).exp_()
        sign = torch.randint(0, 2, frequency.shape) * 2 - 1
        self.frequencies = nn.Parameter(frequency * sign)
        ids = torch.arange(90)
        self.register_buffer('coords', torch.stack((ids % 9 - 4., ids // 9 - 4.5), -1), persistent=False)

    def rotation_tables(self):
        phase = F.linear(self.coords, self.frequencies.flatten(0, 1))
        phase = phase.reshape(90, self.frequencies.shape[0], -1).permute(1, 0, 2)
        return phase.cos()[None], phase.sin()[None]

    @staticmethod
    def rotate(x, cosine, sine):
        # Tables remain FP32 for trig; cast the small tables before rotation.
        cosine, sine = cosine.to(x.dtype), sine.to(x.dtype)
        even, odd = x[..., 0::2], x[..., 1::2]
        return torch.stack((even * cosine - odd * sine,
                            even * sine + odd * cosine), -1).flatten(-2)

    def forward(self, q, k):
        cosine, sine = self.rotation_tables()
        return self.rotate(q, cosine, sine), self.rotate(k, cosine, sine)


class PublicRelations(nn.Module):
    """Seven [B,90,90,R] relations from public occupancy, computed once.

    R: same row, same column, aligned with 0/1/2+ interior pieces,
    occupied horse leg, occupied elephant eye. Self is not an aligned ray.
    Prefix sums use tiny fixed matrix products; there is no 8100x90 incidence
    tensor, ray traversal in forward, inventory, or hidden-identity argument.
    """
    def __init__(self):
        super().__init__()
        ids = torch.arange(90)
        row, col = ids // 9, ids % 9
        dy, dx = row[None] - row[:, None], col[None] - col[:, None]
        horizontal, vertical = (dy == 0) & (dx != 0), (dx == 0) & (dy != 0)
        horse = ((dy.abs() == 2) & (dx.abs() == 1)) | ((dy.abs() == 1) & (dx.abs() == 2))
        elephant = (dy.abs() == 2) & (dx.abs() == 2)
        leg_y = row[:, None] + torch.where(dy.abs() == 2, dy.sign(), 0)
        leg_x = col[:, None] + torch.where(dx.abs() == 2, dx.sign(), 0)
        eye_y, eye_x = row[:, None] + dy // 2, col[:, None] + dx // 2
        values = dict(horizontal=horizontal, vertical=vertical, horse=horse, elephant=elephant,
                      leg=(leg_y * 9 + leg_x).clamp(0, 89).flatten().long(),
                      eye=(eye_y * 9 + eye_x).clamp(0, 89).flatten().long(),
                      later_col=col[:, None] > col[None], later_row=row[:, None] > row[None],
                      row_prefix=torch.triu(torch.ones(9, 9)),
                      col_prefix=torch.tril(torch.ones(10, 10)))
        for name, value in values.items():
            self.register_buffer(name, value, persistent=False)

    def forward(self, board):
        with torch.autocast(device_type=board.device.type, enabled=False):
            occupied = board[:, :16].float().sum(1).clamp(0., 1.).flatten(1)
            grid = occupied.reshape(-1, 10, 9)
            rp = torch.matmul(grid, self.row_prefix).flatten(1)
            cp = torch.matmul(self.col_prefix, grid).flatten(1)
            h = (rp[:, :, None] - rp[:, None, :]).abs() - torch.where(
                self.later_col[None], occupied[:, :, None], occupied[:, None, :])
            v = (cp[:, :, None] - cp[:, None, :]).abs() - torch.where(
                self.later_row[None], occupied[:, :, None], occupied[:, None, :])
            count = torch.where(self.horizontal[None], h, torch.where(self.vertical[None], v, 0.))
            aligned = (self.horizontal | self.vertical)[None]
            leg = occupied.index_select(1, self.leg).reshape(-1, 90, 90) * self.horse
            eye = occupied.index_select(1, self.eye).reshape(-1, 90, 90) * self.elephant
            return torch.stack((self.horizontal.expand_as(count).float(),
                                self.vertical.expand_as(count).float(),
                                (aligned & (count < .5)).float(),
                                (aligned & (count >= .5) & (count < 1.5)).float(),
                                (aligned & (count >= 1.5)).float(), leg, eye), -1)


class Attention(nn.Module):
    def __init__(self, config):
        super().__init__()
        m, h = config['mid_channels'], config['attention_heads']
        self.heads, self.head_dim = h, config['head_dim']
        self.norm = RMSNorm(m, config['rms_epsilon'])
        self.qkv = nn.Linear(m, 3 * m, bias=False)
        self.rope = LearnedRoPE2D(h, self.head_dim, config['rope_frequency_min'], config['rope_frequency_max'])
        self.output = nn.Linear(m, m, bias=False)
        # Linear combination of seven shared features, learned independently
        # per head/layer. A full hidden pair MLP is unnecessary here.
        self.relation_weight = nn.Parameter(torch.zeros(h, config['relation_features']))
        self.relation_bound = config['relation_bound']
        self.export_attention = False  # execution choice, never checkpoint state

    def relation_bias(self, relations):
        raw = F.linear(relations.to(self.relation_weight.dtype), self.relation_weight)
        return self.relation_bound * raw.permute(0, 3, 1, 2).tanh()

    def forward(self, x, relations):
        qkv = self.qkv(self.norm(x)).reshape(x.shape[0], 90, 3, self.heads, self.head_dim)
        q, k, v = qkv.permute(2, 0, 3, 1, 4).unbind(0)
        q, k = self.rope(q, k)
        bias = self.relation_bias(relations).to(q.dtype)
        if self.export_attention or torch.onnx.is_in_onnx_export():
            logits = torch.matmul(q, k.transpose(-2, -1)).float() / math.sqrt(self.head_dim)
            weights = (logits + bias.float()).softmax(-1).to(v.dtype)
            y = torch.matmul(weights, v)
        else:
            # No causal, faction, empty-square or legal-action attention mask.
            y = F.scaled_dot_product_attention(q, k, v, attn_mask=bias, dropout_p=0., is_causal=False)
        return x + self.output(y.transpose(1, 2).reshape(x.shape[0], 90, -1))


class FFN(nn.Module):
    def __init__(self, config):
        super().__init__()
        m, f = config['mid_channels'], config['ffn_dim']
        self.norm = RMSNorm(m, config['rms_epsilon'])
        self.up_gate = nn.Linear(m, 2 * f, bias=False)
        self.down = nn.Linear(f, m, bias=False)

    def forward(self, x):
        value, gate = self.up_gate(self.norm(x)).chunk(2, -1)
        return x + self.down(F.silu(value) * gate)


def init_silu_projection(weight):
    # Match KataGo's chosen SiLU gain sqrt(2), with corrected truncated normal.
    std = math.sqrt(2. / weight.shape[1]) / .87962566103423978
    nn.init.trunc_normal_(weight, std=std, a=-2 * std, b=2 * std)


class NBTBlock(nn.Module):
    def __init__(self, config, index):
        super().__init__()
        c, m, length = config['channels'], config['mid_channels'], config['inner_blocks']
        # Outer trunk idealized variance grows by one per block. These scales
        # follow KataGo's fixed-scale projection schedule, not Fixup zero init.
        self.norm_in = FixedScaleBias(c, 1. / math.sqrt(index + 1.))
        self.project_in = nn.Linear(c, m, bias=False)
        self.attention = nn.ModuleList([Attention(config) for _ in range(length)])
        self.ffn = nn.ModuleList([FFN(config) for _ in range(length)])
        self.norm_out = FixedScaleBias(m, 1. / math.sqrt(length + 1.))
        self.project_out = nn.Linear(m, c, bias=False)
        init_silu_projection(self.project_in.weight)
        init_silu_projection(self.project_out.weight)

    def forward(self, x, relations):
        y = self.project_in(F.silu(self.norm_in(x)))
        for attention, ffn in zip(self.attention, self.ffn):
            y = ffn(attention(y, relations))
        return x + self.project_out(F.silu(self.norm_out(y)))


class JieqiNBTTransformer(nn.Module):
    architecture = ARCHITECTURE

    def __init__(self, config=None):
        super().__init__()
        cfg = copy.deepcopy(CONFIG if config is None else config)
        validate_config(cfg)
        self.model_config = cfg
        c, gh = cfg['channels'], cfg['global_hidden']
        self.stem = nn.Conv2d(18, c, 3, padding=1, bias=False)
        self.global_encoder = nn.Sequential(nn.Linear(20, gh), nn.SiLU(), nn.Linear(gh, c))
        self.relations = PublicRelations()
        self.blocks = nn.ModuleList([NBTBlock(cfg, i) for i in range(cfg['blocks'])])
        self.final_norm = SpatialRMSNorm(c, cfg['rms_epsilon'])
        self.value_head = nn.Sequential(nn.Linear(c * 3, cfg['value_hidden']), nn.SiLU(),
                                        nn.Linear(cfg['value_hidden'], 1))
        self.policy_query = nn.Linear(c, cfg['policy_dim'], bias=False)
        self.policy_key = nn.Linear(c, cfg['policy_dim'], bias=False)
        self.policy_from_bias = nn.Linear(c, 1, bias=False)
        self.policy_to_bias = nn.Linear(c, 1, bias=False)

    def forward(self, board, global_input):
        g = self.global_encoder(global_input)
        x = self.stem(board).flatten(2).transpose(1, 2) + g[:, None]
        relations = self.relations(board)
        for block in self.blocks:
            x = block(x, relations)
        x = F.silu(self.final_norm(x))
        # FP32 output heads also provide a precise reference for mixed precision.
        with torch.autocast(device_type=board.device.type, enabled=False):
            x, g = x.float(), g.float()
            value = self.value_head(torch.cat((x.mean(1), x.amax(1), g), -1)).squeeze(1).sigmoid()
            q, k = self.policy_query(x), self.policy_key(x)
            logits = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.model_config['policy_dim'])
            logits = logits + self.policy_from_bias(x) + self.policy_to_bias(x).transpose(1, 2)
        # Explicit 8100 keeps the ONNX output contract statically visible to
        # the C++ evaluator; flatten of SDPA-derived shapes can stay symbolic.
        return value, logits.reshape(-1, 8100)


def checkpoint(model, **extra):
    reserved = {'architecture', 'model_config', 'channels', 'blocks', 'policy_dim', 'state_dict'}
    if reserved & extra.keys():
        raise ValueError('checkpoint identity fields cannot be overridden')
    return dict(architecture=ARCHITECTURE, model_config=copy.deepcopy(model.model_config),
                channels=CONFIG['channels'], blocks=CONFIG['blocks'], policy_dim=CONFIG['policy_dim'],
                state_dict=model.state_dict(), **extra)
