"""Observer-only CNN with two small relation-biased full-board transformers.

Inputs and outputs match JieqiNet. Relation features describe public geometry,
not legal moves or sampled hidden identities. No train/inference caches depend
on board content; every forward recomputes blockers from its own input.
"""
import math

import torch
from torch import nn
from torch.nn import functional as F

from train_cnn_v2_candidate import JieqiNet


ARCHITECTURE = 'jieqi_cnn128x6_relattn_v1'
CONFIG = dict(channels=128, blocks=6, policy_dim=32, attention_after=[3, 6],
              attention_heads=4, ffn_dim=384, relation_hidden=16,
              layerscale_init=1e-4, relation_bound=2.0, rms_epsilon=1e-6)


class PublicRelations(nn.Module):
    """19 features for every ordered pair of squares, including empty squares.

    0:dy,1:dx,2:same row,3:same column,4:horse offset,5:elephant offset;
    6..8:aligned exclusive-between occupancy 0,1,2+; 9:horse leg occupied;
    10:elephant eye occupied; 11..14:source own/other revealed/own/other dark;
    15..18:destination in the same category order. Self is not a ray.
    """
    def __init__(self):
        super().__init__()
        square = torch.arange(90)
        row, col = square // 9, square % 9
        dy = row[None, :] - row[:, None]
        dx = col[None, :] - col[:, None]
        horse = ((dy.abs() == 2) & (dx.abs() == 1)) | ((dy.abs() == 1) & (dx.abs() == 2))
        elephant = (dy.abs() == 2) & (dx.abs() == 2)
        horizontal = (dy == 0) & (dx != 0)
        vertical = (dx == 0) & (dy != 0)
        leg_row = row[:, None] + torch.where(dy.abs() == 2, dy.sign(), torch.zeros_like(dy))
        leg_col = col[:, None] + torch.where(dx.abs() == 2, dx.sign(), torch.zeros_like(dx))
        eye_row, eye_col = row[:, None] + dy // 2, col[:, None] + dx // 2
        values = dict(
            geometry=torch.stack((dy / 9., dx / 8., horizontal.float(), vertical.float(),
                                  horse.float(), elephant.float()), dim=-1),
            horizontal=horizontal, vertical=vertical, horse=horse, elephant=elephant,
            leg=((leg_row * 9 + leg_col).clamp(0, 89)).flatten().long(),
            eye=((eye_row * 9 + eye_col).clamp(0, 89)).flatten().long(),
            later_col=col[:, None] > col[None, :], later_row=row[:, None] > row[None, :],
            row_prefix=torch.triu(torch.ones(9, 9)),
            col_prefix=torch.tril(torch.ones(10, 10)))
        for name, value in values.items():
            self.register_buffer(name, value, persistent=False)

    def forward(self, board):
        # Only the first 16 occupancy/visible piece planes are read. In
        # particular, no true-state object or global inventory is consulted.
        own = board[:, :7].sum(dim=1).flatten(1)
        other = board[:, 7:14].sum(dim=1).flatten(1)
        dark_own, dark_other = board[:, 14].flatten(1), board[:, 15].flatten(1)
        endpoints = torch.stack((own, other, dark_own, dark_other), dim=-1)
        occupied = endpoints.sum(dim=-1).clamp(0., 1.)
        grid = occupied.reshape(-1, 10, 9)
        # Fixed tiny triangular matrices are inclusive prefix sums, without
        # CumSum/scan kernels or a large 8100x90 path incidence tensor.
        # Keep occupancy arithmetic FP32 even under training autocast.
        with torch.autocast(device_type=board.device.type, enabled=False):
            rp = torch.matmul(grid.float(), self.row_prefix).flatten(1)
            cp = torch.matmul(self.col_prefix, grid.float()).flatten(1)
        # Inclusive prefix difference minus the later endpoint gives the
        # exclusive interior. Off-ray pairs and self are explicitly ignored.
        h = (rp[:, :, None] - rp[:, None, :]).abs() - torch.where(
            self.later_col[None], occupied[:, :, None], occupied[:, None, :])
        v = (cp[:, :, None] - cp[:, None, :]).abs() - torch.where(
            self.later_row[None], occupied[:, :, None], occupied[:, None, :])
        count = torch.where(self.horizontal[None], h, torch.where(self.vertical[None], v, 0.))
        aligned = (self.horizontal | self.vertical)[None]
        blockers = torch.stack(((aligned & (count < .5)).float(),
                                (aligned & (count >= .5) & (count < 1.5)).float(),
                                (aligned & (count >= 1.5)).float()), dim=-1)
        leg = occupied.index_select(1, self.leg).reshape(-1, 90, 90) * self.horse[None]
        eye = occupied.index_select(1, self.eye).reshape(-1, 90, 90) * self.elephant[None]
        batch = board.shape[0]
        return torch.cat((self.geometry[None].expand(batch, -1, -1, -1), blockers,
                          leg[:, :, :, None], eye[:, :, :, None],
                          endpoints[:, :, None, :].expand(-1, -1, 90, -1),
                          endpoints[:, None, :, :].expand(-1, 90, -1, -1)), dim=-1)


class RMSNorm(nn.Module):
    def __init__(self, width, epsilon):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(width))
        self.epsilon = epsilon

    def forward(self, x):
        y = x.float()
        y = y * torch.rsqrt(y.square().mean(dim=-1, keepdim=True) + self.epsilon)
        return y.to(x.dtype) * self.weight.to(x.dtype)


class LearnedRoPE2D(nn.Module):
    def __init__(self, heads=4, head_dim=32):
        super().__init__()
        pairs = head_dim // 2
        frequencies = torch.zeros(heads, pairs, 2)
        base = 10000. ** (-torch.arange(pairs // 2).float() / (pairs // 2))
        frequencies[:, :pairs // 2, 0] = base
        frequencies[:, pairs // 2:, 1] = base
        self.frequencies = nn.Parameter(frequencies)
        sq = torch.arange(90)
        self.register_buffer('coords', torch.stack((sq // 9 - 4.5, sq % 9 - 4.), dim=-1),
                             persistent=False)

    def forward(self, x):
        # [B,H,90,32]; position is applied only to Q/K, never V.
        phase = F.linear(self.coords, self.frequencies.reshape(-1, 2)).reshape(90, 4, 16)
        phase = phase.permute(1, 0, 2)[None]
        cosine, sine = phase.cos(), phase.sin()
        even, odd = x.float()[..., 0::2], x.float()[..., 1::2]
        rotated = torch.stack((even * cosine - odd * sine, even * sine + odd * cosine), dim=-1)
        return rotated.flatten(-2).to(x.dtype)


class RelationAttentionBlock(nn.Module):
    def __init__(self):
        super().__init__()
        self.norm_attention = RMSNorm(128, CONFIG['rms_epsilon'])
        self.qkv = nn.Linear(128, 384, bias=False)
        self.rope = LearnedRoPE2D()
        self.relation_mlp = nn.Sequential(nn.Linear(19, 16), nn.SiLU(), nn.Linear(16, 4))
        # Start the bias neutral. This does not disable future gradients to
        # the final relation projection; the earlier layer starts learning
        # once that projection moves away from zero.
        nn.init.zeros_(self.relation_mlp[-1].weight)
        nn.init.zeros_(self.relation_mlp[-1].bias)
        self.output = nn.Linear(128, 128, bias=False)
        self.gamma_attention = nn.Parameter(torch.full((128,), CONFIG['layerscale_init']))
        self.norm_ffn = RMSNorm(128, CONFIG['rms_epsilon'])
        self.ffn_input = nn.Linear(128, 768, bias=False)
        self.ffn_output = nn.Linear(384, 128, bias=False)
        self.gamma_ffn = nn.Parameter(torch.full((128,), CONFIG['layerscale_init']))

    def relation_bias(self, relations):
        raw = self.relation_mlp(relations).permute(0, 3, 1, 2)
        return CONFIG['relation_bound'] * raw.tanh()

    def forward(self, x, relations):
        tokens = x.flatten(2).transpose(1, 2)
        qkv = self.qkv(self.norm_attention(tokens)).reshape(-1, 90, 3, 4, 32)
        q, k, v = qkv.permute(2, 0, 3, 1, 4).unbind(0)
        q, k = self.rope(q), self.rope(k)
        # Explicit operators keep the ONNX opset17 contract. Do not claim
        # FlashAttention/TRT fusion without inspecting the actual runtime.
        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(32)
        weights = (scores.float() + self.relation_bias(relations).float()).softmax(dim=-1).to(v.dtype)
        y = torch.matmul(weights, v).transpose(1, 2).reshape(-1, 90, 128)
        tokens = tokens + self.gamma_attention * self.output(y)
        a, gate = self.ffn_input(self.norm_ffn(tokens)).chunk(2, dim=-1)
        tokens = tokens + self.gamma_ffn * self.ffn_output(F.silu(a) * gate)
        return tokens.transpose(1, 2).reshape(-1, 128, 10, 9)


class JieqiHybridNet(JieqiNet):
    architecture = ARCHITECTURE

    def __init__(self, channels=128, blocks=6, policy_dim=32):
        if (channels, blocks, policy_dim) != (128, 6, 32):
            raise ValueError('relattn_v1 requires channels=128, blocks=6, policy_dim=32')
        super().__init__(channels, blocks, policy_dim)
        self.relations = PublicRelations()
        self.attention = nn.ModuleList([RelationAttentionBlock(), RelationAttentionBlock()])

    def forward(self, board, global_input):
        global_features = self.global_encoder(global_input)
        relations = self.relations(board)
        x = F.relu(self.stem(board))
        for i, block in enumerate(self.blocks):
            x = block(x, global_features)
            if i in (2, 5):
                x = self.attention[(i + 1) // 3 - 1](x, relations)
        pooled = torch.cat((x.mean((2, 3)), x.amax((2, 3))), dim=1)
        value = self.value_head(torch.cat((pooled, global_features), dim=1)).squeeze(1).sigmoid()
        q = self.policy_query(x).flatten(2).transpose(1, 2)
        k = self.policy_key(x).flatten(2).transpose(1, 2)
        logits = torch.bmm(q, k.transpose(1, 2)) / math.sqrt(self.policy_dim)
        logits = logits + self.policy_from_bias[None, :, None] + self.policy_to_bias[None, None, :]
        return value, logits.flatten(1)

    @classmethod
    def from_cnn(cls, checkpoint):
        if checkpoint.get('architecture', 'jieqi_cnn_v2') != 'jieqi_cnn_v2':
            raise ValueError('initialization parent must be a legacy CNN checkpoint')
        # Strictly validate the full parent before copying any parameters.
        dims = {key: checkpoint.get(key, default) for key, default in
                [('channels', 128), ('blocks', 6), ('policy_dim', 32)]}
        parent = JieqiNet(**dims)
        parent.load_state_dict(checkpoint['state_dict'], strict=True)
        model = cls(**dims)
        state = model.state_dict()
        for name, value in parent.state_dict().items():
            if name not in state or state[name].shape != value.shape:
                raise ValueError('parent parameter mismatch: ' + name)
            state[name] = value.clone()
        model.load_state_dict(state, strict=True)
        return model
