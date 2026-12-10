"""Training-only heads. Plain NBT3 remains the deployment artifact."""
import copy
import math
from pathlib import Path
import sys

import torch
from torch import nn
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'search/tools'))
from jieqi_nbt3_network import ARCHITECTURE, checkpoint

SCHEMA = 'nbt3_aux_supervision_v1'


class PairHead(nn.Module):
    def __init__(self, channels, actions, width=32):
        super().__init__()
        self.query = nn.Linear(channels, width, bias=False)
        self.key = nn.Linear(channels, width, bias=False)
        self.from_bias = nn.Linear(channels, 1, bias=False)
        self.to_bias = nn.Linear(channels, 1, bias=False)
        self.scale = math.sqrt(width)
        self.register_buffer('source', actions // 90, persistent=False)
        self.register_buffer('target', actions % 90, persistent=False)

    def forward(self, x):
        q, k = self.query(x), self.key(x)
        logits = q @ k.transpose(-1, -2) / self.scale
        logits = logits + self.from_bias(x) + self.to_bias(x).transpose(1, 2)
        return logits[:, self.source, self.target]


class AuxiliaryNBT3(nn.Module):
    def __init__(self, base):
        super().__init__()
        if base.architecture != ARCHITECTURE:
            raise ValueError('Expected the pinned NBT3 architecture')
        self.base = base
        c = base.model_config['channels']
        self.wdl = nn.Linear(c * 3, 3)  # loss, draw, win
        self.short = nn.Linear(c * 3, 2)
        self.error = nn.Linear(c * 3, 2)
        self.moves_left = nn.Linear(c * 3, 1)
        self.soft_policy = PairHead(c, base.compact_to_full.clone())
        self.action_q = PairHead(c, base.compact_to_full.clone())
        # Future public cells: empty + own 7 + opponent 7 + 2 dark placeholders.
        self.future = nn.Linear(c, 2 * 17)

    def forward(self, board, global_input):
        # Same operations/order as the original forward, once through the trunk.
        b = self.base
        g = b.global_encoder(global_input)
        x = b.stem(board).flatten(2).transpose(1, 2) + g[:, None]
        relations = b.relations(board)
        for block in b.blocks:
            x = block(x, relations)
        x = F.silu(b.final_norm(x))
        with torch.autocast(device_type=board.device.type, enabled=False):
            x, g = x.float(), g.float()
            pooled = torch.cat((x.mean(1), x.amax(1), g), -1)
            value = b.value_head(pooled).squeeze(1).sigmoid()
            q, k = b.policy_query(x), b.policy_key(x)
            logits = q @ k.transpose(-1, -2) / math.sqrt(b.model_config['policy_dim'])
            logits = logits + b.policy_from_bias(x) + b.policy_to_bias(x).transpose(1, 2)
            policy = logits.reshape(-1, 8100).index_select(1, b.compact_to_full)
            return dict(value=value, policy=policy, wdl=self.wdl(pooled),
                short_value=self.short(pooled).sigmoid(), value_error=F.softplus(self.error(pooled)),
                soft_policy=self.soft_policy(x), action_q=self.action_q(x).tanh(),
                future_board=self.future(x).reshape(-1, 90, 2, 17).permute(0, 2, 3, 1),
                moves_left=F.softplus(self.moves_left(pooled).squeeze(1)))

    def base_checkpoint(self, **metadata):
        return checkpoint(self.base, **metadata)

    def freeze_for_head_calibration(self, q_labels=False):
        """Freeze the entire original model; train only eligible new heads."""
        self.requires_grad_(False)
        for name in ('wdl', 'short', 'error', 'moves_left', 'soft_policy', 'future'):
            getattr(self, name).requires_grad_(True)
        self.action_q.requires_grad_(q_labels)
        self.base.eval()
        return [p for p in self.parameters() if p.requires_grad]

    def training_checkpoint(self, config, **metadata):
        return dict(schema=SCHEMA, config=copy.deepcopy(config),
                    state_dict=self.state_dict(), **metadata)


def weighted_mean(value, weights, valid=None):
    if valid is not None:
        weights = weights * valid.to(weights.dtype)
    return (value * weights).sum() / weights.sum().clamp_min(1e-12)


def supervised_loss(output, batch, config, parent=None):
    """All labels are actor-relative. Missing Q never becomes a zero label."""
    w, mask = batch['weight'], batch['legal_mask']
    actions = batch['compact_actions']
    logits = output['policy'].gather(1, actions).masked_fill(~mask, -1e9)
    logp = logits.log_softmax(-1)
    counts = batch['counts'] * mask
    target = counts / counts.sum(-1, keepdim=True)
    value = batch['outcome'].float() / 2
    losses = dict(value=weighted_mean((output['value'] - value).square(), w),
        policy=weighted_mean(-(target * logp).sum(-1), w),
        wdl=weighted_mean(F.cross_entropy(output['wdl'], batch['outcome'], reduction='none'), w),
        short_value=weighted_mean((output['short_value'] - batch['short_value']).square().mean(-1), w))
    smooth = ((target + 1e-8).pow(1 / config['soft_policy_temperature'])) * mask
    smooth = smooth / smooth.sum(-1, keepdim=True)
    soft_logits = output['soft_policy'].gather(1, actions).masked_fill(~mask, -1e9)
    losses['soft_policy'] = weighted_mean(-(smooth * soft_logits.log_softmax(-1)).sum(-1), w)
    residual = (output['short_value'].detach() - batch['short_value']).square()
    losses['value_error'] = weighted_mean((output['value_error'] - residual).square().mean(-1), w)
    future_ce = F.cross_entropy(output['future_board'].flatten(0, 1),
        batch['future_board'].flatten(0, 1), reduction='none').reshape(len(w), 2, 90).mean(-1)
    future_weights = w[:, None] * batch['future_mask']
    losses['future_board'] = (future_ce * future_weights).sum() / future_weights.sum().clamp_min(1e-12)
    losses['moves_left'] = weighted_mean(F.huber_loss(output['moves_left'],
        batch['moves_left'], reduction='none'), w)
    qmask = batch['q_mask'] & mask
    support = batch['q_support'].sqrt() * qmask
    support = support / support.sum(-1, keepdim=True).clamp_min(1)
    q = output['action_q'].gather(1, actions)
    losses['action_q'] = weighted_mean((support * (q - batch['q']).square()).sum(-1),
                                     w, qmask.any(-1))
    # Pair ranking uses sufficiently supported, separated estimates only.
    pair_ok = qmask & (batch['q_support'] >= config['q_pair_min_visits'])
    delta = batch['q'][:, :, None] - batch['q'][:, None, :]
    pairmask = pair_ok[:, :, None] & pair_ok[:, None, :] & (delta > config['q_pair_margin'])
    pair_weight = torch.minimum(support[:, :, None], support[:, None, :]) * pairmask
    pair_weight = pair_weight / pair_weight.sum((1, 2), keepdim=True).clamp_min(1e-12)
    ranking = F.softplus(-(q[:, :, None] - q[:, None, :]) * 4)
    losses['q_pair'] = weighted_mean((pair_weight * ranking).sum((1, 2)),
                                    w, pairmask.any(-1).any(-1))
    if parent is not None:
        pv, pp = parent
        pp = pp.gather(1, actions).masked_fill(~mask, -1e9).softmax(-1).detach()
        losses['anchor_value'] = weighted_mean((output['value'] - pv.detach()).square(), w)
        losses['anchor_policy'] = weighted_mean((pp * (pp.clamp_min(1e-30).log() - logp)).sum(-1), w)
    else:
        losses['anchor_value'] = output['value'].sum() * 0
        losses['anchor_policy'] = logits.sum() * 0
    total = sum(losses[name] * config['loss_weights'][name] for name in losses)
    metrics = dict(q_labeled_actions=int(qmask.sum().detach()),
        q_labeled_rows=int(qmask.any(-1).sum().detach()),
        q_pairs=int(pairmask.sum().detach()), rows=len(w))
    return total, losses, metrics
