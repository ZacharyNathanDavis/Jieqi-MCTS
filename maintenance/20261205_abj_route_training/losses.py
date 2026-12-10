"""Exact weighted numerators/denominators, including across microbatches."""
import torch
from torch.nn import functional as F

WEIGHTS = dict(value=1., policy=.01, wdl=.1, short_value=.1, value_error=.01,
    action_q=.05, q_pair=.01, soft_policy=.05, future_board=.02, moves_left=.01,
    refutation_policy=.01, reveal_condition=.03, reveal_expectation=.01,
    search_correction=.02, see=.005, dark_threat_loss=.005)


def masks(b):
    qm = b['q_mask'] & b['candidate_mask']
    delta = b['teacher_scores'][:, :, None] - b['teacher_scores'][:, None, :]
    pairs = qm[:, :, None] & qm[:, None, :] & (delta >= 100)
    reveal = b['reveal_mask'] & b['candidate_mask'][:, :, None]
    mass = (b['reveal_probability'] * reveal).sum(-1)
    mean = b['reveal_mean_mask'] & b['candidate_mask']
    return qm, pairs, reveal, mass, mean


def denominators(b):
    w = b['weight']
    qm, pairs, _, mass, mean = masks(b)
    valid = dict(value=b['value_mask'], policy=b['main_policy_mask'], wdl=b['outcome_mask'],
        action_q=qm.any(-1), q_pair=pairs.any(-1).any(-1), soft_policy=b['candidate_policy_mask'],
        moves_left=b['moves_left_mask'], refutation_policy=b['refutation_mask'],
        reveal_condition=(mass > 0).any(-1), reveal_expectation=mean.any(-1),
        see=b['see_mask'].any(-1), dark_threat_loss=b['dark_threat_mask'].any(-1))
    result = {k: (w * v).sum() for k, v in valid.items()}
    result['short_value'] = result['value_error'] = (w[:, None] * b['short_mask']).sum()
    result['future_board'] = (w[:, None] * b['future_mask']).sum()
    result['search_correction'] = (w[:, None] * b['correction_mask']).sum()
    return result


def numerators(o, b):
    w = b['weight']; a = b['actions']
    qm, pairs, reveal, mass, mean = masks(b)
    def rows(v, valid):
        return (v * w * valid).sum()
    def ce(logits, target):
        return F.cross_entropy(logits, target, reduction='none')
    n = dict(value=rows((o['value'] - b['value']).square(), b['value_mask']),
        policy=rows(ce(o['policy'], b['main_action']), b['main_policy_mask']),
        wdl=rows(ce(o['wdl'], b['outcome']), b['outcome_mask']))
    sw = w[:, None] * b['short_mask']
    n['short_value'] = ((o['short_value'] - b['short_value']).square() * sw).sum()
    residual = (o['short_value'].detach() - b['short_value']).square()
    n['value_error'] = ((o['value_error'] - residual).square() * sw).sum()
    pred = o['action_q'].gather(1, a)
    qw = qm.to(w.dtype); qw = qw / qw.sum(-1, keepdim=True).clamp_min(1)
    n['action_q'] = rows((qw * (pred - b['q']).square()).sum(-1), qm.any(-1))
    pw = pairs.to(w.dtype); pw = pw / pw.sum((1, 2), keepdim=True).clamp_min(1)
    n['q_pair'] = rows((pw * F.softplus(-4 * (pred[:, :, None] - pred[:, None, :]))).sum((1, 2)), pairs.any(-1).any(-1))
    logits = o['soft_policy'].gather(1, a).masked_fill(~qm, -1e9)
    n['soft_policy'] = rows(-(b['candidate_policy'] * logits.log_softmax(-1)).sum(-1), b['candidate_policy_mask'])
    future = ce(o['future_board'].flatten(0, 1), b['future_board'].flatten(0, 1)).reshape(len(w), 2, 90).mean(-1)
    n['future_board'] = (future * w[:, None] * b['future_mask']).sum()
    n['moves_left'] = rows(F.huber_loss(o['moves_left'], b['moves_left'], reduction='none'), b['moves_left_mask'])
    n['refutation_policy'] = rows(ce(o['policy'], b['refutation_action']), b['refutation_mask'])
    pred = o['reveal_probe_value'].gather(1, a[:, :, None].expand(-1, -1, 6))
    prob = b['reveal_probability']; active = mass > 0
    cond = ((pred - b['reveal_target']).square() * prob * reveal).sum(-1) / mass.clamp_min(1e-12)
    n['reveal_condition'] = rows(cond.sum(-1) / active.sum(-1).clamp_min(1), active.any(-1))
    means = ((prob * pred).sum(-1) - (prob * b['reveal_target']).sum(-1)).square()
    n['reveal_expectation'] = rows((means * mean).sum(-1) / mean.sum(-1).clamp_min(1), mean.any(-1))
    n['search_correction'] = ((o['search_correction'] - b['correction_target']).square() * w[:, None] * b['correction_mask']).sum()
    def grouped(pred, target, mask, groups, count):
        error = F.huber_loss(pred, target, reduction='none', delta=.5)
        total = error.sum(-1) * 0; present = w * 0
        for group in range(count):
            valid = mask & (groups == group); size = valid.sum(-1)
            total = total + (error * valid).sum(-1) / size.clamp_min(1)
            present = present + (size > 0)
        return rows(total / present.clamp_min(1), present > 0)
    n['see'] = grouped(o['see_exchange'], b['see_target'], b['see_mask'], b['see_group'], 3)
    n['dark_threat_loss'] = grouped(o['dark_threat_loss'], b['dark_threat_target'], b['dark_threat_mask'], b['dark_threat_attacked'].long(), 2)
    return n


def objective(n, d):
    return sum(WEIGHTS[k] * n[k] / d[k].clamp_min(1e-12) for k in WEIGHTS)


def normalized(n, d):
    return {k: float(n[k] / max(float(d[k]), 1e-12)) for k in WEIGHTS}
