"""Training and evaluation utilities for rare time-to-event classes."""
from copy import deepcopy

import torch
from torch.nn import functional as F

from event_model import EVENTS


def balanced_indices(labels, indices, generator):
    """Retain a natural-frequency half and share the rest among positive classes."""
    pools = [indices[labels[indices] == k] for k in range(1, len(EVENTS))]
    pools = [x for x in pools if len(x)]
    if not pools:
        raise ValueError("No events in this training split")
    n = len(indices) // (2 * len(pools))
    draws = [p[torch.randint(len(p), (n,), generator=generator)] for p in pools]
    perm = torch.randperm(len(indices), generator=generator)
    ids = torch.cat([indices[perm[:len(indices)-n*len(pools)]], *draws])
    return ids[torch.randperm(len(ids), generator=generator)]


def metrics(logits, y):
    """Report exact-bin F1. Early/late swaps are false positives as well as misses."""
    if not torch.isfinite(logits).all():
        raise ValueError("Nonfinite forecast logits")
    k = len(EVENTS)
    pred = logits.argmax(1)
    cm = (y * k + pred).bincount(minlength=k*k).view(k, k)
    true = cm.sum(1)
    guessed = cm.sum(0)
    tp = cm.diag()
    f1 = 2 * tp / (true + guessed).clamp_min(1)
    present = (true + guessed)[1:] > 0
    return dict(nll=F.cross_entropy(logits, y).item(),
                brier=(logits.softmax(1) - F.one_hot(y, k)).square().sum(1).mean().item(),
                recall=tp[1:].sum().item() / max(1, true[1:].sum().item()),
                false_alarm=cm[0, 1:].sum().item() / max(1, true[0].item()),
                event_f1=f1[1:][present].mean().item() if present.any() else 0.,
                confusion=cm.tolist())


def inputs(rgb, q, t):
    h = t[:, None] + torch.arange(-2, 1, device=t.device)
    return rgb[h], q[h]


@torch.no_grad()
def predict(net, rgb, q, indices, batch):
    net.eval()
    return torch.cat([net(*inputs(rgb, q, t.to(q.device))).cpu() for t in indices.split(batch)])


def calibrate(logits, labels, counts, limit):
    """Choose partial label-prior correction on naturally distributed tuning frames.

    Oversampling inflates the positive logits. Test correction strengths from
    zero through full prior correction. Only present classes enter the sampler.
    """
    freq = counts.float() / counts.sum()
    positive = (counts > 0).float()
    positive[0] = 0
    sampled = .5 * (freq + positive / positive.sum())
    correction = (freq.clamp_min(1e-8) / sampled.clamp_min(1e-8)).log()
    best = None
    for alpha in (0., .25, .5, .75, 1.):
        shift = alpha * correction
        result = metrics(logits + shift, labels)
        # Favor meeting the false-alarm budget, then timing F1 and calibration.
        key = (-max(0., result['false_alarm'] - limit), result['event_f1'], -result['nll'])
        if best is None or key > best[0]:
            best = key, shift, dict(result, correction=alpha)
    return best


def fit_timing(net, data, train, tune, args, report):
    """Keep action conditioning fixed while fitting the independent forecaster."""
    net.adapter.requires_grad_(False)
    optimizer = torch.optim.AdamW([p for p in net.parameters() if p.requires_grad],
                                  lr=args.forecast_lr)
    generator = torch.Generator().manual_seed(args.seed)
    y = data.labels
    counts = y[train].bincount(minlength=len(EVENTS))
    if not counts[0] or not counts[1:].sum() or not y[tune].any() or y[tune].all():
        raise ValueError("Need non-events and positive events, including tuning positives")
    rgb, q = data.rgb.to(args.device), data.state.to(args.device)
    best = None
    for epoch in range(args.forecast_epochs):
        net.train()
        for t in balanced_indices(y, train, generator).split(args.batch):
            optimizer.zero_grad(set_to_none=True)
            logits = net(*inputs(rgb, q, t.to(args.device)))
            loss = F.cross_entropy(logits, y[t].to(args.device))
            loss.backward()
            optimizer.step()
        logits = predict(net, rgb, q, tune, args.batch)
        key, shift, result = calibrate(logits, y[tune], counts, args.max_false_alarm)
        result['epoch'] = epoch + 1
        report(stage="forecast", **result)
        if best is None or key > best[0]:
            best = key, deepcopy(net.state_dict()), shift, result
    _, state, shift, result = best
    net.load_state_dict(state)
    # Fold calibration into the last layer for exactly the same scoring at rollout.
    with torch.no_grad():
        net.classifier[-1].bias.add_(shift.to(args.device))
    net.eval().requires_grad_(False)
    net.adapter.requires_grad_(True)
    return result
