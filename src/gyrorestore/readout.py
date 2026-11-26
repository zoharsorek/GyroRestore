import torch

from .exposure import render, smooth, transpose


def features(y, g, h, *, render_fn=render, transpose_fn=transpose):
    pred, valid, ctx = render_fn(g, h)
    mask = valid.bool() & (y.amax(0) < 0.98)
    diff = (y - pred).clamp(-0.05, 0.05)
    total = transpose_fn(diff, mask, ctx)
    adj = total[:3] / total[3:].clamp_min(0.2)
    base = smooth(g, 2)
    a = torch.cat(
        [base, y.new_ones((1, *g.shape[1:]))]
        + [smooth(v, s) for v in (y - g, adj, g - base) for s in (2, 5)],
        0,
    )
    return torch.cat([a, a * base.mean(0), a * adj.abs().mean(0)], 0)
