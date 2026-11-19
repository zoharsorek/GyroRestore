"""019 §77y penalised Richardson–Lucy prox (moved from examples/s77y_prl.py, unchanged).

Per DPIR stage: min_{z ≥ 0} (1/s) Σ_M [Hz − y log Hz] + (β/2)‖z − v‖², solved by penalised EM
(De Pierro 1995) from z, until ‖Δz‖/‖z‖ < TOL or MAX_ITERS.
"""

import torch

TOL, MAX_ITERS, EPS = 1e-4, 500, 1e-6


def prl_stage(z, y, op, m3, v, beta, s, a):
    """One penalised-EM prox solve from z; returns the solution and the iteration count."""
    z, n = z.clamp_min(EPS), 0
    while n < MAX_ITERS:
        n += 1
        e = op.adjoint(m3 * y / op.forward(z).clamp_min(EPS))
        b = a / s - beta * v
        c = z * e / s
        root = torch.sqrt(b.square() + 4 * beta * c)
        # the positive root without cancellation: 2c/(b + √·) when b > 0 (small β: the RL limit)
        new = torch.where(b > 0, 2 * c / (b + root).clamp_min(EPS), (root - b) / (2 * beta))
        new = new.clamp_min(EPS)
        change = float((new - z).norm() / z.norm().clamp_min(EPS))
        z = new
        if change < TOL:
            break
    return z, n
