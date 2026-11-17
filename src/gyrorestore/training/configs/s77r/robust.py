"""019 §77r: the §77p model plus a per-image robust head (σ_img, c = k σ_img), trained on the
§77p pool with a perturbed-gyro model operator H′ on 75% of samples (reports/s77r-*.md).

Warm start from the §77p checkpoint; the head starts at a = 0, k = 30 (w ≈ 1):
python -m gyrorestore.training.run -c gyrorestore.training.configs.s77r.robust
     -d ~/thesis/weights/s77r-robust/pilot --device mps
     --ckpt ~/thesis/weights/s77p-prior/pilot/checkpoints/best-step=001400.ckpt
"""

from __future__ import annotations

from ml_collections import ConfigDict

from gyrorestore.training.configs.s77p import prior

PERTURBED, LR_HEAD, WALL = 0.75, 1e-3, "00:10:00:00"


def get_config() -> ConfigDict:
    cfg = prior.get_config()
    cfg.model.robust = True
    cfg.training.fresh_prefixes = ("model.robust_head",)
    head = {"modules": ("model.robust_head",), "lr": LR_HEAD}
    cfg.training.optim.param_groups = [*cfg.training.optim.param_groups, head]
    cfg.callbacks[0]["params"]["duration"] = WALL
    cfg.data.train.params.perturbed_share = PERTURBED
    cfg.data.val.params.perturbed_share = PERTURBED  # fixed draws (seed 1), the same mixture
    return cfg


def smoke() -> ConfigDict:
    """Local mechanics and s/step: 2 epochs × 5 steps, 2 val crops (never cited)."""
    cfg = get_config()
    cfg.training.max_epochs = 2
    cfg.data.train.batches_per_epoch = 5
    cfg.data.val.params.cases = cfg.data.val.params.cases[:2]
    return cfg
