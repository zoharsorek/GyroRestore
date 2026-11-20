"""019 §77ac: PRL + fine-tuned DRUNet (reports/s77ac-*.md). §77ab's config with the residual head
removed and the prior trained at §77p's prior lr; data, loss, stopping and caps unchanged.

python -m gyrorestore.training.run -c gyrorestore.training.configs.s77ac.finetune
     -d ~/thesis/weights/s77ac-prl-finetune/run --device cuda
"""

from __future__ import annotations

from ml_collections import ConfigDict

from gyrorestore.training.configs.s77ab import residual

LR = 1e-5  # §77p's prior lr (auditor AC1: no grid)


def get_config() -> ConfigDict:
    cfg = residual.get_config()
    cfg.model.head = None
    cfg.model.train_prior = True
    cfg.training.optim.lr = LR
    return cfg


def smoke() -> ConfigDict:
    """Local mechanics and s/step: 2 epochs × 3 steps, 2 val crops (never cited)."""
    cfg = residual.smoke()
    cfg.model.head = None
    cfg.model.train_prior = True
    cfg.training.optim.lr = LR
    return cfg
