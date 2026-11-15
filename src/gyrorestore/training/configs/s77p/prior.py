"""019 §77p pilot: current8 made trainable (Unrolled, exact-gyro H) on GyroDeblurNet's recipe.

Pool and splits: examples/s77p_prior.py pool → POOL/manifest.json (train / val ids; the excluded
id bands are logged there and in reports/s77p-prior-preregistration.md).

Run: python -m gyrorestore.training.run -c gyrorestore.training.configs.s77p.prior
     -d ~/thesis/weights/s77p-prior/pilot --device mps
"""

from __future__ import annotations

import json
from pathlib import Path

from ml_collections import ConfigDict

from gyrorestore.drunet import COLOR_CHECKPOINT_SHA256
from gyrorestore.training.configs.s32.base import DRUNET, RUNNER, SCHEDULER

POOL = "/Volumes/PortableSSD/Zohar Research/benchmarks/s77p-prior/pool"
MODULE = "gyrorestore.training.lightning_modules.unrolled_module:UnrolledLightningModule"
DATA = "gyrorestore.training.datasets.exact_h:ExactHCrops"
STEPS, PER_EPOCH, WALL = 2000, 100, "00:08:00:00"  # optimizer steps (batch 1), val every 100
LR_PRIOR, LR_SCHEDULE, WARMUP, CLIP = 1e-5, 1e-3, 50, 0.5


def get_config() -> ConfigDict:
    manifest = json.loads((Path(POOL) / "manifest.json").read_text())
    cfg = ConfigDict()
    cfg.runner, cfg.lightning_module, cfg.seed = RUNNER, MODULE, 0
    cfg.model = ConfigDict({
        "drunet": {"checkpoint": DRUNET, "sha256": COLOR_CHECKPOINT_SHA256},
        "iterations": 8, "cg_steps": 20, "bound": 4.0, "rtol": 1e-5, "loss_inner": 192,
    })  # fmt: skip
    cfg.training = ConfigDict({
        "monitor": "val/loss/image_l1", "monitor_mode": "min", "save_top_k": 1,
        "last_every_n_epochs": 1, "loss_plot": False, "val_image_pairs": None,
        "max_epochs": STEPS // PER_EPOCH, "check_val_every_n_epoch": 1, "deterministic": "warn",
        "gradient_clip": CLIP, "cost_cap": None, "log_every_n_steps": 10,
        "optim": {"cls": "torch.optim:AdamW", "lr": LR_PRIOR, "weight_decay": 0.0,
                  "param_groups": [{"modules": ("model.mlp",), "lr": LR_SCHEDULE},
                                   {"modules": ("model.prior",), "lr": LR_PRIOR}]},
        "scheduler": {"cls": SCHEDULER, "warmup": WARMUP, "floor": 0.0},
    })  # fmt: skip
    # the 8 h wall-clock cap (auditor, §77p ops): Lightning's Timer stops the fit gracefully
    cfg.callbacks = [{"cls": "lightning.pytorch.callbacks:Timer",
                      "params": {"duration": WALL, "interval": "step"}}]  # fmt: skip
    cfg.data = ConfigDict({
        "num_workers": 0,  # ExactHCrops counts draws per item in-process
        "train": {"cls": DATA, "params": {"pool": POOL, "cases": manifest["train"], "seed": 0},
                  "batch_size": 1, "batches_per_epoch": PER_EPOCH},
        "val": {"cls": DATA, "params": {"pool": POOL, "cases": manifest["val"], "seed": 1,
                                        "fixed": True, "consistent_share": 0.0},
                "batch_size": 1},
    })  # fmt: skip
    cfg.eval = []
    return cfg


def smoke() -> ConfigDict:
    """Local mechanics and s/step: 2 epochs × 5 steps, 2 val crops (never cited)."""
    cfg = get_config()
    cfg.training.max_epochs = 2
    cfg.data.train.batches_per_epoch = 5
    cfg.data.val.params.cases = cfg.data.val.params.cases[:2]
    return cfg
