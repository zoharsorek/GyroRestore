"""019 §77ab: PRL + learned residual + frozen pretrained DRUNet (reports/s77ab-*.md).

python -m gyrorestore.training.run -c gyrorestore.training.configs.s77ab.residual
     -d ~/thesis/weights/s77ab-residual/run --device cuda
Pool: S77W_POOL (the VM copy), default the SSD pool. Every training sample uses a perturbed-gyro
model operator H′ (perturb.sample, which keeps its own ~20% clean draws), as on real images.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

from ml_collections import ConfigDict

from gyrorestore.drunet import COLOR_CHECKPOINT_SHA256
from gyrorestore.training.configs.s32.base import DRUNET, RUNNER, SCHEDULER

POOL = os.environ.get("S77W_POOL", "/Volumes/PortableSSD/Zohar Research/benchmarks/s77p-prior/pool")
MODULE = "gyrorestore.training.lightning_modules.prl_residual_module:PrlResidualLightningModule"
DATA = "gyrorestore.training.datasets.exact_h:ExactHCrops"
STEPS, PER_EPOCH, WALL = 1500, 100, "00:05:00:00"  # optimizer steps (batch 1), val every 100
LR, WARMUP, CLIP, PATIENCE = 2e-4, 100, 0.5, 6


def get_config() -> ConfigDict:
    manifest = json.loads((Path(POOL) / "manifest.json").read_text())
    cfg = ConfigDict()
    cfg.runner, cfg.lightning_module, cfg.seed = RUNNER, MODULE, 0
    cfg.model = ConfigDict({
        "drunet": {"checkpoint": DRUNET, "sha256": COLOR_CHECKPOINT_SHA256},
        "head": {"width": 32, "encoder": (1, 1, 2, 2), "decoder": (1, 1, 1, 1), "middle": 2},
        "loss_inner": 192,
        # AB2 (auditor): fixed input scaling, field / F and (log σ_k − m)/s; F = p99 |field| over
        # 50 train samples (Random("s77ab-AB2")), m, s over the schedule at their median σ 0.0241
        "scale": (22.1654, -2.688, 0.6799),
    })  # fmt: skip
    cfg.training = ConfigDict({
        "monitor": "val/loss/image_l1", "monitor_mode": "min", "save_top_k": 1,
        "last_every_n_epochs": 1, "loss_plot": False, "val_image_pairs": None,
        "max_epochs": STEPS // PER_EPOCH, "check_val_every_n_epoch": 1, "deterministic": "warn",
        "gradient_clip": CLIP, "log_every_n_steps": 10,
        # CostGuard: spend stop just past the 5 h Timer (8.5 u); the step-100 projection gate is off
        # (it projects all 1500 steps, ≈15 u, and would stop a wall-capped run at step 100)
        "cost_cap": {"units": 8.7, "units_per_hour": 1.7, "gate_step": 10**9},
        "optim": {"cls": "torch.optim:AdamW", "lr": LR, "weight_decay": 0.0},
        "scheduler": {"cls": SCHEDULER, "warmup": WARMUP, "floor": 0.0},
    })  # fmt: skip
    cfg.callbacks = [
        {"cls": "lightning.pytorch.callbacks:Timer",
         "params": {"duration": WALL, "interval": "step"}},
        {"cls": "lightning.pytorch.callbacks:EarlyStopping",  # user, 17 Nov: patience
         "params": {"monitor": "val/loss/image_l1", "mode": "min", "patience": PATIENCE,
                    "min_delta": 1e-5}},
    ]  # fmt: skip
    data = {"pool": POOL, "consistent_share": 0.0, "perturbed_share": 1.0}
    cfg.data = ConfigDict({
        "num_workers": 0,  # ExactHCrops counts draws per item in-process
        "train": {"cls": DATA, "params": {**data, "cases": manifest["train"], "seed": 0},
                  "batch_size": 1, "batches_per_epoch": PER_EPOCH},
        "val": {"cls": DATA, "params": {**data, "cases": manifest["val"], "seed": 1,
                                        "fixed": True},
                "batch_size": 1},
    })  # fmt: skip
    cfg.eval = []
    return cfg


def smoke() -> ConfigDict:
    """Local mechanics and s/step: 2 epochs × 3 steps, 2 val crops (never cited)."""
    cfg = get_config()
    cfg.training.max_epochs = 2
    cfg.data.train.batches_per_epoch = 3
    cfg.data.val.params.cases = cfg.data.val.params.cases[:2]
    return cfg
