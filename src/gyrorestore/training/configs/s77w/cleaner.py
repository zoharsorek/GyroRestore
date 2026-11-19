"""019 §77w: observation cleaner y → H x (reports/s77w-cleaner-preregistration.md).

python -m gyrorestore.training.run -c gyrorestore.training.configs.s77w.cleaner
     -d ~/thesis/weights/s77w-cleaner/run --device cuda
The pool path is S77W_POOL (the VM's copy of the slim pack), default the SSD pool.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

from ml_collections import ConfigDict

from gyrorestore.training.configs.s32.base import RUNNER, SCHEDULER

POOL = os.environ.get("S77W_POOL", "/Volumes/PortableSSD/Zohar Research/benchmarks/s77p-prior/pool")
MODULE = "gyrorestore.training.lightning_modules.cleaner_module:CleanerLightningModule"
DATA = "gyrorestore.training.datasets.cleaner_pairs:CleanerPairs"
STEPS, PER_EPOCH, BATCH, WALL = 20000, 500, 8, "00:02:00:00"
LR, WARMUP, FLOOR, CLIP, PATIENCE = 4e-4, 500, 1e-6, 0.5, 6


def get_config() -> ConfigDict:
    manifest = json.loads((Path(POOL) / "manifest.json").read_text())
    cfg = ConfigDict()
    cfg.runner, cfg.lightning_module, cfg.seed = RUNNER, MODULE, 0
    cfg.model = ConfigDict({"width": 32, "encoder": (2, 2, 2, 2), "decoder": (1, 1, 1, 1),
                            "middle": 4})  # fmt: skip
    cfg.training = ConfigDict({
        "monitor": "val/loss/image_l1", "monitor_mode": "min", "save_top_k": 1,
        "last_every_n_epochs": 1, "loss_plot": False, "val_image_pairs": None,
        "max_epochs": STEPS // PER_EPOCH, "check_val_every_n_epoch": 1, "deterministic": "warn",
        "gradient_clip": CLIP, "cost_cap": None, "log_every_n_steps": 20,
        "optim": {"cls": "torch.optim:AdamW", "lr": LR, "weight_decay": 0.0},
        "scheduler": {"cls": SCHEDULER, "warmup": WARMUP, "floor": FLOOR},
    })  # fmt: skip
    cfg.callbacks = [
        {"cls": "lightning.pytorch.callbacks:Timer",
         "params": {"duration": WALL, "interval": "step"}},
        {"cls": "lightning.pytorch.callbacks:EarlyStopping",  # user, 17 Nov: patience
         "params": {"monitor": "val/loss/image_l1", "mode": "min", "patience": PATIENCE,
                    "min_delta": 1e-5}},
    ]  # fmt: skip
    cfg.data = ConfigDict({
        "num_workers": 4,
        "train": {"cls": DATA, "params": {"pool": POOL, "cases": manifest["train"], "seed": 0},
                  "batch_size": BATCH, "batches_per_epoch": PER_EPOCH},
        "val": {"cls": DATA, "params": {"pool": POOL, "cases": manifest["val"], "seed": 1,
                                        "fixed": True, "draws": 4},
                "batch_size": BATCH},
    })  # fmt: skip
    cfg.eval = []
    return cfg


def smoke() -> ConfigDict:
    """Local mechanics and s/step: 2 epochs × 5 steps (never cited)."""
    cfg = get_config()
    cfg.training.max_epochs = 2
    cfg.data.train.batches_per_epoch = 5
    cfg.data.num_workers = 2
    return cfg
