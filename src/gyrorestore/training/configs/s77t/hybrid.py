"""019 §77t: GDN-capacity residual compensator arms G / E / C (reports/s77t-hybrid-*.md).

python -m gyrorestore.training.run -c gyrorestore.training.configs.s77t.hybrid:arm_e
     -d ~/thesis/weights/s77t-hybrid/E --device mps
"""

from __future__ import annotations

from ml_collections import ConfigDict

from gyrorestore.training.configs.s32.base import RUNNER, SCHEDULER

CACHE = "/Volumes/PortableSSD/Zohar Research/benchmarks/s77t-hybrid/cache"
GDN = "/Users/zoharsorek/thesis/weights/gdn_synth_epoch300.pt"
MODULE = "gyrorestore.training.lightning_modules.hybrid_module:HybridLightningModule"
DATA = "gyrorestore.training.datasets.hybrid_cache:HybridCache"
STEPS, PER_EPOCH, BATCH, WALL = 6000, 250, 8, "00:04:00:00"
LR, WARMUP, FLOOR, CLIP, PATIENCE = 2e-5, 200, 1e-7, 0.5, 6


def get_config(arm: str = "G") -> ConfigDict:
    cfg = ConfigDict()
    cfg.runner, cfg.lightning_module, cfg.seed = RUNNER, MODULE, 0
    cfg.model = ConfigDict({"arm": arm, "gdn_checkpoint": GDN})
    cfg.training = ConfigDict({
        "monitor": "val/loss/image_l1", "monitor_mode": "min", "save_top_k": 1,
        "last_every_n_epochs": 1, "loss_plot": False, "val_image_pairs": None,
        "max_epochs": STEPS // PER_EPOCH, "check_val_every_n_epoch": 1, "deterministic": "warn",
        "gradient_clip": CLIP, "cost_cap": None, "log_every_n_steps": 10,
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
        "num_workers": 2,
        "train": {"cls": DATA, "params": {"cache": CACHE, "split": "train"},
                  "batch_size": BATCH, "batches_per_epoch": PER_EPOCH},
        "val": {"cls": DATA, "params": {"cache": CACHE, "split": "val"}, "batch_size": BATCH},
    })  # fmt: skip
    cfg.eval = []
    return cfg


def arm_g() -> ConfigDict:
    return get_config("G")


def arm_e() -> ConfigDict:
    return get_config("E")


def arm_c() -> ConfigDict:
    return get_config("C")


def smoke() -> ConfigDict:
    """Local mechanics and s/step (arm E): 2 epochs × 5 steps (never cited)."""
    cfg = get_config("E")
    cfg.training.max_epochs = 2
    cfg.data.train.batches_per_epoch = 5
    return cfg
