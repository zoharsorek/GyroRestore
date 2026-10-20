"""019 §16 phase 1: x_K-only refiner on 20k cached 256² crops of frozen §13 arm A, 30k steps."""

from ml_collections import ConfigDict


def get_config() -> ConfigDict:
    cfg = ConfigDict()
    cfg.lightning_module = "gyrorestore.training.refiner:RefinerLightningModule"
    cfg.model = ConfigDict({"width": 32, "encoder": (2, 2, 4), "decoder": (1, 1, 1), "middle": 4})
    cfg.losses = [{"name": "psnr", "cls": "gyrorestore.training.refiner:MaskedPSNRLoss",
                   "weight": 1.0, "params": {}}]  # fmt: skip
    cfg.training = ConfigDict()
    cfg.training.optim = ConfigDict({"cls": "torch.optim:AdamW", "lr": 1e-3, "weight_decay": 0.0})
    cfg.training.scheduler = ConfigDict(
        {"cls": "gyrorestore.training.base:WarmupCosine", "warmup": 1000, "floor": 1e-6}
    )
    cfg.training.max_steps = 30_000
    cfg.training.batch = 16
    cfg.training.workers = 4
    cfg.training.grad_clip = 1.0
    cfg.training.accelerator = "auto"
    cfg.training.budget_hours = float("inf")
    cfg.training.pace_start = 1000
    cfg.training.pace_window = 200
    cfg.training.stop_epochs = None  # tests: simulate a kill after this many epochs
    cfg.data = ConfigDict({"cache": "", "persist": ""})
    cfg.export = ConfigDict(
        {"out": "", "backbone": "a", "weights": "", "drunet": ""}
    )  # merged = backbone state + refiner.*
    return cfg
