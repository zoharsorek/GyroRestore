"""019 §32 shared config: the chain model, data paths, selection and training defaults.

Stage configs import get_config() from here and set mode, freezing, loss weights, data and budget.
Paths are references: override them once (paths.tables=..., paths.chain=...) for every stage.
"""

from __future__ import annotations

from pathlib import Path

from ml_collections import ConfigDict

from gyrorestore.drunet import COLOR_CHECKPOINT_SHA256

MODULE = "gyrorestore.training.lightning_modules.chain_module:ChainLightningModule"
RUNNER = "gyrorestore.training.runners.training_runner:run"
DATASETS = "gyrorestore.training.datasets.chain"
METRICS = "gyrorestore.training.metrics.chain"
SCHEDULER = "gyrorestore.training.base:WarmupCosine"
DRUNET = str(Path.home() / "thesis/weights/drunet_color.pth")
# examples/r27_refiner.py ARCH1, the §27 e1 refiner (11 input channels)
REFINER = {"width": 16, "encoder": (1, 1, 2), "decoder": (1, 1, 1), "middle": 2, "channels": 11}
PATIENCE = 6  # validation epochs without improvement before early stopping
EVALUATOR = "gyrorestore.training.evaluation.script:ScriptEvaluator"
HOUR = 3600.0


def get_config() -> ConfigDict:
    """Shared §32 settings; not a runnable experiment on its own (no mode, data or budget).

    Returns: the base ConfigDict.
    """
    cfg = ConfigDict()
    cfg.runner = RUNNER
    cfg.lightning_module = MODULE
    cfg.seed = 0
    cfg.paths = ConfigDict({"tables": "", "chain": "", "gyro": ""})  # gyro: GyroBlur-Synth dir
    cfg.model = ConfigDict(
        {
            "recipe": {},
            "predictor": {},
            "refiner": REFINER,
            "drunet": {"checkpoint": DRUNET, "sha256": COLOR_CHECKPOINT_SHA256},
            "init_seed": 0,
        }
    )
    cfg.chain = ConfigDict({"mode": "", "cg_steps": 300})
    cfg.loss = ConfigDict({"weights": {"image_l1": 0.0, "recipe_mse": 0.0, "table_l1": 0.0}})
    cfg.finetune = ConfigDict({"freeze_modules": ["drunet"]})
    cfg.metrics = []
    cfg.training = ConfigDict(
        {
            "monitor": "",
            "monitor_mode": "min",
            "save_top_k": 1,
            "last_every_n_epochs": 1,  # the safety last.ckpt (best is kept besides)
            "loss_plot": True,  # <run>/loss.html (Bokeh)
            "val_image_pairs": {"every_n_epochs": 1, "count": 16},  # <run>/val_images
            "max_epochs": 1,
            "check_val_every_n_epoch": 1,
            "deterministic": "warn",
            "gradient_clip": None,
            # {"units": cap, "units_per_hour": rate}: the user's number; a CUDA run refuses None
            "cost_cap": None,
            "log_every_n_steps": 50,
            "optim": {"cls": "torch.optim:AdamW", "lr": 1e-3, "weight_decay": 1e-4},
            "scheduler": {"cls": SCHEDULER, "warmup": 0, "floor": 0.0},
        }
    )
    cfg.callbacks = []
    cfg.data = ConfigDict({"num_workers": 0})
    cfg.eval = []
    return cfg


def budget(cfg: ConfigDict, steps: int, batches_per_epoch: int) -> None:
    """Express a step budget as epochs of a fixed batch count, and stop early on the monitor.

    cfg: the stage config (training.monitor set).
    steps: total optimizer steps.
    batches_per_epoch: train batches between validations.
    """
    if steps % batches_per_epoch:
        raise ValueError(f"{steps} steps is not a whole number of {batches_per_epoch}-batch epochs")
    cfg.training.max_epochs = steps // batches_per_epoch
    cfg.callbacks.append(
        {
            "cls": "lightning.pytorch.callbacks:EarlyStopping",
            "params": {
                "monitor": cfg.training.monitor,
                "mode": cfg.training.monitor_mode,
                "patience": PATIENCE,
            },
        }
    )


def legacy_train(dataset: str, params: dict, batch: int, batches_per_epoch: int) -> dict:
    """A train stage replaying the pre-§32 trainers' index stream (so run 1 reproduces them).

    dataset: class name in the chain datasets module.
    params: its constructor arguments.
    batch: batch size.
    batches_per_epoch: batches per epoch.
    Returns: the data.train spec.
    """
    return {
        "cls": f"{DATASETS}:{dataset}",
        "params": params,
        "batch_size": batch,
        "batches_per_epoch": batches_per_epoch,
        "batch_sampler": {
            "cls": f"{DATASETS}:RandintBatchSampler",
            "batch": batch,
            "steps": batches_per_epoch,
            "seed": 0,
        },
    }
