"""019 §32 run 1b: the (σ, c) predictor alone on the loss tables (the approved decoupled stage).

Run: python -m gyrorestore.training.run -c gyrorestore.training.configs.s32.warmup_predictor
     -d runs/s32/predictor --device cuda --override paths.tables=DIR
Folds (gate 1): -c gyrorestore.training.configs.s32.warmup_predictor:get_config_fold_a (or _b).
"""

from __future__ import annotations

from ml_collections import ConfigDict

from gyrorestore.training.configs.s32 import base

STEPS = 4000  # not pre-registered: the user's choice, fixed by the §32 pre-registration commit
BATCH, BATCHES_PER_EPOCH = 32, 250


def get_config(fold: str = "none") -> ConfigDict:
    """The predictor on the interpolated table loss; RecipeNet and refiner frozen.

    fold: gate-1 band held out of training ("none", "a" or "b"); selection uses the val split,
        never the in-band held rows gate 1 scores.
    Returns: the stage config.
    """
    cfg = base.get_config()
    cfg.chain.mode = "predictor"
    cfg.finetune.freeze_modules = ["drunet", "recipe", "refiner"]
    cfg.loss.weights = {"image_l1": 0.0, "recipe_mse": 0.0, "table_l1": 1.0}
    cfg.metrics = [
        {"name": "params", "cls": f"{base.METRICS}:ParamStats", "params": {"key": "params_h"}}
    ]
    cfg.training.monitor = "val/loss/table_l1"
    tables = cfg.paths.get_ref("tables")
    cfg.data.train = base.legacy_train(
        "TableShards",
        {"root": tables, "split": "train", "fold": fold, "side": "outside"},
        BATCH,
        BATCHES_PER_EPOCH,
    )
    cfg.data.val = {
        "cls": f"{base.DATASETS}:TableShards",
        "params": {"root": tables, "split": "val", "fold": fold, "side": "outside"},
        "batch_size": 64,
    }
    base.budget(cfg, STEPS, BATCHES_PER_EPOCH)
    return cfg


def get_config_fold_a() -> ConfigDict:
    """Gate-1 fold a: k < 0.15 held out of training.

    Returns: the stage config.
    """
    return get_config("a")


def get_config_fold_b() -> ConfigDict:
    """Gate-1 fold b: k > 1.25 held out of training.

    Returns: the stage config.
    """
    return get_config("b")
