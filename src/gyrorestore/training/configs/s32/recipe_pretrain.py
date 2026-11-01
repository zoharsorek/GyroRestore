"""019 §32 task-level run, init stage: RecipeNet alone on recipe_mse (the simulator's free labels)
over the whole-frame records' inputs (train split only); its best checkpoint warm-starts e2e's
RecipeNet (load_prefixes).

Run: python -m gyrorestore.training.run -c gyrorestore.training.configs.s32.recipe_pretrain
     -d runs/s32/recipe --device cuda --override paths.frames=DIR
"""

from __future__ import annotations

from ml_collections import ConfigDict

from gyrorestore.training.configs.s32 import base
from gyrorestore.training.configs.s32.warmup_recipe import BATCH, BATCHES_PER_EPOCH, STEPS

FRAMES = "gyrorestore.training.datasets.frames"


def get_config() -> ConfigDict:
    """RecipeNet on SD-normalised recipe labels; predictor and refiner frozen (unused).

    Returns: the config.
    """
    cfg = base.get_config()
    cfg.paths.frames = ""
    cfg.chain.mode = "recipe"
    cfg.finetune.freeze_modules = ["drunet", "predictor", "refiner"]
    cfg.loss.weights = {"image_l1": 0.0, "recipe_mse": 1.0, "table_l1": 0.0}
    cfg.metrics = [{"name": "explained", "cls": f"{base.METRICS}:VarianceExplained"}]
    cfg.training.monitor = "val/loss/recipe_mse"
    cfg.training.val_image_pairs = None
    frames = cfg.paths.get_ref("frames")
    cfg.data.train = {
        "cls": f"{FRAMES}:FramePatches",
        "params": {"root": frames, "split": "train", "image": False},
        "batch_size": BATCH,
        "batches_per_epoch": BATCHES_PER_EPOCH,
    }
    cfg.data.val = {
        "cls": f"{FRAMES}:FramePatches",
        "params": {"root": frames, "split": "val", "image": False},
        "batch_size": 64,
    }
    base.budget(cfg, STEPS, BATCHES_PER_EPOCH)
    return cfg


FAST_STEPS = 1000  # e2e:fast's 500 frames: 64 passes, not 6,000 steps' 384 (auditor, 1 Nov)


def fast() -> ConfigDict:
    """recipe_pretrain for e2e:fast: FAST_STEPS steps of the same batch, the same early stop.

    Returns: the config.
    """
    cfg = get_config()
    cfg.callbacks = [c for c in cfg.callbacks if "EarlyStopping" not in c["cls"]]
    base.budget(cfg, FAST_STEPS, BATCHES_PER_EPOCH)
    return cfg
