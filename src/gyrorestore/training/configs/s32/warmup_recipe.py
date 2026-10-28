"""019 §32 run 1a: RecipeNet alone on the recipe labels (the approved decoupled stage).

Run: python -m gyrorestore.training.run -c gyrorestore.training.configs.s32.warmup_recipe
     -d runs/s32/recipe --device cuda --override paths.tables=DIR
"""

from __future__ import annotations

from ml_collections import ConfigDict

from gyrorestore.training.configs.s32 import base

STEPS = 6000  # not pre-registered: the user's choice, fixed by the §32 pre-registration commit
BATCH, BATCHES_PER_EPOCH = 32, 250


def get_config() -> ConfigDict:
    """RecipeNet on SD-normalised recipe labels; predictor and refiner frozen.

    Returns: the stage config.
    """
    cfg = base.get_config()
    cfg.chain.mode = "recipe"
    cfg.finetune.freeze_modules = ["drunet", "predictor", "refiner"]
    cfg.loss.weights = {"image_l1": 0.0, "recipe_mse": 1.0, "table_l1": 0.0}
    cfg.metrics = [{"name": "explained", "cls": f"{base.METRICS}:VarianceExplained"}]
    cfg.training.monitor = "val/loss/recipe_mse"
    tables = cfg.paths.get_ref("tables")
    cfg.data.train = base.legacy_train(
        "InputsShards", {"root": tables, "split": "train"}, BATCH, BATCHES_PER_EPOCH
    )
    cfg.data.val = {
        "cls": f"{base.DATASETS}:InputsShards",
        "params": {"root": tables, "split": "val"},
        "batch_size": 64,
    }
    base.budget(cfg, STEPS, BATCHES_PER_EPOCH)
    cfg.eval = [
        {
            "name": "gate_r",
            "cls": base.EVALUATOR,
            "params": {
                "script": "examples/s31_recipe.py",
                "args": ["gate-r", "--data", "{paths.tables}", "--ckpt", "{ckpt}/recipe.pt",
                         "--record", "{out}/gate_r.json", "--restore", "--device", "{device}"],
                "record": "{out}/gate_r.json",
                "timeout_s": 1.5 * 0.5 * base.HOUR,
                "pass_key": "R_pass",
            },
        }
    ]  # fmt: skip
    return cfg
