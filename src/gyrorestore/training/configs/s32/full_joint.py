"""019 §32 fully joint run (user decision 29 Oct): RecipeNet, predictor and refiner trained
together through the live, differentiable H′ (gyrorestore.hprime) on the image loss, each module
keeping its own term (recipe_mse, table_l1 anchors, 10 % of image_l1 at step 0).

Run: python -m gyrorestore.training.run -c gyrorestore.training.configs.s32.full_joint
     -d runs/s32/full_joint --device cuda --ckpt runs/s32/merged.ckpt
     --override paths.tables=DIR paths.gyro=DIR training.cost_cap=...
The warm start merges the three run-1 best checkpoints; the predictor's recipe input layer is new
(zero-initialised, so the warm-started predictor is unchanged at step 0).
User choices (019 §32): (a) the predictor reads the H maps plus RecipeNet's outputs (not detached);
(b) r1's value is on the live H′, its pose gradient cut; (c) table_l1 is a weak anchor, switched
off when the median live-vs-table gap exceeds 10 % for 2 consecutive val epochs.
"""

from __future__ import annotations

from gyrorestore.training.configs.s32 import base
from gyrorestore.training.configs.s32.joint import BATCH, BATCHES_PER_EPOCH, CG_STEPS, STEPS

ACCUMULATE = 1
LR = {"recipe": 5e-4, "predictor": 1e-4, "refiner": 2.5e-4}  # half of run 1's (warm-started)
CLIP = 1.0  # per-group max grad norm (not tuned: the pre-clip norms and clipped share are logged)
ANCHOR_SHARE, ANCHOR_BATCHES = 0.1, 50  # recipe_mse and table_l1: 10 % of image_l1 at step 0
TABLE_GAP, TABLE_GAP_EPOCHS = 0.1, 2  # pre-registered table_l1 switch-off (user choice (c))


def get_config():
    """image_l1 through the live chain plus the recipe_mse and table_l1 anchors; all heads train.

    Returns: the stage config.
    """
    cfg = base.get_config()
    cfg.chain.mode = "full_joint"
    cfg.chain.cg_steps = CG_STEPS
    cfg.model.predictor = {"recipe_dim": 10}
    cfg.finetune.freeze_modules = ["drunet"]
    cfg.training.fresh_prefixes = ["model.predictor.recipe."]
    # recipe_mse and table_l1 are set at step 0 by AuxWeightCalibration
    cfg.loss.weights = {"image_l1": 1.0, "recipe_mse": 0.0, "table_l1": 0.0}
    cfg.metrics = [
        {"name": "psnr", "cls": f"{base.METRICS}:PSNR"},
        {"name": "gain", "cls": f"{base.METRICS}:PSNRGain"},
        {"name": "params", "cls": f"{base.METRICS}:ParamStats", "params": {"key": "params_h"}},
        {"name": "explained", "cls": f"{base.METRICS}:VarianceExplained"},
        {"name": "pose_error", "cls": f"{base.METRICS}:PoseError"},
        {"name": "table_gap", "cls": f"{base.METRICS}:TableGap"},
    ]
    cfg.training.monitor = "val/loss/image_l1"
    cfg.training.accumulate_grad_batches = ACCUMULATE
    cfg.training.optim.param_groups = [
        {"modules": (f"model.{name}",), "lr": lr, "clip": CLIP, "name": name}
        for name, lr in LR.items()
    ]
    cfg.callbacks.append(
        {
            "cls": "gyrorestore.training.callbacks.aux_weight:AuxWeightCalibration",
            "params": {
                "terms": ("recipe_mse", "table_l1"),
                "share": ANCHOR_SHARE,
                "batches": ANCHOR_BATCHES,
            },  # fmt: skip
        }
    )
    cfg.callbacks.append(
        {
            "cls": "gyrorestore.training.callbacks.aux_weight:TableAnchorSwitch",
            "params": {"threshold": TABLE_GAP, "epochs": TABLE_GAP_EPOCHS},
        }
    )
    params = {"root": cfg.paths.get_ref("tables"), "fold": "none", "side": "outside",
              "inputs": "h", "image": True, "gyro_root": cfg.paths.get_ref("gyro")}  # fmt: skip
    cfg.data.train = {
        "cls": f"{base.DATASETS}:TableShards",
        "params": {**params, "split": "train"},
        "batch_size": BATCH,
        "batches_per_epoch": BATCHES_PER_EPOCH,
    }
    cfg.data.val = {
        "cls": f"{base.DATASETS}:TableShards",
        "params": {**params, "split": "val"},
        "batch_size": BATCH,
    }
    base.budget(cfg, STEPS, BATCHES_PER_EPOCH)
    return cfg
