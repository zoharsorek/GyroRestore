"""019 §32 run 2: predictor and refiner trained jointly through the 1-stage pipeline on H′.

Run: python -m gyrorestore.training.run -c gyrorestore.training.configs.s32.joint
     -d runs/s32/joint --device cuda --ckpt runs/s32/merged.ckpt --override paths.tables=DIR
The warm start merges the three run-1 best checkpoints (gyrorestore.training.merge.merge_heads).
RecipeNet is frozen (auditor (c)); H′ comes from examples/s32_hprime.py with the frozen RecipeNet.
"""

from __future__ import annotations

from ml_collections import ConfigDict

from gyrorestore.training.configs.s32 import base

STEPS = 2000
BATCH, BATCHES_PER_EPOCH = 8, 100
# Fixed CG iterations inside autograd (auditor); gates keep restore_pnp's stop rule. Measured
# 29 Oct on 24 real train crops (384², seeded crops of table_ids("train")[:24], draw 0) × 7 (σ, c)
# nodes incl. the grid edges: restore_pnp's own iterations to rtol 1e-5 · ‖rhs‖ were p50 37,
# p95 233, max 260 (0 unconverged at 300); share converged within K: 25 → 33 %, 50 → 74 %,
# 100 → 86 %, 200 → 89 %, 300 → 100 %. Only (σ 255, c 1) is slow (p50 214, max 260); both c 0.02
# edges converge by 45. K = 270 converges every measured crop with a 10-iteration margin.
CG_STEPS = 270
# Memory (29 Oct, CPU peak RSS of one joint training step above the post-build baseline, real
# DRUNet, real crops): K 10 → 2.4 GB, K 40 → 2.1 GB (batch 1, 37 poses); K 250 → 4.0 GB (batch 1,
# 195 poses = the max of 200 crops; p95 is 87) and 3.3 GB (batch 2, 195 + 111 poses). DRUNet's
# backward at 384² dominates, not the CG iterations. If BATCH × that exceeds the L4's 24 GB at the
# L4 timing, lower BATCH and raise ACCUMULATE (Lightning accumulate_grad_batches) to keep 8.
ACCUMULATE = 1
LR = {"predictor": 1e-4, "refiner": 2.5e-4}  # half of run 1's: a warm-started fine-tune
ANCHOR_SHARE, ANCHOR_BATCHES = 0.1, 50  # table_l1 weight: 10 % of image_l1 at step 0 (auditor)


def get_config() -> ConfigDict:
    """image_l1 through the chain on H′ plus the table_l1 anchor on H; RecipeNet frozen.

    Returns: the stage config.
    """
    cfg = base.get_config()
    cfg.chain.mode = "joint"
    cfg.chain.cg_steps = CG_STEPS
    cfg.finetune.freeze_modules = ["drunet", "recipe"]
    # table_l1 is set at step 0 by AuxWeightCalibration; recipe_mse is logged only
    cfg.loss.weights = {"image_l1": 1.0, "recipe_mse": 0.0, "table_l1": 0.0}
    cfg.metrics = [
        {"name": "psnr", "cls": f"{base.METRICS}:PSNR"},
        {"name": "gain", "cls": f"{base.METRICS}:PSNRGain"},
        {"name": "params", "cls": f"{base.METRICS}:ParamStats", "params": {"key": "params_hp"}},
    ]
    cfg.training.monitor = "val/loss/image_l1"
    cfg.training.accumulate_grad_batches = ACCUMULATE
    cfg.training.optim.param_groups = [
        {"modules": ("model.predictor",), "lr": LR["predictor"]},
        {"modules": ("model.refiner",), "lr": LR["refiner"]},
    ]
    cfg.callbacks.append(
        {
            "cls": "gyrorestore.training.callbacks.aux_weight:AuxWeightCalibration",
            "params": {"terms": ("table_l1",), "share": ANCHOR_SHARE, "batches": ANCHOR_BATCHES},
        }
    )
    tables = cfg.paths.get_ref("tables")
    params = {"root": tables, "fold": "none", "side": "outside", "inputs": "hp", "image": True}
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
