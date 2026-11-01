"""019 §32 task-level run, the one arm (user, 30 Oct: "we're focusing in only one arm - a joint
one"; losses per task, not per component): RecipeNet → live H′ → (σ, c) predictor → implicit CG
→ frozen DRUNet → refiner, trained end to end on whole-frame records with patches drawn at load
time (datasets.frames: a 384² window, the loss on its central 256² where the live support stays
inside the window).

Losses: image_l1 (the task) + recipe_mse (calibration, 10 % of image_l1 at step 0). No tables.
Init: RecipeNet from recipe_pretrain (load_prefixes); the predictor's zero-initialised output at
(σ 25, c 0.35) (the best global cell on the P2 fit frames, reports/s30/fit_uniform.json); the
refiner from scratch (zero-initialised last conv: step 0 = DRUNet's output).

Run: python -m gyrorestore.training.run -c gyrorestore.training.configs.s32.e2e -d runs/s32/e2e
     --device cuda --ckpt runs/s32/recipe/checkpoints/best-*.ckpt
     --override paths.frames=DIR paths.gyro=DIR training.cost_cap=...
Dev loop (local, mechanics only): -c gyrorestore.training.configs.s32.e2e:dev
"""

from __future__ import annotations

from pathlib import Path

from ml_collections import ConfigDict

from gyrorestore.training.configs.s32 import base
from gyrorestore.training.configs.s32.recipe_pretrain import FRAMES

STEPS, BATCH, BATCHES_PER_EPOCH = 2000, 8, 100  # 16,000 sample-steps (the 019 cost basis)
# fixed val monitor subset (examples/s32_val_monitor.py: 96 seeded gyro groups + 6 light-heavy)
VAL_MONITOR = str(Path(__file__).parents[5] / "reports/s32/val_monitor.json")
CG_STEPS, INNER = 300, 256
SIGMA_MAX, INIT = 140.0, (25.0, 0.35)  # σ cap (GRID_SIGMA[6]); init cell (fit_uniform.json)
# recipe warm-started (half its run-1 rate, as full_joint); predictor, refiner fresh (run-1 rates)
LR = {"recipe": 5e-4, "predictor": 1e-3, "refiner": 5e-4}
CLIP = 1.0  # per-group max grad norm (not tuned: pre-clip norms and the clipped share are logged)
AUX_SHARE, AUX_BATCHES = 0.1, 50  # recipe_mse: 10 % of image_l1 at step 0 (auditor rule)
DEV_TRAIN, DEV_VAL, DEV_BATCH, DEV_BATCHES, DEV_EPOCHS = 300, 47, 4, 10, 3
FAST_FRAMES, FAST_PER_FRAME, FAST_EPOCHS = 500, 2, 4  # user, 1 Nov: 1,000 windows/epoch
FAST_WORKERS = 2  # serial cold loading: ≈14% data_wait at the step-100 gate (auditor, 1 Nov)


def get_config() -> ConfigDict:
    """The full run.

    Returns: the config.
    """
    cfg = base.get_config()
    cfg.paths.frames = ""  # whole-frame records (examples/s30_table.py --whole)
    cfg.chain.mode = "full_joint"
    cfg.chain.cg_steps = CG_STEPS
    cfg.chain.inner = INNER
    cfg.model.predictor = {"recipe_dim": 10, "sigma_max": SIGMA_MAX, "init": INIT, "valley": True}
    cfg.model.noise_map = True  # DRUNet's σ_u per pixel from the spatially varying H′ (user)
    # light survey (019 §32): 44.6 % of light-bearing train frames are surface-dominated (rule
    # ≥ 10 %), so the pre-registered change applies: the refiner loses its light channel
    cfg.model.refiner_light = False
    cfg.model.refiner = {**base.REFINER, "channels": base.REFINER["channels"] - 1}
    cfg.finetune.freeze_modules = ["drunet"]
    cfg.training.load_prefixes = ["model.recipe."]  # predictor and refiner start fresh
    cfg.loss.weights = {"image_l1": 1.0, "recipe_mse": 0.0, "table_l1": 0.0}
    cfg.loss.tables = False  # no table term: a batch carrying one fails closed
    cfg.metrics = [
        {"name": "psnr", "cls": f"{base.METRICS}:PSNR"},
        {"name": "params", "cls": f"{base.METRICS}:ParamStats", "params": {"key": "params_h"}},
        {"name": "explained", "cls": f"{base.METRICS}:VarianceExplained"},
        {"name": "pose_error", "cls": f"{base.METRICS}:PoseError"},
    ]
    cfg.training.monitor = "val/loss/image_l1"
    cfg.training.accumulate_grad_batches = 1  # a skipped non-finite step needs 1
    cfg.training.optim.param_groups = [
        {"modules": (f"model.{name}",), "lr": lr, "clip": CLIP, "name": name}
        for name, lr in LR.items()
    ]
    cfg.callbacks.append(
        {
            "cls": "gyrorestore.training.callbacks.aux_weight:AuxWeightCalibration",
            "params": {"terms": ("recipe_mse",), "share": AUX_SHARE, "batches": AUX_BATCHES},
        }
    )
    frames, gyro = cfg.paths.get_ref("frames"), cfg.paths.get_ref("gyro")
    cfg.data.train = {
        "cls": f"{FRAMES}:FramePatches",
        "params": {"root": frames, "split": "train", "gyro_root": gyro},
        "batch_size": BATCH,
        "batches_per_epoch": BATCHES_PER_EPOCH,
        "batch_sampler": {
            "cls": f"{FRAMES}:PatchSampler",
            "batch": BATCH,
            "steps": BATCHES_PER_EPOCH,
            "seed": 0,
        },
    }
    cfg.data.val = {
        "cls": f"{FRAMES}:FramePatches",
        "params": {"root": frames, "split": "val", "gyro_root": gyro, "cases": VAL_MONITOR},
        "batch_size": BATCH,
    }
    base.budget(cfg, STEPS, BATCHES_PER_EPOCH)
    return cfg


def fast() -> ConfigDict:
    """Fast iteration (user, 1 Nov): FAST_FRAMES train frames, each visited FAST_PER_FRAME times
    per epoch at fresh random windows, FAST_EPOCHS epochs, a fixed schedule (no early stop); the
    102-frame val monitor as in the full run.

    Returns: the config.
    """
    cfg = get_config()
    steps = FAST_FRAMES * FAST_PER_FRAME // BATCH
    cfg.data.train.params.frames = FAST_FRAMES
    cfg.data.train.batches_per_epoch = cfg.data.train.batch_sampler.steps = steps
    cfg.data.train.batch_sampler.per_frame = FAST_PER_FRAME
    cfg.callbacks = [c for c in cfg.callbacks if "EarlyStopping" not in c["cls"]]
    cfg.training.max_epochs = FAST_EPOCHS
    cfg.data.num_workers = FAST_WORKERS
    return cfg


def fast_step0() -> ConfigDict:
    """e2e:fast's step-0 reference (auditor, 1 Nov): validate the untrained chain (identity recipe =
    raw gyro, fresh predictor and refiner) on the val monitor, same seed and init as the run.

    Returns: the config.
    """
    cfg = fast()
    cfg.mode = "validate"
    return cfg


def dev() -> ConfigDict:
    """The local fast loop (mechanics and the monitors only; never cite its numbers): 300 train /
    47 val frames, small batches, 3 short epochs.

    Returns: the config.
    """
    cfg = get_config()
    cfg.data.train.params.frames = DEV_TRAIN
    cfg.data.train.batch_size = cfg.data.train.batch_sampler.batch = DEV_BATCH
    cfg.data.train.batches_per_epoch = cfg.data.train.batch_sampler.steps = DEV_BATCHES
    cfg.data.val.params.cases = None
    cfg.data.val.params.frames = DEV_VAL
    cfg.data.val.batch_size = DEV_BATCH
    cfg.callbacks = [c for c in cfg.callbacks if "EarlyStopping" not in c["cls"]]
    cfg.callbacks[0]["params"]["batches"] = 5  # AuxWeightCalibration
    cfg.training.max_epochs = DEV_EPOCHS
    return cfg
