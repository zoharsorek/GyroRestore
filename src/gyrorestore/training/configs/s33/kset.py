"""019 §33 pilot: the confidence-weighted kernel set into GyroDeblurNet's architecture.

arm_b: the published GyroDeblurNet frozen (eval, fp32); trained: RecipeNet (+ t_d scale), the set
encoder, Δ and the decoder KAMs (zero-initialised: step 0 is GyroDeblurNet B6-fair). arm_a: the
same architecture from a seeded random init, its field input zero. Both on the s32-fast packs
(500 train frames × 2 windows per epoch, the 102-frame val monitor); the curriculum ramps the
input-gyro error α 0 → 1 over the first 40 % of steps. RecipeNet warm-starts from the §32 fast
run's checkpoint (--ckpt, model.recipe.* only; its new scale head starts fresh).

Run: python -m gyrorestore.training.run -c gyrorestore.training.configs.s33.kset:arm_b
     -d runs/s33/arm_b --device cuda --ckpt RUN_RESUME_LAST.ckpt
     --override paths.frames=DIR paths.gyro=DIR training.cost_cap=...
"""

from __future__ import annotations

from pathlib import Path

from ml_collections import ConfigDict

from gyrorestore.training.configs.s32 import base
from gyrorestore.training.configs.s32.e2e import VAL_MONITOR
from gyrorestore.training.configs.s32.recipe_pretrain import FRAMES

MODULE = "gyrorestore.training.lightning_modules.kset_module:KernelSetLightningModule"
GDN = str(Path.home() / "thesis/weights/gdn_synth_epoch300.pt")
FRAMES_N, PER_FRAME, BATCH, EPOCHS, RAMP = 500, 2, 8, 4, 0.4
LR = {"recipe": 5e-4, "encoder": 1e-3, "restorer": 1e-3}
# arm B add-ons on the frozen GyroDeblurNet: Adam moves each zero-init weight ≈ lr per step; at
# 1e-3 the timing smoke's arm B fell 2.1 → 2.7 dB below GyroDeblurNet by steps 15 → 40 (2 dev-val
# frames, step 0 exact; auditor Q3, 3 Nov). The one pre-pilot LR change; warm-up in both arms.
LR_B = {"recipe": 5e-4, "encoder": 1e-4, "restorer": 1e-4}
WARMUP = 50  # optimizer steps, linear
LR_C = {"recipe": 5e-4}  # 019 §34 arm C: only RecipeNet trains (published GDN frozen, no add-on)
LR_D = {"recipe": 5e-4, "encoder": 1e-4, "dv": 1e-4}  # §34 arm D: the add-on at arm B's safe LR
CLIP, AUX_SHARE, AUX_BATCHES, WORKERS = 1.0, 0.1, 50, 4


def _config(arm: str, batch: int = BATCH, accumulate: int = 1) -> ConfigDict:
    """batch × accumulate = the effective batch (8 in both arms); the ramp and the aux calibration
    count micro-batches, so both scale with accumulate: the same share of training, same samples."""
    cfg = base.get_config()
    cfg.lightning_module = MODULE
    cfg.paths.frames = ""
    cfg.model = ConfigDict({"arm": arm, "recipe": {}, "encoder": {}, "gdn_checkpoint": GDN,
                            "init_seed": 0})  # fmt: skip
    cfg.loss.weights = {"image_l1": 1.0, "recipe_mse": 0.0, "td_nll": 0.0}
    cfg.metrics = [
        {"name": "psnr", "cls": f"{base.METRICS}:PSNR"},
        {"name": "explained", "cls": f"{base.METRICS}:VarianceExplained"},
    ]
    cfg.training.monitor = "val/loss/image_l1"
    cfg.training.load_prefixes = ["model.recipe."]
    cfg.training.fresh_prefixes = ["model.recipe.scale."]
    cfg.training.max_epochs = EPOCHS
    cfg.training.optim.param_groups = [
        {"modules": (f"model.{name}",), "lr": lr, "clip": CLIP, "name": name}
        for name, lr in {"A": LR, "B": LR_B, "C": LR_C, "D": LR_D}[arm].items()
    ]
    cfg.training.scheduler.warmup = WARMUP
    cfg.callbacks = [{
        "cls": "gyrorestore.training.callbacks.aux_weight:AuxWeightCalibration",
        "params": {"terms": ("recipe_mse",), "share": AUX_SHARE,
                   "batches": AUX_BATCHES * accumulate},  # fmt: skip
    }]  # fmt: skip
    frames, gyro = cfg.paths.get_ref("frames"), cfg.paths.get_ref("gyro")
    steps = FRAMES_N * PER_FRAME // batch
    cfg.training.accumulate_grad_batches = accumulate
    field = arm in ("B", "C", "D")  # C/D: the loader's even windows (field rebuilt in the model)
    cfg.data.train = {
        "cls": f"{FRAMES}:FramePatches",
        "params": {
            "root": frames,
            "split": "train",
            "gyro_root": gyro,
            "frames": FRAMES_N,
            "field": field,
        },  # fmt: skip
        "batch_size": batch,
        "batches_per_epoch": steps,
        "batch_sampler": {
            "cls": f"{FRAMES}:PatchSampler",
            "batch": batch,
            "steps": steps,
            "seed": 0,
            "per_frame": PER_FRAME,
            "ramp": round(RAMP * steps * EPOCHS) if arm in ("A", "B") else 0,  # C/D: no ramp
        },  # fmt: skip
    }
    cfg.data.val = {
        "cls": f"{FRAMES}:FramePatches",
        "params": {
            "root": frames,
            "split": "val",
            "gyro_root": gyro,
            "cases": VAL_MONITOR,
            "field": field,
        },  # fmt: skip
        "batch_size": batch,
    }
    cfg.data.num_workers = WORKERS
    return cfg


def arm_b() -> ConfigDict:
    return _config("B")


def arm_a() -> ConfigDict:
    """Batch 4 × accumulate 2 (auditor Q2, 3 Nov): OOM at batch 8 on the L4, peak 12.35 GiB at 4."""
    return _config("A", batch=4, accumulate=2)


def _dev(cfg: ConfigDict) -> ConfigDict:
    """Local mechanics only (never cite its numbers): 8 train / 4 val frames, 2 short epochs."""
    cfg.data.train.params.frames = 8
    cfg.data.train.batch_size = cfg.data.train.batch_sampler.batch = 2
    cfg.data.train.batches_per_epoch = cfg.data.train.batch_sampler.steps = 4
    cfg.data.train.batch_sampler.per_frame = 1
    cfg.data.train.batch_sampler.ramp = 4 if cfg.model.arm in ("A", "B") else 0
    cfg.data.val.params.cases = None
    cfg.data.val.params.frames = 4
    cfg.data.val.batch_size = 2
    cfg.callbacks[0]["params"]["batches"] = 2
    cfg.training.max_epochs = 2
    cfg.data.num_workers = 0
    return cfg


def dev_b() -> ConfigDict:
    return _dev(arm_b())


def dev_c() -> ConfigDict:
    return _dev(arm_c())


def dev_d() -> ConfigDict:
    return _dev(arm_d())


def _timing(arm: str) -> ConfigDict:
    """019 §33 GPU timing smoke: 40 steps at the pilot batch (160 frames × 2 windows, the ramp at
    40 %), then the full 102-frame val. Step time, set-build share, data_wait, peak memory."""
    cfg = _config(arm)
    frames, steps = 160, 40
    cfg.data.train.params.frames = frames
    cfg.data.train.batches_per_epoch = cfg.data.train.batch_sampler.steps = steps
    cfg.data.train.batch_sampler.ramp = round(RAMP * steps)
    cfg.callbacks[0]["params"]["batches"] = 10
    cfg.training.max_epochs = 1
    cfg.training.log_every_n_steps = 1
    return cfg


def timing_b() -> ConfigDict:
    return _timing("B")


def timing_a() -> ConfigDict:
    return _timing("A")


def arm_c() -> ConfigDict:
    """019 §34 step 2: RecipeNet → its corrected native field → the frozen published GDN."""
    return _config("C")


def arm_d() -> ConfigDict:
    """019 §34 step 3: RecipeNet + the PMA kernel set, both into the frozen GDN's native field."""
    return _config("D")


def get_config() -> ConfigDict:
    return arm_b()
