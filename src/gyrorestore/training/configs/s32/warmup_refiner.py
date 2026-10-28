"""019 §32 run 1c: the e1 refiner on the adopted chain's samples (§27 approved recipe).

Run: python -m gyrorestore.training.run -c gyrorestore.training.configs.s32.warmup_refiner
     -d runs/s32/refiner --device cuda --override paths.chain=DIR
The chain samples come from examples/s31_chain.py samples --split train|val|held on the committed
reports/s32/chain_sample_ids.json (non-val, non-fit, non-P2-held frames; §32 decision 2).
"""

from __future__ import annotations

from ml_collections import ConfigDict

from gyrorestore.training.configs.s32 import base

STEPS = 2000  # §27 approved pilot (537b8b3 / eaf7186)
BATCH, BATCHES_PER_EPOCH, CROP = 16, 200, 256
FRAME = (720, 1280)  # S frame size (the chain samples are full frames)


def get_config() -> ConfigDict:
    """The refiner on cached (s1, z1, r1) crops, L1 to sharp; RecipeNet and predictor frozen.

    Returns: the stage config.
    """
    cfg = base.get_config()
    cfg.chain.mode = "refiner"
    cfg.finetune.freeze_modules = ["drunet", "recipe", "predictor"]
    cfg.loss.weights = {"image_l1": 1.0, "recipe_mse": 0.0, "table_l1": 0.0}
    cfg.metrics = [
        {"name": "psnr", "cls": f"{base.METRICS}:PSNR"},
        {"name": "gain", "cls": f"{base.METRICS}:PSNRGain"},
    ]
    cfg.training.monitor = "val/loss/image_l1"
    cfg.training.optim.lr = 5e-4
    chain = cfg.paths.get_ref("chain")
    cfg.data.train = {
        "cls": f"{base.DATASETS}:RefinerCrops",
        "params": {"root": chain, "split": "train", "crop": CROP},
        "batch_size": BATCH,
        "batches_per_epoch": BATCHES_PER_EPOCH,
        "batch_sampler": {
            "cls": f"{base.DATASETS}:RefinerLegacySampler",
            "batch": BATCH,
            "steps": BATCHES_PER_EPOCH,
            "height": FRAME[0],
            "width": FRAME[1],
            "crop": CROP,
            "seed": 0,
        },
    }
    cfg.data.val = {
        "cls": f"{base.DATASETS}:RefinerCrops",
        "params": {"root": chain, "split": "val", "crop": CROP},
        "batch_size": 1,
    }
    base.budget(cfg, STEPS, BATCHES_PER_EPOCH)
    cfg.eval = [
        {
            "name": "refiner_gate",
            "cls": base.EVALUATOR,
            "params": {
                "script": "examples/r27_refiner.py",
                "args": ["gate", "--data", "{paths.chain}", "--ckpt", "{ckpt}/refiner/last.pt",
                         "--record", "{out}/refiner_gate.json"],
                "record": "{out}/refiner_gate.json",
                "timeout_s": 1.5 * 0.25 * base.HOUR,
                "pass_key": "clean_no_harm_pass",
                "device_first": True,
            },
        }
    ]  # fmt: skip
    return cfg
