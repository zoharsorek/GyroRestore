#!/usr/bin/env python3
"""019 §16 runner: build the LightningModule, cache loaders and trainer from a get_config() module.

The cache comes from `head_cache.py --mode refiner` (ref_*.pt). Checkpoints (last.ckpt, each epoch)
go to data.persist or export.out; a run resumes from it. After fit: refiner.pt and merged.pt
(backbone state + refiner.*), val_curve.jsonl, and the phase-2 trigger. Exit 3 on GATE_PACE_FAIL.
Tags: PACE / GATE_PACE_FAIL, VAL, PHASE2, REFINER_DONE.

    python examples/refiner_run.py --config gyrorestore.training.configs.refiner_phase1 \
        --set data.cache=DIR export.out=DIR export.weights=s13A.pt export.drunet=DRUNET
"""

import argparse
import ast
import importlib
import json
import sys
from pathlib import Path

import lightning as L
import torch

sys.path.insert(0, str(Path(__file__).parent))
from head_cache import backbone  # noqa: E402

from gyrorestore.training.base import import_cls  # noqa: E402
from gyrorestore.training.callbacks import PaceGate, ValCurve, phase2_trigger  # noqa: E402
from gyrorestore.training.data import EpochSampler, RefinerCache  # noqa: E402


def override(cfg, assignment):
    """'a.b=value' (value parsed as a Python literal when it is one)."""
    key, value = assignment.split("=", 1)
    *path, last = key.split(".")
    for part in path:
        cfg = cfg[part]
    try:
        cfg[last] = ast.literal_eval(value)
    except (ValueError, SyntaxError):
        cfg[last] = value


def collate(items):
    return {k: torch.stack([item[k] for item in items]) for k in items[0]}


def loaders(cfg, epoch_fn=None):
    t = cfg.training
    train = RefinerCache(cfg.data.cache, val=False, augment=True)
    val = RefinerCache(cfg.data.cache, val=True, augment=False)
    make = lambda d, shuffle, fn: torch.utils.data.DataLoader(  # noqa: E731
        d, batch_size=t.batch, sampler=EpochSampler(len(d), shuffle, fn), collate_fn=collate,
        num_workers=t.workers, drop_last=shuffle,
    )  # fmt: skip
    return make(train, True, epoch_fn), make(val, False, None)


def run(cfg):
    L.seed_everything(0, workers=True)
    t, out = cfg.training, Path(cfg.export.out)
    ckpt_dir = Path(cfg.data.persist or out)
    holder = {}  # the train sampler's epoch = completed steps // steps per epoch (exact resume)
    train, val = loaders(cfg, lambda: holder["trainer"].global_step // len(train))
    module = import_cls(cfg.lightning_module)(cfg)
    gate = PaceGate(t.pace_start, t.pace_window, t.budget_hours)
    trainer = L.Trainer(
        max_steps=t.max_steps, max_epochs=t.stop_epochs or -1, gradient_clip_val=t.grad_clip,
        accelerator=t.accelerator,
        log_every_n_steps=25,  # validation once per epoch: mid-epoch checks break exact resume
        precision="bf16-mixed" if torch.cuda.is_available() else "32-true",
        default_root_dir=out, enable_progress_bar=False, num_sanity_val_steps=0,
        callbacks=[
            gate, ValCurve(ckpt_dir / "val_curve.jsonl"),
            L.pytorch.callbacks.ModelCheckpoint(  # runs last: last.ckpt at the stop epoch
                dirpath=ckpt_dir, save_last=True, save_top_k=1, every_n_epochs=1,
                save_on_train_epoch_end=True,
            ),
        ],
    )  # fmt: skip
    holder["trainer"] = trainer
    last = ckpt_dir / "last.ckpt"
    trainer.fit(module, train, val, ckpt_path=last if last.exists() else None)
    if gate.failed:
        raise SystemExit(3)
    out.mkdir(parents=True, exist_ok=True)
    refiner = {k: v.cpu() for k, v in module.model.state_dict().items()}
    torch.save(refiner, out / "refiner.pt")
    if cfg.export.drunet:
        e = cfg.export
        merged = backbone(e.backbone, e.weights, e.drunet, torch.device("cpu")).state_dict()
        torch.save(merged | {f"refiner.{k}": v for k, v in refiner.items()}, out / "merged.pt")
    curve = ckpt_dir / "val_curve.jsonl"
    if curve.exists():
        points = [
            (r["step"], r["val_psnr"]) for r in map(json.loads, curve.read_text().splitlines())
        ]
        print("PHASE2", json.dumps(phase2_trigger(points)), flush=True)
    print("REFINER_DONE", trainer.global_step, flush=True)
    return module, trainer


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True, help="module path exposing get_config()")
    parser.add_argument("--set", nargs="*", default=[], help="overrides, a.b=value")
    args = parser.parse_args(argv)
    cfg = importlib.import_module(args.config).get_config()
    for assignment in args.set:
        override(cfg, assignment)
    return run(cfg)


if __name__ == "__main__":
    main()  # exit 3 via SystemExit on GATE_PACE_FAIL
