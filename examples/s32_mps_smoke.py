#!/usr/bin/env python3
"""019 §32 local full-scale MPS smoke (30 Oct; MECHANICS ONLY, no trend cited).

The production full_joint config (batch 8, 100 batches/epoch, CG cap 300, every loss, metric and
callback) for 2 epochs on the local Phase A records (they repeat), plus what the auditor asked:
per-step time, peak MPS memory, a one-step resume check from the epoch-1 last.ckpt, and an
MPS-vs-CPU spot check at the final weights (x_hat, loss terms, CG counts; MPS run twice).
Run: caffeinate -i .venv/bin/python -u examples/s32_mps_smoke.py OUT TABLES INIT [--half]
--tiny: 2 steps of batch 2 per epoch (dry run of the driver).
--half: batch 4 × accumulate 2 (the pre-registered fallback if batch 8 runs out of memory).
"""

from __future__ import annotations

import argparse
import json
import shutil
import threading
import time
from pathlib import Path

import lightning as L
import torch

from gyrorestore.training.config import apply_overrides, load_config
from gyrorestore.training.dataloaders import build_dataloaders
from gyrorestore.training.datasets import build_datasets
from gyrorestore.training.runners import training_runner

CONFIG = "gyrorestore.training.configs.s32.full_joint"
GYRO = Path(__file__).parents[1] / "data/GyroBlur-Synth"
EPOCHS = 2


def snapshot(trainer: L.Trainer, module: L.LightningModule) -> dict:
    """Trainable weights, per-group lr and the optimizer's step count."""
    skip = tuple(module.checkpoint_excluded)
    opt = trainer.optimizers[0]
    steps = {float(s["step"]) for s in opt.state.values() if "step" in s}
    return {
        "weights": {
            k: v.detach().cpu().clone()
            for k, v in module.state_dict().items()
            if not k.startswith(skip)
        },  # fmt: skip
        "lr": [g["lr"] for g in opt.param_groups],
        "optimizer_steps": sorted(steps),
        "global_step": trainer.global_step,
    }


class Probe(L.Callback):
    """Main run: per-step seconds; a copy of last.ckpt as written at the end of epoch 0; the
    state after the first step of epoch 1. Resume run (stop=True): that state, then stop."""

    def __init__(self, out: str, per_epoch: int, stop: bool = False):
        self.out, self.per_epoch, self.stop = Path(out), per_epoch, stop
        self.times: list[float] = []

    def on_train_batch_start(self, *_):
        self.tick = time.perf_counter()

    def on_train_epoch_start(self, trainer, *_):
        if trainer.current_epoch == 1 and not self.stop:
            last = Path(trainer.default_root_dir) / "checkpoints/last.ckpt"
            shutil.copy(last, self.out / "last_epoch0.ckpt")

    def on_train_batch_end(self, trainer, pl_module, *_):
        self.times.append(time.perf_counter() - self.tick)
        print("STEP", json.dumps({"step": trainer.global_step, "s": self.times[-1]}), flush=True)
        if trainer.global_step == self.per_epoch + 1:
            name = "resumed_step.pt" if self.stop else "continuous_step.pt"
            torch.save(snapshot(trainer, pl_module), self.out / name)
            trainer.should_stop = trainer.should_stop or self.stop
        (self.out / ("resume_times.json" if self.stop else "step_times.json")).write_text(
            json.dumps(self.times)
        )


class PeakMemory(threading.Thread):
    """Samples the MPS driver's allocation every 0.5 s."""

    def __init__(self):
        super().__init__(daemon=True)
        self.peak, self.running = 0, True

    def run(self):
        while self.running:
            self.peak = max(self.peak, torch.mps.driver_allocated_memory())
            time.sleep(0.5)


def config(args, out: Path, stop: bool):
    cfg = load_config(CONFIG)
    overrides = [f"paths.tables={args.tables}", f"paths.gyro={GYRO}",
                 f"training.max_epochs={EPOCHS}"]  # fmt: skip
    if args.tiny:  # a minutes-long dry run of this driver's piping, before the real smoke
        overrides += ["data.train.batch_size=2", "data.train.batches_per_epoch=2",
                      "callbacks.0.params.batches=2"]  # fmt: skip
    if args.half:
        overrides += ["data.train.batch_size=4", "training.accumulate_grad_batches=2",
                      "data.train.batches_per_epoch=200"]  # fmt: skip
    cfg = apply_overrides(cfg, overrides)
    per_epoch = cfg.data.train.batches_per_epoch // cfg.training.accumulate_grad_batches
    cfg.callbacks.append(
        {"cls": "__main__:Probe", "params": {"out": str(out), "per_epoch": per_epoch, "stop": stop}}
    )
    return cfg


def spot_check(cfg, ckpt: Path) -> dict:
    """One full_joint forward + image_l1 backward on the val record at `ckpt`'s weights: CPU,
    then MPS twice (auditor, 30 Oct): x_hat max/mean |Δ| MPS vs CPU and MPS vs MPS, every raw
    loss term's relative gap, and the CG forward/refine/adjoint iteration counts per solve."""
    module = training_runner.build_lightning_module(cfg)
    state = torch.load(ckpt, map_location="cpu", weights_only=False)["state_dict"]
    training_runner.load_weights(module, state, module.checkpoint_excluded)
    runs = []
    for device in ("cpu", "mps", "mps"):
        loader = build_dataloaders(build_datasets(cfg), cfg.data, int(cfg.seed))["val"]
        batch = next(iter(loader)).to(device)
        module.to(device).eval()
        module.zero_grad(set_to_none=True)
        module.model.cg_stats.clear()
        out = module.outputs(batch)
        terms = module.loss_fns["chain"](out, batch)
        terms["image_l1"].backward()
        keys = ("forward_iters", "refine_iters", "adjoint_iters")
        cg = [[int(st.get(k, -1)) for k in keys] for st in module.model.cg_stats]
        x_hat, values = out["x_hat"].detach().cpu(), {k: float(v) for k, v in terms.items()}
        runs.append({"x_hat": x_hat, "terms": values, "cg": cg})
    cpu, mps, again = runs

    def gap(a, b):
        d = (a["x_hat"] - b["x_hat"]).abs()
        rel = {k: abs(a["terms"][k] - b["terms"][k]) / max(abs(b["terms"][k]), 1e-12)
               for k in b["terms"]}  # fmt: skip
        cg = max((abs(x - y) for p, q in zip(a["cg"], b["cg"], strict=True)
                  for x, y in zip(p, q, strict=True)), default=0)  # fmt: skip
        return {"max_abs": float(d.max()), "mean_abs": float(d.mean()),
                "loss_rel": rel, "cg_max_iter_gap": cg}  # fmt: skip

    return {"mps_vs_cpu": gap(mps, cpu), "mps_vs_mps": gap(again, mps),
            "cg_cpu": cpu["cg"], "cg_mps": [mps["cg"], again["cg"]],
            "terms_cpu": cpu["terms"]}  # fmt: skip


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("tables", type=Path)
    p.add_argument("init", type=Path, help="warm start (weights only)")
    p.add_argument("--half", action="store_true")
    p.add_argument("--tiny", action="store_true", help="driver dry run (2 steps/epoch)")
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    record = {"half": args.half}

    memory = PeakMemory()
    memory.start()
    tick = time.perf_counter()
    cfg = config(args, args.out, stop=False)
    run = training_runner.run(cfg, args.out / "run", device="mps", ckpt_path=str(args.init))
    memory.running = False
    times = json.loads((args.out / "step_times.json").read_text())
    record |= {
        "fit_s": time.perf_counter() - tick,
        "peak_mps_bytes": memory.peak,
        "resources": run["resources"],
        "selection": run["selection"],
        "s_per_step_median": sorted(times)[len(times) // 2],
        "steps": len(times),
    }

    resumed_dir = args.out / "resume"
    training_runner.run(config(args, args.out, stop=True), resumed_dir, device="mps",
                        resume=True, ckpt_path=str(args.out / "last_epoch0.ckpt"))  # fmt: skip
    a = torch.load(args.out / "continuous_step.pt", weights_only=False)
    b = torch.load(args.out / "resumed_step.pt", weights_only=False)
    gap = max(float((a["weights"][k] - b["weights"][k]).abs().max()) for k in a["weights"])
    record["resume"] = {"global_step": [a["global_step"], b["global_step"]],
                        "lr_equal": a["lr"] == b["lr"], "lr": a["lr"],
                        "optimizer_steps": [a["optimizer_steps"], b["optimizer_steps"]],
                        "max_abs_weight_gap": gap}  # fmt: skip

    record["spot_check"] = spot_check(cfg, Path(run["selection"]["last_path"]))
    (args.out / "smoke.json").write_text(json.dumps(record, indent=1, default=str) + "\n")
    print("SMOKE_DONE", json.dumps(record, default=str), flush=True)


if __name__ == "__main__":
    main()
