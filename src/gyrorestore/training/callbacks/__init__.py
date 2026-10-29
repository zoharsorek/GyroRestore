"""Training callbacks: the always-on checkpoint, the builder, and the 019 §15-§17 callbacks."""

import json
import time
from pathlib import Path
from typing import Any

import lightning as L
import numpy as np
import torch
from scipy import stats


class PaceGate(L.Callback):
    """s/step over `window` steps from the first step >= `start` (in this process); projected
    full-run hours > budget -> GATE_PACE_FAIL, stop at the next epoch boundary (last.ckpt is
    saved there, so a resume is exact). Always prints PACE."""

    def __init__(self, start: int, window: int, budget_hours: float):
        self.start, self.window, self.budget = start, window, budget_hours
        self.mark, self.failed = None, False

    def on_train_batch_end(self, trainer, *_):
        step = trainer.global_step
        if self.mark is None and step >= self.start:
            self.mark = (step, time.perf_counter())
        elif self.mark and self.mark[0] >= 0 and step - self.mark[0] >= self.window:
            s_step = (time.perf_counter() - self.mark[1]) / (step - self.mark[0])
            total = trainer.estimated_stepping_batches
            pace = {"stage": "train", "step": step, "s_per_step": s_step,
                    "projected_h": s_step * total / 3600, "budget_h": self.budget}  # fmt: skip
            print("PACE", json.dumps(pace), flush=True)
            if trainer.logger:
                trainer.logger.log_metrics({f"pace/{k}": v for k, v in pace.items()
                                            if isinstance(v, float)}, step)  # fmt: skip
            self.mark = (-1, 0.0)  # measured once
            if pace["projected_h"] > self.budget:
                print("GATE_PACE_FAIL", json.dumps(pace), flush=True)
                self.failed = True

    def on_train_epoch_end(self, trainer, *_):
        trainer.should_stop = trainer.should_stop or self.failed


class CostCapError(RuntimeError):
    """The projected run cost passed the user's unit cap (fail closed; checkpoints so far kept)."""


class CostGuard(L.Callback):
    """019 §32 auditor: every `every` steps after `burn_in`, project the fit's cost as
    elapsed + (elapsed / steps) × remaining steps, in units at `units_per_hour`; abort when it
    exceeds `cap_units`. Prints COST each check. Covers the fit (validation included), not the
    post-fit test/eval."""

    def __init__(self, cap_units: float, units_per_hour: float, burn_in: int = 20, every: int = 10):
        if cap_units <= 0 or units_per_hour <= 0:
            raise ValueError("cost cap and unit rate must be positive")
        self.cap, self.rate, self.burn_in, self.every = cap_units, units_per_hour, burn_in, every
        self.start: float | None = None

    def on_train_start(self, trainer, *_):
        self.start = time.perf_counter()

    def on_train_batch_end(self, trainer, *_):
        step = trainer.global_step
        if step < self.burn_in or step % self.every:
            return
        elapsed = (time.perf_counter() - self.start) / 3600
        total = trainer.estimated_stepping_batches
        projected = elapsed * max(total, step) / step * self.rate
        cost = {"step": step, "elapsed_h": elapsed, "projected_units": projected,
                "cap_units": self.cap}  # fmt: skip
        print("COST", json.dumps(cost), flush=True)
        if projected > self.cap:
            raise CostCapError(f"projected {projected:.1f} units > cap {self.cap} at step {step}")


class ValCurve(L.Callback):
    """Appends (step, val/psnr) per validation to `path` (JSON lines), for the phase-2 trigger."""

    def __init__(self, path: Path):
        self.path = Path(path)

    def on_validation_epoch_end(self, trainer, *_):
        if trainer.sanity_checking or "val/psnr" not in trainer.callback_metrics:
            return
        self.path.parent.mkdir(parents=True, exist_ok=True)
        row = {"step": trainer.global_step, "val_psnr": float(trainer.callback_metrics["val/psnr"])}
        with open(self.path, "a") as f:
            f.write(json.dumps(row) + "\n")
        print("VAL", json.dumps(row), flush=True)


def phase2_trigger(points: list[tuple[int, float]], tail: float = 0.2, gain: float = 0.05) -> dict:
    """§16 (c1): over the last `tail` of the steps, the OLS-fitted held-out PSNR rise across the
    window is >= `gain` dB AND the slope's 95% CI low > 0 -> phase 2 is warranted."""
    points = sorted(dict(points).items())  # a mid-epoch resume may re-log a step: keep the last
    last = points[-1][0]
    window = [(s, v) for s, v in points if s >= last * (1 - tail)]
    if len(window) < 3:
        return {"trigger": False, "points": len(window), "reason": "fewer than 3 points"}
    s, v = np.array(window, dtype=float).T
    fit = stats.linregress(s, v)
    low = float(fit.slope - stats.t.ppf(0.975, len(s) - 2) * fit.stderr)
    rise = fit.slope * (s[-1] - s[0])
    trigger = bool(rise >= gain and low > 0)
    return {"trigger": trigger, "points": len(window), "rise_db": float(rise), "slope_ci_low": low}


class MonitorEval(L.Callback):
    """019 §17 monitor (psistar PeriodicTestCallback style): every `every_n_epochs`, the refiner
    on cached frozen-backbone outputs of S dev150 (psnr/ssim, paper convention) and of the 20
    GyroBlur-Real monitor scenes (niqe_matlab/topiq_nr if pyiqa is installed, and the reblur
    rms ||H x - y|| on support). Monitor only: never used for selection or stopping."""

    def __init__(self, s_cache: Path | None, r_cache: Path | None, every_n_epochs: int = 1):
        self.s = torch.load(s_cache, weights_only=False) if s_cache else []
        self.r = torch.load(r_cache, weights_only=False) if r_cache else []
        self.every = every_n_epochs
        self.iqa = None

    def on_validation_epoch_end(self, trainer, pl_module):
        if trainer.sanity_checking or self.every <= 0 or (trainer.current_epoch + 1) % self.every:
            return
        from gyrorestore.benchmark import gyroblur_metrics
        from gyrorestore.operator import MotionBlur

        model, device, was = pl_module.model, pl_module.device, pl_module.training
        model.eval()
        out = {}
        with torch.no_grad():
            if self.s:
                rows = [gyroblur_metrics(model(c["x_k"].float().to(device)[None])[0].float().cpu(),
                                         c["x"]) for c in self.s]  # fmt: skip
                out |= {"monitor_s/psnr": np.mean([r["psnr_db"] for r in rows]),
                        "monitor_s/ssim": np.mean([r["ssim"] for r in rows])}  # fmt: skip
            if self.r:
                scores = {"reblur": [], **{m: [] for m in self.metrics(device)}}
                for c in self.r:
                    x = model(c["x_k"].float().to(device)[None])[0].float().clamp(0, 1)
                    op = MotionBlur(c["h"].to(device), c["w"].to(device), tuple(x.shape[-2:]))
                    y, m = c["y"].to(device), c["support"].to(device)[None].expand(3, -1, -1)
                    scores["reblur"].append(float(((op.forward(x) - y) * m).square().sum()
                                                  .div(m.sum()).sqrt()))  # fmt: skip
                    t = ((x ** (1 / 2.2)) * 255).to(torch.uint8).float().div(255)[None]  # B6's save
                    for name, f in self.metrics(device).items():
                        scores[name].append(float(f(t.to(self.iqa_device))))
                out |= {f"monitor_r/{k}": float(np.mean(v)) for k, v in scores.items()}
        model.train(was)
        for k, v in out.items():
            pl_module.log(k, float(v))
        print(
            "MONITOR",
            json.dumps({"step": trainer.global_step} | {k: float(v) for k, v in out.items()}),
            flush=True,
        )

    def metrics(self, device):
        if self.iqa is None:
            # NIQE-MATLAB runs in float64, which MPS lacks: NR metrics on CPU unless CUDA
            self.iqa_device = device if device.type == "cuda" else torch.device("cpu")
            try:
                import pyiqa

                names = (("niqe", "niqe_matlab"), ("topiq", "topiq_nr"))
                self.iqa = {n: pyiqa.create_metric(m, device=self.iqa_device) for n, m in names}
            except ImportError:
                self.iqa = {}  # NR metrics need pyiqa (installed on the VM)
        return self.iqa


def default_checkpoint(experiment_dir: Path, training: Any) -> L.Callback:
    """The always-on checkpoint: best by `training.monitor` (min by default), plus last.

    experiment_dir: run directory; checkpoints go to experiment_dir/checkpoints.
    training: config.training (monitor, monitor_mode, save_top_k).
    Returns: a ModelCheckpoint.
    """
    from lightning.pytorch.callbacks import ModelCheckpoint

    return ModelCheckpoint(
        dirpath=str(Path(experiment_dir) / "checkpoints"),
        filename="best-{step:06d}",
        save_last=True,
        save_top_k=training.get("save_top_k", 1),
        monitor=training.monitor,
        mode=training.get("monitor_mode", "min"),
    )


def build_callbacks(config: Any, experiment_dir: Path) -> list[L.Callback]:
    """The default checkpoint, then every config.callbacks entry {cls, params, enabled_if}.

    config: the experiment config; `enabled_if` names a boolean in config.training.
    experiment_dir: run directory.
    Returns: callbacks in order.
    """
    from gyrorestore.training.factory import import_callable

    out = [default_checkpoint(experiment_dir, config.training)]
    if (cap := config.training.get("cost_cap")) is not None:  # set by the user, never defaulted
        out.append(CostGuard(cap["units"], cap["units_per_hour"]))
    for entry in config.get("callbacks", []):
        flag = entry.get("enabled_if")
        if flag is not None and not config.training.get(flag, False):
            continue
        out.append(import_callable(entry["cls"])(**dict(entry.get("params", {}))))
    return out
