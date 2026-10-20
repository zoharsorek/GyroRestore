"""019 §15/§16 training callbacks: the pace gate, the validation curve and the phase-2 trigger."""

import json
import time
from pathlib import Path

import lightning as L
import numpy as np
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
            self.mark = (-1, 0.0)  # measured once
            if pace["projected_h"] > self.budget:
                print("GATE_PACE_FAIL", json.dumps(pace), flush=True)
                self.failed = True

    def on_train_epoch_end(self, trainer, *_):
        trainer.should_stop = trainer.should_stop or self.failed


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
