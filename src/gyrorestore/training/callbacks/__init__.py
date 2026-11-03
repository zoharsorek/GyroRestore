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


class CostGuard(L.Callback):
    """019 §32 cost cap and GPU smoke gate (auditor, after the full-run quote 78271b4).

    - Gate at `gate_step` (also the run's GPU smoke): stop when the projected fit cost
      (one-off setup + the per-step pace × total, in units at `units_per_hour`; steps and total
      counted from this process's first step, so a resumed run projects its own pace) exceeds
      `cap_units`, or when a
      smoke check fails (non-finite steps, loss area < 0.8, tile-masked share > 0.10, data
      wait > `max_wait`, deterministic algorithms off). Writes <run>/gate.json and saves
      checkpoints/gate.ckpt for a verified mid-run pull; prints GATE_OK or GATE_FAIL.
    - Each epoch end: COST line; FLAG (COST_FLAG) when the projection exceeds the cap.
    - Spend reaching the cap: COST_CAP_STOP and a graceful stop (the runner then saves
      last.ckpt), so a capped run still ships a usable checkpoint.
    - The data-wait fraction (time between a batch's end and the next batch's start) is
      logged per epoch as pace/data_wait.
    """

    def __init__(self, cap_units: float, units_per_hour: float, gate_step: int = 100,
                 max_wait: float = 0.15) -> None:  # fmt: skip
        if cap_units <= 0 or units_per_hour <= 0:
            raise ValueError("cost cap and unit rate must be positive")
        self.cap, self.rate, self.gate_step, self.max_wait = (
            cap_units,
            units_per_hour,
            gate_step,
            max_wait,
        )
        self.start: float | None = None
        self.first: float | None = None  # this process's first train batch
        self.step0 = 0  # global_step at train start (a resume starts past 0)
        self.wait = self.span_start = self.last_end = None
        self.gate: dict[str, Any] | None = None

    def on_train_start(self, trainer, *_):
        self.start = time.perf_counter()
        self.step0 = trainer.global_step

    def on_train_epoch_start(self, trainer, *_):
        self.wait, self.span_start, self.last_end = 0.0, time.perf_counter(), None

    def on_train_batch_start(self, trainer, *_):
        if self.first is None:  # the pace clock: one-off setup (aux calibration, warm-up) excluded
            self.first = time.perf_counter()
        if self.last_end is not None:
            self.wait += time.perf_counter() - self.last_end

    def _cost(self, trainer) -> dict[str, float]:
        step = trainer.global_step
        local = max(step - self.step0, 1)
        now = time.perf_counter()
        elapsed = (now - self.start) / 3600
        total = max(trainer.estimated_stepping_batches - self.step0, local)
        # one-off setup + the per-step pace × total: extrapolating the setup with the steps doubled
        # arm B's step-15 projection and gate-stopped it (019 §33 pilot, 3 Nov)
        setup = ((self.first or now) - self.start) / 3600
        projected = (setup + (elapsed - setup) * total / local) * self.rate
        return {"step": step, "local_steps": local, "spent_units": elapsed * self.rate,
                "projected_units": projected, "cap_units": self.cap}  # fmt: skip

    def _wait_share(self) -> float:
        span = time.perf_counter() - self.span_start
        return self.wait / span if span > 0 else 0.0

    def on_train_batch_end(self, trainer, pl_module, *_):
        self.last_end = time.perf_counter()
        cost = self._cost(trainer)
        if cost["spent_units"] >= self.cap:
            print("COST_CAP_STOP", json.dumps(cost), flush=True)
            trainer.should_stop = True
        if self.gate is None and trainer.global_step >= self.gate_step:
            self._run_gate(trainer, pl_module, cost)

    def _run_gate(self, trainer, pl_module, cost) -> None:
        train = getattr(pl_module, "monitor", {}).get("train", {})
        mean = lambda v: float(np.nanmean(v)) if v else "n/a"  # noqa: E731
        nonfinite = getattr(pl_module, "nonfinite", None)  # kset raises instead of counting
        checks = {
            "nonfinite_steps": "n/a" if nonfinite is None else int(nonfinite),
            "loss_area": mean(train.get("loss_area", [])),
            "tile_masked_share": mean(train.get("tile_masked", [])),
            "data_wait": self._wait_share(),
            "deterministic": torch.are_deterministic_algorithms_enabled(),
        }
        # a check whose monitor this module doesn't log is "n/a" and skipped, never a NaN that
        # passes vacuously (auditor, 3 Nov)
        tests = {
            "nonfinite_steps": lambda v: v > 0,
            "loss_area": lambda v: v < 0.8,
            "tile_masked_share": lambda v: v > 0.10,
            "data_wait": lambda v: v > self.max_wait,
            "deterministic": lambda v: not v,
        }
        failed = ["projected_units"] if cost["projected_units"] > self.cap else []
        failed += [k for k, bad in tests.items() if checks[k] != "n/a" and bad(checks[k])]
        self.gate = cost | checks | {"failed": failed}
        root = Path(trainer.default_root_dir)
        (root / "gate.json").write_text(json.dumps(self.gate, indent=1) + "\n")
        trainer.save_checkpoint(root / "checkpoints" / "gate.ckpt")
        print("GATE_FAIL" if failed else "GATE_OK", json.dumps(self.gate), flush=True)
        if failed:
            trainer.should_stop = True

    def on_train_epoch_end(self, trainer, *_):
        cost = self._cost(trainer) | {"data_wait": self._wait_share()}
        print("COST", json.dumps(cost), flush=True)
        if trainer.logger:
            trainer.logger.log_metrics({"pace/data_wait": cost["data_wait"],
                                        "pace/projected_units": cost["projected_units"]},
                                       trainer.global_step)  # fmt: skip
        if cost["projected_units"] > self.cap:
            print("FLAG", json.dumps({"flag": "COST_FLAG"} | cost), flush=True)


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


LAST = "last"  # the safety checkpoint: checkpoints/last.ckpt


class SideEffect(L.Callback):
    """A callback whose work (plots, images) must never stop a run: each failure is printed as
    SIDE_EFFECT_FAILED with a running count and the fit continues (auditor, 30 Oct).
    Checkpoints are not side effects and stay fatal."""

    failures = 0

    def guarded(self, work, *args) -> None:
        try:
            work(*args)
        except Exception as error:  # noqa: BLE001 - deliberately non-fatal
            self.failures += 1
            print("SIDE_EFFECT_FAILED", json.dumps({"callback": type(self).__name__,
                  "failures": self.failures, "error": repr(error)}), flush=True)  # fmt: skip


def default_checkpoint(experiment_dir: Path, training: Any) -> list[L.Callback]:
    """The always-on checkpoints: best by `training.monitor` (min by default), and the safety
    copy last.ckpt every `training.last_every_n_epochs` epochs (default 1; the runner also saves
    it at the end of the fit, so it always ends on the final weights).

    experiment_dir: run directory; checkpoints go to experiment_dir/checkpoints.
    training: config.training (monitor, monitor_mode, save_top_k, last_every_n_epochs).
    Returns: [best, last] ModelCheckpoints.
    """
    from lightning.pytorch.callbacks import ModelCheckpoint

    dirpath = str(Path(experiment_dir) / "checkpoints")
    best = ModelCheckpoint(
        dirpath=dirpath,
        filename="best-{step:06d}",
        save_top_k=training.get("save_top_k", 1),
        monitor=training.monitor,
        mode=training.get("monitor_mode", "min"),
    )
    # no monitor + top 1 + a fixed name: one last.ckpt, overwritten (Lightning 2.6's save_last
    # only fires alongside a top-k save, so save_top_k=0 + save_last would never write it)
    every = training.get("last_every_n_epochs", 1)
    last = ModelCheckpoint(dirpath=dirpath, filename=LAST, save_top_k=1, every_n_epochs=every,
                           enable_version_counter=False)  # fmt: skip
    return [best, last]


def encode_display(image: torch.Tensor) -> np.ndarray:
    """Linear CHW [0, 1] -> HWC uint8 for viewing (B6's save: clip, ^(1/2.2), ×255, truncate)."""
    return (
        (image.detach().float().clamp(0, 1) ** (1 / 2.2) * 255)
        .to(torch.uint8).permute(1, 2, 0).cpu().numpy()
    )  # fmt: skip


class ValImagePairs(SideEffect):
    """Every `every_n_epochs`, the first `count` validation samples as PNGs (display gamma):
    <run>/val_images/epoch_EEE/<id>_blurred.png, <id>_deblurred.png and, when the batch has a
    ground truth, <id>_clean.png. Needs validation_step to return {"x_hat": B×3×H×W} and the
    batch to carry `y` (the blurred input); `sharp` is optional (real data has none)."""

    def __init__(self, every_n_epochs: int = 1, count: int = 16):
        self.every, self.count, self.saved = every_n_epochs, count, 0

    def on_validation_epoch_start(self, trainer, *_):
        self.saved = 0

    def on_validation_batch_end(self, trainer, pl_module, outputs, batch, batch_idx, *_):
        self.guarded(self._save, trainer, outputs, batch, batch_idx)

    def _save(self, trainer, outputs, batch, batch_idx):
        epoch = trainer.current_epoch
        if trainer.sanity_checking or (epoch + 1) % self.every or self.saved >= self.count:
            return
        x_hat = outputs.get("x_hat") if isinstance(outputs, dict) else None
        y, sharp = getattr(batch, "y", None), getattr(batch, "sharp", None)
        if x_hat is None or y is None:
            return
        from PIL import Image

        out = Path(trainer.default_root_dir) / "val_images" / f"epoch_{epoch:03d}"
        out.mkdir(parents=True, exist_ok=True)
        case, draw = getattr(batch, "case", None), getattr(batch, "draw", None)
        for i in range(min(len(x_hat), self.count - self.saved)):
            name = (f"case{int(case[i]):06d}_draw{int(draw[i])}" if case is not None
                    and draw is not None else f"b{batch_idx:04d}_{i:02d}")  # fmt: skip
            if sharp is not None:
                Image.fromarray(encode_display(sharp[i])).save(out / f"{name}_clean.png")
            Image.fromarray(encode_display(y[i])).save(out / f"{name}_blurred.png")
            Image.fromarray(encode_display(x_hat[i])).save(out / f"{name}_deblurred.png")
            self.saved += 1


def loss_plot(metrics_csv: Path, out: Path) -> dict[str, list[tuple[int, float]]]:
    """Interactive Bokeh plot of the total training loss (per step and per-epoch mean) and the
    total validation loss against the step, from a CSVLogger metrics.csv; standalone HTML.

    metrics_csv: the run's logs/version_N/metrics.csv.
    out: the .html to write.
    Returns: curve name -> [(step, loss)].
    """
    import csv

    from bokeh.models import HoverTool
    from bokeh.plotting import figure, save
    from bokeh.resources import INLINE

    with open(metrics_csv) as f:
        rows = list(csv.DictReader(f))
    keys = {"train (step)": "train/loss/total_step", "train (epoch mean)": "train/loss/total_epoch",
            "val": "val/loss/total"}  # fmt: skip
    curves = {
        name: sorted({int(r["step"]): float(r[key]) for r in rows if r.get(key)}.items())
        for name, key in keys.items()
    }
    fig = figure(title="Total loss", x_axis_label="step", y_axis_label="total loss",
                 sizing_mode="stretch_width", height=420,
                 tools="pan,wheel_zoom,box_zoom,reset,save")  # fmt: skip
    styles = {"train (step)": ("#9ab8d8", 1, 0), "train (epoch mean)": ("#1f5fa8", 2, 7),
              "val": ("#c0392b", 2, 7)}  # fmt: skip
    for name, (color, width, size) in styles.items():
        if not curves[name]:
            continue
        xs, ys = (list(v) for v in zip(*curves[name], strict=True))
        fig.line(xs, ys, color=color, line_width=width, legend_label=name)
        if size:
            fig.scatter(xs, ys, color=color, size=size, legend_label=name)
    fig.add_tools(HoverTool(tooltips=[("step", "@x"), ("loss", "@y{0.000000}")]))
    fig.legend.click_policy = "hide"
    out.parent.mkdir(parents=True, exist_ok=True)
    save(fig, filename=out, resources=INLINE, title="Total loss")
    return curves


class LossPlot(SideEffect):
    """Rewrites <run>/loss.html (loss_plot) at each epoch start (the previous epochs are complete
    in the log by then) and at the end of the fit."""

    def _plot(self, trainer):
        logger = trainer.logger
        if logger is None or not hasattr(logger, "log_dir"):
            return
        logger.save()  # flush the CSV buffer
        csv_path = Path(logger.log_dir) / "metrics.csv"
        if csv_path.exists():
            loss_plot(csv_path, Path(trainer.default_root_dir) / "loss.html")

    def on_train_epoch_start(self, trainer, *_):
        if trainer.current_epoch:
            self.guarded(self._plot, trainer)

    def on_fit_end(self, trainer, *_):
        self.guarded(self._plot, trainer)


def build_callbacks(config: Any, experiment_dir: Path) -> list[L.Callback]:
    """The checkpoints, LossPlot / ValImagePairs if training.loss_plot / val_image_pairs, then
    every config.callbacks entry {cls, params, enabled_if}.

    config: the experiment config; `enabled_if` names a boolean in config.training.
    experiment_dir: run directory.
    Returns: callbacks in order.
    """
    from gyrorestore.training.factory import import_callable

    out = default_checkpoint(experiment_dir, config.training)
    # always-on side effects set by flags, so config.callbacks indices stay as they were
    if config.training.get("loss_plot", False):
        out.append(LossPlot())
    if pairs := config.training.get("val_image_pairs"):
        out.append(ValImagePairs(**dict(pairs)))
    if (cap := config.training.get("cost_cap")) is not None:  # set by the user, never defaulted
        out.append(CostGuard(cap["units"], cap["units_per_hour"], cap.get("gate_step", 100),
                              cap.get("max_wait", 0.15)))  # fmt: skip
    for entry in config.get("callbacks", []):
        flag = entry.get("enabled_if")
        if flag is not None and not config.training.get(flag, False):
            continue
        out.append(import_callable(entry["cls"])(**dict(entry.get("params", {}))))
    return out
