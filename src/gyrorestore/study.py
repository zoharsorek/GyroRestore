"""A bounded procedural architecture/control screen, with no test-set claim."""

import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch

from gyrorestore.baselines import center_psf, tikhonov, tv_restore, wiener
from gyrorestore.device import move_problem
from gyrorestore.experiment import RunConfig, build_model, example_seed, train
from gyrorestore.geometry import exposure_homographies
from gyrorestore.intake import sha256
from gyrorestore.metrics import image_metrics
from gyrorestore.operator import MotionBlur
from gyrorestore.synthetic import make_example
from gyrorestore.uncertainty import LowRankNoise


@dataclass(frozen=True)
class StudyConfig:
    epochs: int = 2
    train_samples: int = 4
    eval_samples: int = 2
    size: int = 24
    widths: tuple[int, ...] = (12, 24)
    stages: tuple[int, ...] = (3, 6)
    cg_steps: int = 6
    baseline_steps: int = 1500
    baseline_cg_steps: int = 600
    seed: int = 20260913

    def __post_init__(self):
        if not 1 <= len(self.widths) <= 2 or not 1 <= len(self.stages) <= 2:
            raise ValueError("architecture screen is bounded to two widths and two stage counts")


def pilot_diagnostic(model, sample) -> list[dict]:
    """Hold weights fixed while varying covariance/pilot quality; no retraining claim."""
    y, op = sample.observed, sample.operator
    ordinary = sample.noise(y, "none")
    with torch.no_grad():
        deterministic = tikhonov(y, op, ordinary, strength=10.0, steps=100).image
        learned = model(y, op, ordinary)
    pilots = {
        "observed": y,
        "deterministic": deterministic,
        "ordinary_model": learned,
        "known_sharp_oracle": sample.sharp,
    }
    rows = []
    for name, pilot in pilots.items():
        for mode in ("diagonal", "structured"):
            noise = sample.noise(pilot, mode)
            with torch.no_grad():
                output = model(y, op, noise)
            rows.append(
                {
                    "pilot": name,
                    "oracle": name == "known_sharp_oracle",
                    "covariance": mode,
                    "metrics": image_metrics(output, sample.sharp, op.mask[None]),
                }
            )
    return rows


def gyro_diagnostic(model, sample, shuffled) -> list[dict]:
    """Fixed-support, fixed-weight measured/absent/wrong/shuffled gyro controls."""
    op = sample.operator
    poses, weights = exposure_homographies(
        sample.times, -sample.gyro, sample.intrinsics, 0.01, 0.05, samples=8
    )
    operators = {
        "measured": op,
        "absent": MotionBlur(torch.eye(3)[None], torch.ones(1), op.shape, mask=op.mask),
        "wrong_sign": MotionBlur(poses, weights, op.shape, mask=op.mask),
        "shuffled": MotionBlur(
            shuffled.operator.homographies, shuffled.operator.weights, op.shape, mask=op.mask
        ),
    }
    noise = sample.noise(sample.observed, "none")
    rows = []
    with torch.no_grad():
        for name, operator in operators.items():
            result = model(sample.observed, operator, noise)
            rows.append(
                {"gyro": name, "metrics": image_metrics(result, sample.sharp, op.mask[None])}
            )
    return rows


def timed_inference(model, sample, mode, device) -> dict:
    """One warmup + five synchronized executions; geometry and covariance are separate.

    This measures the complete unfolding call (including blur features), not a CNN-only
    speed. No accelerator peak-memory or full-resolution claim follows from this probe.
    """
    observed, operator, noise = move_problem(
        sample.observed, sample.operator, sample.noise(sample.observed, mode), device
    )
    timings = []
    model.eval()
    with torch.no_grad():
        for index in range(6):
            if device == "mps":
                torch.mps.synchronize()
            operator.calls = {"forward": 0, "adjoint": 0}
            start = time.perf_counter()
            model(observed, operator, noise)
            if device == "mps":
                torch.mps.synchronize()
            if index:
                timings.append((time.perf_counter() - start) * 1000)
    return {
        "median_ms": float(np.median(timings)),
        "p95_ms": float(np.quantile(timings, 0.95)),
        "operator_calls": dict(operator.calls),
        "timed_scope": "unfolding only; geometry/covariance/transfer excluded",
    }


def run_study(config: StudyConfig, output) -> dict:
    """Write the workload before execution; retain every candidate and baseline result.

    The two architecture families share data, initialization seed, optimizer/pixel
    budget and compact prior. Equal-stage and actual operator-call costs are recorded.
    A later compute-matched and stronger-prior study remains a separate milestone.
    """
    root = Path(output)
    root.mkdir(parents=True, exist_ok=False)
    (root / "config.json").write_text(json.dumps(asdict(config), indent=2) + "\n")
    report = {
        "status": "running",
        "scope": "procedural development; no benchmark or confirmatory claim",
        "config": asdict(config),
        "config_sha256": sha256(root / "config.json"),
        "architecture": [],
        "controls": [],
        "baselines": [],
        "pilot_diagnostics": [],
        "gyro_diagnostics": [],
    }
    start = time.perf_counter()
    try:
        candidates = [
            (a, w, s) for w in config.widths for s in config.stages for a in ("hqs", "pg")
        ]
        candidates += [(a, config.widths[0], config.stages[0]) for a in ("image", "conditioned")]
        for algorithm, width, stages in candidates:
            settings = RunConfig(
                epochs=config.epochs,
                train_samples=config.train_samples,
                eval_samples=config.eval_samples,
                size=config.size,
                width=width,
                stages=stages,
                cg_steps=config.cg_steps,
                seed=config.seed,
                algorithm=algorithm,
            )
            name = f"{algorithm}-w{width}-s{stages}"
            result = train(settings, root / name)
            model = build_model(settings)
            state = torch.load(root / name / "model.pt", weights_only=True)
            model.load_state_dict(state["state_dict"])
            sample = make_example(example_seed(config.seed, "evaluation", 0), size=config.size)
            row = {
                "algorithm": algorithm,
                "width": width,
                "stages": stages,
                "parameters": sum(p.numel() for p in model.parameters()),
                "mean_psnr_db": float(
                    np.mean([r["restored"]["psnr_db"] for r in result["evaluation"]])
                ),
                "checkpoint_sha256": sha256(root / name / "model.pt"),
                "evaluation": result["evaluation"],
                **timed_inference(model, sample, "none", "cpu"),
            }
            report["architecture" if algorithm in {"hqs", "pg"} else "controls"].append(row)
            if (algorithm, width, stages) == ("hqs", config.widths[0], config.stages[0]):
                for index in range(config.eval_samples):
                    sample = make_example(
                        example_seed(config.seed, "evaluation", index), size=config.size
                    )
                    shuffled = make_example(
                        example_seed(config.seed, "gyro-shuffle", index), size=config.size
                    )
                    report["pilot_diagnostics"].append(
                        {"index": index, "results": pilot_diagnostic(model, sample)}
                    )
                    report["gyro_diagnostics"].append(
                        {"index": index, "results": gyro_diagnostic(model, sample, shuffled)}
                    )
        for method in ("tikhonov", "tv", "wiener", "separable"):
            strengths = (
                (0.001, 0.01, 0.1) if method in {"wiener", "separable"} else (1.0, 10.0, 100.0)
            )
            for strength in strengths:
                rows = []
                for index in range(config.eval_samples):
                    sample = make_example(
                        example_seed(config.seed, "evaluation", index), size=config.size
                    )
                    # CPU float64 reference solves; preserve the same input values and support.
                    y = sample.observed.double()
                    op = MotionBlur(
                        sample.operator.homographies.double(),
                        sample.operator.weights.double(),
                        sample.operator.shape,
                        mask=sample.operator.mask,
                    )
                    noise = LowRankNoise(sample.variance.double(), mask=op.mask[None])
                    with torch.no_grad():
                        if method in {"wiener", "separable"}:
                            x = wiener(
                                y,
                                center_psf(op, separable=method == "separable"),
                                strength=strength,
                            )
                            diagnostics = {"closed_form": True, "boundary": "periodic"}
                        else:
                            solver = tikhonov if method == "tikhonov" else tv_restore
                            result = solver(
                                y,
                                op,
                                noise,
                                strength=strength,
                                steps=config.baseline_steps,
                                **(
                                    {"cg_steps": config.baseline_cg_steps} if method == "tv" else {}
                                ),
                            )
                            x = result.image
                            diagnostics = {k: v for k, v in vars(result).items() if k != "image"}
                    rows.append(
                        {
                            "index": index,
                            "input": image_metrics(y, sample.sharp, op.mask[None]),
                            "restored": image_metrics(x, sample.sharp, op.mask[None]),
                            "diagnostics": diagnostics,
                        }
                    )
                report["baselines"].append(
                    {
                        "method": method,
                        "strength": strength,
                        "evaluation": rows,
                        "eligible_for_quality_comparison": all(
                            row["diagnostics"].get("converged", True)
                            and row["diagnostics"].get("linear_converged", True)
                            for row in rows
                        ),
                        "mean_psnr_db": float(np.mean([r["restored"]["psnr_db"] for r in rows])),
                    }
                )
        report["status"] = "complete"
    except Exception as error:
        report.update(status="failed", error=f"{type(error).__name__}: {error}")
        raise
    finally:
        report["elapsed_seconds"] = time.perf_counter() - start
        (root / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    return report
