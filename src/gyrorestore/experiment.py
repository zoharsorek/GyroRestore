"""Streaming, resumable development runs with explicit devices and traceable outputs."""

import hashlib
import json
import platform
import shutil
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch

from gyrorestore.device import move_problem, select_device
from gyrorestore.metrics import image_metrics
from gyrorestore.model import UnrolledRestorer
from gyrorestore.synthetic import make_example


@dataclass(frozen=True)
class RunConfig:
    epochs: int = 16
    train_samples: int = 16
    eval_samples: int = 4
    size: int = 24
    width: int = 12
    stages: int = 2
    cg_steps: int = 6
    learning_rate: float = 0.001
    initial_beta: float = 10000.0
    seed: int = 0
    uncertainty: str = "none"
    device: str = "cpu"
    algorithm: str = "hqs"

    def __post_init__(self):
        counts = (
            self.epochs,
            self.train_samples,
            self.eval_samples,
            self.width,
            self.stages,
            self.cg_steps,
        )
        if min(counts) < 1 or self.size < 12 or self.seed < 0:
            raise ValueError("counts must be positive, size >= 12, and seed nonnegative")
        if not 0 < self.initial_beta < 1e6:
            raise ValueError("initial beta must be positive and below 1e6")
        select_device(self.device)
        if self.algorithm not in {"hqs", "pg", "image", "conditioned"}:
            raise ValueError("invalid algorithm")
        if not 0 < self.learning_rate < 1 or self.uncertainty not in {
            "none",
            "diagonal",
            "structured",
        }:
            raise ValueError("invalid learning rate or uncertainty mode")


def example_seed(seed: int, split: str, index: int) -> int:
    """Stable independent procedural streams, invariant to dataset iteration order."""
    return int.from_bytes(hashlib.sha256(f"{seed}/{split}/{index}".encode()).digest()[:8], "big")


def provenance(device: str = "cpu") -> dict:
    package = Path(__file__).parent
    return {
        "python": platform.python_version(),
        "torch": str(torch.__version__),
        "numpy": np.__version__,
        "device": device,
        "placement": {
            "geometry_and_sensitivity": "cpu",
            "metrics": "cpu-float64",
            "restoration": device,
            "global_mps_fallback": False,
        },
        "threads": torch.get_num_threads(),
        "source_sha256": {
            p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(package.glob("*.py"))
        },
        "protocol_sha256": hashlib.sha256((package / "protocol.md").read_bytes()).hexdigest(),
        "execution_protocol_sha256": hashlib.sha256(
            (package / "protocol002.md").read_bytes()
        ).hexdigest(),
    }


def build_model(config: RunConfig) -> UnrolledRestorer:
    return UnrolledRestorer(
        width=config.width,
        stages=config.stages,
        cg_steps=config.cg_steps,
        initial_beta=config.initial_beta,
        algorithm=config.algorithm,
    ).to(select_device(config.device))


def _evaluate(model: UnrolledRestorer, config: RunConfig) -> list[dict]:
    model.eval()
    rows = []
    for index in range(config.eval_samples):
        seed = example_seed(config.seed, "evaluation", index)
        sample = make_example(seed, size=config.size)
        # Sensitivities need autograd even during inference; only reconstruction is no-grad.
        noise = sample.noise(sample.observed, config.uncertainty)
        observed, operator, noise = move_problem(
            sample.observed, sample.operator, noise, config.device
        )
        with torch.no_grad():
            restored, stages = model(observed, operator, noise, diagnostics=True)
        mask = sample.operator.mask[None]
        rows.append(
            {
                "seed": seed,
                "input": image_metrics(sample.observed, sample.sharp, mask),
                "restored": image_metrics(restored, sample.sharp, mask),
                "stages": stages,
                "retained_fraction": float(mask.float().mean()),
            }
        )
    return rows


def _cpu_tree(value):
    if isinstance(value, torch.Tensor):
        return value.detach().cpu()
    if isinstance(value, dict):
        return {k: _cpu_tree(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_cpu_tree(v) for v in value]
    return value


def train(
    config: RunConfig,
    output: str | Path,
    *,
    resume: str | Path | None = None,
    stop_after_epochs: int | None = None,
) -> dict:
    """Stream one pair at a time; atomically checkpoint each completed epoch.

    Resume into a fresh directory with unchanged code/configuration (device may change).
    The saved optimizer, CPU RNG and epoch-indexed sampler reproduce CPU training.
    Current networks have no stochastic accelerator layers. Mid-epoch interruption
    restarts from the last completed epoch, not a silently incomplete update sequence.
    """
    if stop_after_epochs is not None and not 0 < stop_after_epochs < config.epochs:
        raise ValueError("pause epoch must be positive and earlier than completion")
    directory = Path(output)
    directory.mkdir(parents=True, exist_ok=False)
    report = {
        "status": "running",
        "scope": "procedural development only",
        "config": asdict(config),
        "provenance": provenance(config.device),
    }
    try:
        with torch.random.fork_rng(devices=[]):
            # Initialization occurs on CPU; do not mutate unrelated accelerator RNGs.
            torch.random.default_generator.manual_seed(config.seed)
            model = build_model(config)
            optimizer = torch.optim.Adam(model.parameters(), lr=config.learning_rate)
            history, first_epoch = [], 0
            if resume is not None:
                state = torch.load(resume, map_location="cpu", weights_only=True)
                if state["format_version"] != 2:
                    raise ValueError("resume requires checkpoint format 2 with optimizer state")
                old, current = dict(state["config"]), asdict(config)
                old.pop("device"), current.pop("device")
                if old != current:
                    raise ValueError("resume configuration must match the saved run")
                if state["provenance"]["source_sha256"] != report["provenance"]["source_sha256"]:
                    raise ValueError(
                        "resume source differs from checkpoint; start a new experiment"
                    )
                model.load_state_dict(state["state_dict"])
                optimizer.load_state_dict(state["optimizer"])
                torch.random.set_rng_state(state["rng_state"])
                history, first_epoch = state["training_mse"], state["completed_epochs"]
                report["resume_sha256"] = hashlib.sha256(Path(resume).read_bytes()).hexdigest()
            model.train()
            last_epoch = config.epochs if stop_after_epochs is None else stop_after_epochs
            if first_epoch >= last_epoch:
                raise ValueError("resume must have an unfinished epoch before the requested stop")
            for epoch in range(first_epoch, last_epoch):
                losses = []
                generator = torch.Generator().manual_seed(
                    example_seed(config.seed, "sampler", epoch)
                )
                for index in torch.randperm(config.train_samples, generator=generator).tolist():
                    sample = make_example(
                        example_seed(config.seed, "training", index), size=config.size
                    )
                    noise = sample.noise(sample.observed, config.uncertainty)
                    observed, operator, noise = move_problem(
                        sample.observed, sample.operator, noise, config.device
                    )
                    optimizer.zero_grad()
                    restored = model(observed, operator, noise)
                    loss = (
                        (restored - sample.sharp.to(config.device))
                        .square()[:, operator.mask]
                        .mean()
                    )
                    if not loss.isfinite():
                        raise ValueError("nonfinite training loss")
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
                    optimizer.step()
                    losses.append(float(loss.detach()))
                history.append(float(np.mean(losses)))
                state = {
                    "format_version": 2,
                    "config": asdict(config),
                    "state_dict": model.state_dict(),
                    "optimizer": optimizer.state_dict(),
                    "completed_epochs": epoch + 1,
                    "training_mse": history,
                    "rng_state": torch.random.get_rng_state(),
                    "provenance": report["provenance"],
                }
                temporary = directory / "checkpoint.tmp"
                torch.save(_cpu_tree(state), temporary)
                temporary.replace(directory / "checkpoint.pt")
            report.update(training_mse=history, completed_epochs=last_epoch)
            if last_epoch == config.epochs:
                shutil.copyfile(directory / "checkpoint.pt", directory / "model.pt")
                report.update(status="complete", evaluation=_evaluate(model, config))
            else:
                report.update(status="paused", evaluation=[])
    except Exception as error:
        report.update(status="failed", error=f"{type(error).__name__}: {error}")
        raise
    finally:
        (directory / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    return report


def evaluate(checkpoint: str | Path, output: str | Path, *, device: str = "cpu") -> dict:
    """Reload our tensor-only checkpoint format and replay the locked evaluation seeds."""
    checkpoint = Path(checkpoint)
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    if state["format_version"] not in {1, 2}:
        raise ValueError("unsupported checkpoint format")
    config = RunConfig(**{**state["config"], "device": device})
    model = build_model(config)
    model.load_state_dict(state["state_dict"])
    report = {
        "status": "complete",
        "scope": "procedural development only",
        "config": asdict(config),
        "checkpoint_sha256": hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
        "training_provenance": state["provenance"],
        "evaluation_provenance": provenance(device),
        "evaluation": _evaluate(model, config),
    }
    with Path(output).open("x") as stream:
        stream.write(json.dumps(report, indent=2, allow_nan=False) + "\n")
    return report
