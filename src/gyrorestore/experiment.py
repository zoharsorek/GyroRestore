"""Reproducible CPU development runs; no external assets or benchmark claims."""

import hashlib
import json
import platform
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch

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
        if not 0 < self.learning_rate < 1 or self.uncertainty not in {
            "none",
            "diagonal",
            "structured",
        }:
            raise ValueError("invalid learning rate or uncertainty mode")


def example_seed(seed: int, split: str, index: int) -> int:
    """Stable independent procedural streams, invariant to dataset iteration order."""
    return int.from_bytes(hashlib.sha256(f"{seed}/{split}/{index}".encode()).digest()[:8], "big")


def provenance() -> dict:
    package = Path(__file__).parent
    return {
        "python": platform.python_version(),
        "torch": str(torch.__version__),
        "numpy": np.__version__,
        "device": "cpu",
        "threads": torch.get_num_threads(),
        "source_sha256": {
            p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(package.glob("*.py"))
        },
        "protocol_sha256": hashlib.sha256((package / "protocol.md").read_bytes()).hexdigest(),
    }


def _model(config: RunConfig) -> UnrolledRestorer:
    return UnrolledRestorer(
        width=config.width,
        stages=config.stages,
        cg_steps=config.cg_steps,
        initial_beta=config.initial_beta,
    )


def _evaluate(model: UnrolledRestorer, config: RunConfig) -> list[dict]:
    model.eval()
    rows = []
    for index in range(config.eval_samples):
        seed = example_seed(config.seed, "evaluation", index)
        sample = make_example(seed, size=config.size)
        # Sensitivities need autograd even during inference; only reconstruction is no-grad.
        noise = sample.noise(sample.observed, config.uncertainty)
        with torch.no_grad():
            restored = model(sample.observed, sample.operator, noise)
        mask = sample.operator.mask[None]
        rows.append(
            {
                "seed": seed,
                "input": image_metrics(sample.observed, sample.sharp, mask),
                "restored": image_metrics(restored, sample.sharp, mask),
            }
        )
    return rows


def train(config: RunConfig, output: str | Path) -> dict:
    """Train, save weights, and evaluate disjoint procedural seeds in a fresh directory."""
    directory = Path(output)
    directory.mkdir(parents=True, exist_ok=False)
    report = {
        "status": "running",
        "scope": "procedural development only",
        "config": asdict(config),
        "provenance": provenance(),
    }
    try:
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(config.seed)
            model = _model(config)
            optimizer = torch.optim.Adam(model.parameters(), lr=config.learning_rate)
            samples = [
                make_example(example_seed(config.seed, "training", i), size=config.size)
                for i in range(config.train_samples)
            ]
            noises = [sample.noise(sample.observed, config.uncertainty) for sample in samples]
            history = []
            model.train()
            for _ in range(config.epochs):
                losses = []
                for sample, noise in zip(samples, noises, strict=True):
                    optimizer.zero_grad()
                    restored = model(sample.observed, sample.operator, noise)
                    loss = (restored - sample.sharp).square()[:, sample.operator.mask].mean()
                    if not loss.isfinite():
                        raise ValueError("nonfinite training loss")
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
                    optimizer.step()
                    losses.append(float(loss.detach()))
                history.append(float(np.mean(losses)))
            torch.save(
                {
                    "format_version": 1,
                    "config": asdict(config),
                    "state_dict": model.state_dict(),
                    "provenance": report["provenance"],
                },
                directory / "model.pt",
            )
            report.update(
                status="complete", training_mse=history, evaluation=_evaluate(model, config)
            )
    except Exception as error:
        report.update(status="failed", error=f"{type(error).__name__}: {error}")
        raise
    finally:
        (directory / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    return report


def evaluate(checkpoint: str | Path, output: str | Path) -> dict:
    """Reload our tensor-only checkpoint format and replay the locked evaluation seeds."""
    checkpoint = Path(checkpoint)
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    if state["format_version"] != 1:
        raise ValueError("unsupported checkpoint format")
    config = RunConfig(**state["config"])
    model = _model(config)
    model.load_state_dict(state["state_dict"])
    report = {
        "status": "complete",
        "scope": "procedural development only",
        "config": asdict(config),
        "checkpoint_sha256": hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
        "training_provenance": state["provenance"],
        "evaluation_provenance": provenance(),
        "evaluation": _evaluate(model, config),
    }
    with Path(output).open("x") as stream:
        stream.write(json.dumps(report, indent=2, allow_nan=False) + "\n")
    return report
