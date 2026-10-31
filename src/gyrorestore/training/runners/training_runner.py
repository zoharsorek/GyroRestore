"""The training runner: config -> module, data, Trainer; fit, select best, test, evaluate."""

from __future__ import annotations

import json
import subprocess
import sys
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any

import lightning as L
import torch
from lightning.pytorch.loggers import CSVLogger
from ml_collections import ConfigDict

from gyrorestore.training.base import BaseLightningModule
from gyrorestore.training.callbacks import LAST, build_callbacks
from gyrorestore.training.dataloaders import build_dataloaders
from gyrorestore.training.datasets import build_datasets
from gyrorestore.training.factory import import_callable

ACCELERATOR = {"cuda": "gpu", "cpu": "cpu", "mps": "mps"}
GATE_SPLITS = ("held", "s50", "v1", "v1cal", "r20")  # pre-registered gate data
FORWARD_CAP = 300  # restore_pnp's CG cap: a lower chain.cg_steps makes the run mechanics-only


class NoBestCheckpointError(RuntimeError):
    """Selection could not resolve a best checkpoint (never fall back to the last one silently)."""


def build_lightning_module(config: ConfigDict) -> BaseLightningModule:
    """Instantiate config.lightning_module ("pkg.mod:Class") with the config.

    config: the experiment config.
    Returns: the module.
    """
    cls = import_callable(config.lightning_module)
    if not (isinstance(cls, type) and issubclass(cls, BaseLightningModule)):
        raise TypeError(f"{config.lightning_module} is not a BaseLightningModule")
    return cls(config)


def load_weights(
    module: torch.nn.Module, state: Mapping[str, torch.Tensor], fresh_prefixes: Iterable[str] = ()
) -> None:
    """Weights-only warm start: missing parameters raise unless under a declared fresh prefix.

    module: the module to load into.
    state: a state_dict (e.g. a Lightning checkpoint's "state_dict").
    fresh_prefixes: parameter-name prefixes allowed to stay at their initialisation.
    """
    fresh = tuple(fresh_prefixes)
    result = module.load_state_dict(dict(state), strict=False)
    unmet = [k for k in result.missing_keys if not (fresh and k.startswith(fresh))]
    if unmet:
        raise RuntimeError(f"checkpoint lacks {len(unmet)} parameters, e.g. {unmet[:5]}")
    if result.unexpected_keys:
        raise RuntimeError(
            f"checkpoint has {len(result.unexpected_keys)} unknown parameters, "
            f"e.g. {result.unexpected_keys[:5]}"
        )


def _git_commit() -> str | None:
    try:
        out = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            cwd=Path(__file__).parent,
            check=True,
        )
        return out.stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def _git_dirty() -> bool | None:
    try:
        out = subprocess.run(
            ["git", "status", "--porcelain"],
            capture_output=True,
            text=True,
            cwd=Path(__file__).parent,
            check=True,
        )
        return bool(out.stdout.strip())
    except (OSError, subprocess.CalledProcessError):
        return None


def check_test_split(config: ConfigDict) -> None:
    """Gate data never enters a test loader: gates run only as config-declared evaluators.

    config: the experiment config; raises if config.data.test names a gate split.
    """
    spec = config.data.get("test")
    if spec is not None and str(spec.get("params", {}).get("split", "")).lower() in GATE_SPLITS:
        raise ValueError(f"data.test uses gate data {spec['params']['split']!r}; use config.eval")


def _trainer(config: ConfigDict, experiment_dir: Path, device: str) -> L.Trainer:
    t = config.training
    return L.Trainer(
        accelerator=ACCELERATOR[torch.device(device).type],
        devices=1,
        max_epochs=t.max_epochs,
        check_val_every_n_epoch=t.get("check_val_every_n_epoch", 1),
        limit_val_batches=t.get("limit_val_batches", 1.0),
        gradient_clip_val=t.get("gradient_clip"),
        accumulate_grad_batches=t.get("accumulate_grad_batches", 1),
        precision=t.get("precision", "32-true"),
        log_every_n_steps=t.get("log_every_n_steps", 50),
        deterministic=t.get("deterministic", "warn"),
        default_root_dir=str(experiment_dir),
        callbacks=build_callbacks(config, experiment_dir),
        logger=CSVLogger(str(experiment_dir), name="logs"),
        enable_progress_bar=False,
    )


def _resources(config: ConfigDict, device: str) -> dict[str, Any]:
    """Peak memory of the fit (CUDA allocator peak on GPU, process peak RSS) and the CG budget."""
    import resource

    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    rss *= 1 if sys.platform == "darwin" else 1024  # bytes on macOS, KiB on Linux
    cuda = torch.device(device).type == "cuda"
    chain = config.get("chain")
    return {
        "peak_cuda_bytes": torch.cuda.max_memory_allocated() if cuda else None,
        "peak_rss_bytes": int(rss),
        "cg_steps": None if chain is None else chain.get("cg_steps"),
    }


def _plain(value: Any) -> Any:
    return value.to_dict() if isinstance(value, ConfigDict) else value


def _solver_record(config: ConfigDict) -> dict[str, Any] | None:
    """The chain's CG settings as run: forward cap, backward rtols per dtype, adjoint cap, and
    whether the forward cap makes the run mechanics-only (None without a chain config)."""
    chain = config.get("chain")
    if chain is None:
        return None
    from gyrorestore.chain import ADJOINT_CAP, GRAD_RTOL

    cap = int(chain.get("cg_steps", FORWARD_CAP))
    return {
        "forward_cap": cap,
        "backward_rtol": {str(dt).removeprefix("torch."): r for dt, r in GRAD_RTOL.items()},
        "adjoint_cap": ADJOINT_CAP,
        "mechanics_only": cap < FORWARD_CAP,
    }


def _last_path(trainer: L.Trainer) -> Path:
    last = next(c for c in trainer.checkpoint_callbacks if c.filename == LAST)
    return Path(last.dirpath) / f"{LAST}.ckpt"


def _selection(trainer: L.Trainer) -> dict[str, Any]:
    ckpt = trainer.checkpoint_callback
    best = getattr(ckpt, "best_model_path", "")
    if not best or not Path(best).exists():
        raise NoBestCheckpointError(
            f"no best checkpoint for monitor {getattr(ckpt, 'monitor', None)}"
        )
    score = ckpt.best_model_score
    return {
        "best_path": best,
        "best_score": None if score is None else float(score),
        "monitor": ckpt.monitor,
        "last_path": str(_last_path(trainer)),
        "last_step": trainer.global_step,
        "best_step": int(torch.load(best, map_location="cpu", weights_only=False)["global_step"]),
    }


def run(
    config: ConfigDict,
    experiment_dir: str | Path,
    *,
    device: str = "cpu",
    seed: int | None = None,
    resume: bool = False,
    ckpt_path: str | None = None,
    **_: Any,
) -> dict[str, Any]:
    """Train (or validate) one experiment, select the best checkpoint, then test and evaluate on it.

    config: the experiment config (get_config()).
    experiment_dir: run directory (checkpoints, logs, run.json, selection.json, eval/).
    device: "cuda", "cpu" (or "mps" for mechanics only).
    seed: overrides config.seed.
    resume: continue from ckpt_path with optimizer and loop state.
    ckpt_path: warm start (weights only) unless resume.
    Returns: the run record.
    """
    experiment_dir = Path(experiment_dir)
    experiment_dir.mkdir(parents=True, exist_ok=True)
    check_test_split(config)
    dirty = _git_dirty()
    if (
        dirty
        and torch.device(device).type == "cuda"
        and not config.training.get("allow_dirty", False)
    ):
        raise RuntimeError("uncommitted changes: a GPU run must come from a clean, committed tree")
    if torch.device(device).type == "cuda" and config.training.get("cost_cap") is None:
        raise RuntimeError(
            "a GPU run needs training.cost_cap {units, units_per_hour} from the user"
        )
    seed = int(config.get("seed", 0) if seed is None else seed)
    L.seed_everything(seed, workers=True)
    module = build_lightning_module(config)
    if ckpt_path and not resume:
        state = torch.load(ckpt_path, map_location="cpu", weights_only=False)["state_dict"]
        fresh = (*config.training.get("fresh_prefixes", ()), *module.checkpoint_excluded)
        if load := tuple(config.training.get("load_prefixes", ())):  # warm-start these modules only
            state = {k: v for k, v in state.items() if k.startswith(load)}
            fresh = (*fresh, *(k for k in module.state_dict() if not k.startswith(load)))
        load_weights(module, state, fresh)
    loaders = build_dataloaders(build_datasets(config), config.data, seed)
    record: dict[str, Any] = {
        "config": config.to_dict(),
        "seed": seed,
        "device": device,
        "git_commit": _git_commit(),
        "git_dirty": dirty,
        "warm_start": None if resume else ckpt_path,
        "resume": ckpt_path if resume else None,
        "versions": {"torch": torch.__version__, "lightning": L.__version__},
        "solver": _solver_record(config),
        "cost_cap": _plain(config.training.get("cost_cap")),
    }
    (experiment_dir / "run.json").write_text(json.dumps(record, indent=1, default=str) + "\n")
    trainer = _trainer(config, experiment_dir, device)
    if config.get("mode", "train") == "validate":
        record["validate"] = trainer.validate(module, loaders["val"], ckpt_path=ckpt_path)
        return record
    trainer.fit(
        module, loaders["train"], loaders.get("val"), ckpt_path=ckpt_path if resume else None
    )
    # last.ckpt is periodic (training.last_every_n_epochs): end it on the final weights too
    trainer.save_checkpoint(_last_path(trainer))
    record["resources"] = _resources(config, device)
    (experiment_dir / "run.json").write_text(json.dumps(record, indent=1, default=str) + "\n")
    record["selection"] = _selection(trainer)
    (experiment_dir / "selection.json").write_text(json.dumps(record["selection"], indent=1) + "\n")
    best = record["selection"]["best_path"]
    if "test" in loaders:
        record["test"] = trainer.test(module, loaders["test"], ckpt_path=best)
    if config.get("eval"):
        state = torch.load(best, map_location="cpu", weights_only=False)["state_dict"]
        load_weights(module, state, module.checkpoint_excluded)
        record["eval"] = run_evaluators(config, module.to(device).eval(), experiment_dir / "eval")
    return record


def run_evaluators(config: ConfigDict, module: BaseLightningModule, out: Path) -> dict[str, Any]:
    """Every config.eval entry {name, cls, params}: evaluator(module, config, out_dir) -> results.

    config: the experiment config.
    module: the selected (best) module, in eval mode.
    out: directory for eval/<name>.json.
    Returns: name -> results.
    """
    out.mkdir(parents=True, exist_ok=True)
    results = {}
    for entry in config.eval:
        evaluator = import_callable(entry["cls"])(**dict(entry.get("params", {})))
        with torch.no_grad():
            results[entry["name"]] = evaluator(module, config, out / entry["name"])
        (out / f"{entry['name']}.json").write_text(
            json.dumps(results[entry["name"]], indent=1, default=str) + "\n"
        )
    return results
