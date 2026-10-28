"""Entry point: python -m gyrorestore.training.run -c pkg.config.module -d runs/NAME."""

from __future__ import annotations

import argparse
from pathlib import Path

from gyrorestore.training.config import apply_overrides, load_config
from gyrorestore.training.factory import import_callable


def main(argv: list[str] | None = None) -> dict:
    """Load the config, apply overrides, dispatch to config.runner.

    argv: command-line arguments (None = sys.argv).
    Returns: the runner's record.
    """
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("-c", "--config", required=True, help='"pkg.mod" or "pkg.mod:func"')
    p.add_argument("-d", "--dir", type=Path, required=True, help="experiment directory")
    p.add_argument("--device", default="cpu")
    p.add_argument("--seed", type=int)
    p.add_argument("--ckpt", help="warm start (weights only), or the checkpoint to resume")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--override", nargs="*", default=[], help="dotted.key=value")
    a = p.parse_args(argv)
    config = apply_overrides(load_config(a.config), a.override)
    runner = import_callable(
        config.get("runner", "gyrorestore.training.runners.training_runner:run")
    )
    return runner(config, a.dir, device=a.device, seed=a.seed, resume=a.resume, ckpt_path=a.ckpt)


if __name__ == "__main__":
    main()
