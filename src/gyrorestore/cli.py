"""Small command interface for reproducible runs and read-only capture inspection."""

import argparse
import json
from dataclasses import fields

import numpy as np
import torch

from gyrorestore.data import read_camera, read_yost
from gyrorestore.experiment import RunConfig, evaluate, train


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Independent IMU-guided restoration research")
    sub = parser.add_subparsers(dest="command", required=True)
    demo = sub.add_parser("demo", help="train and evaluate procedural development images")
    demo.add_argument("--output", required=True)
    defaults = RunConfig()
    for field in fields(defaults):
        default = getattr(defaults, field.name)
        kwargs = (
            {"choices": ["none", "diagonal", "structured"]} if field.name == "uncertainty" else {}
        )
        demo.add_argument(
            "--" + field.name.replace("_", "-"), type=type(default), default=default, **kwargs
        )
    replay = sub.add_parser("evaluate", help="replay the checkpoint's evaluation configuration")
    replay.add_argument("checkpoint")
    replay.add_argument("--output", required=True)
    inspect = sub.add_parser(
        "inspect", help="report raw capture facts without guessing synchronization"
    )
    inspect.add_argument("--imu", required=True)
    inspect.add_argument("--camera", required=True)
    args = parser.parse_args(argv)
    torch.set_num_threads(1)
    if args.command == "demo":
        config = RunConfig(**{field.name: getattr(args, field.name) for field in fields(defaults)})
        report = train(config, args.output)
        summary = {
            "status": report["status"],
            "output": args.output,
            "training_mse": report["training_mse"],
            "evaluation": report["evaluation"],
        }
    elif args.command == "evaluate":
        report = evaluate(args.checkpoint, args.output)
        summary = {
            "status": report["status"],
            "output": args.output,
            "evaluation": report["evaluation"],
        }
    else:
        imu, camera = read_yost(args.imu), read_camera(args.camera)
        delta = np.diff(imu.ticks)
        summary = {
            "frames": len(camera),
            "imu_samples": len(imu.ticks),
            "sensor_tick_median_interval": float(np.median(delta)) if len(delta) else None,
            "host_nonpositive_intervals": int((np.diff(imu.host_ns) <= 0).sum()),
            "exposure_ns": sorted({frame.duration_ns for frame in camera}),
            "synchronization": "unverified; supply a calibrated clock map and event semantics",
        }
    print(json.dumps(summary, indent=2, allow_nan=False))
    return 0
