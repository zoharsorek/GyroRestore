"""Small command interface for reproducible runs and read-only capture inspection."""

import argparse
import json
from dataclasses import fields
from pathlib import Path

import numpy as np
import torch

from gyrorestore.data import read_camera, read_yost
from gyrorestore.experiment import RunConfig, evaluate, train
from gyrorestore.intake import inventory, load_calibration
from gyrorestore.penalty_study import run as train_penalties
from gyrorestore.published_run import prepare
from gyrorestore.published_run import run as published_run
from gyrorestore.real_smoke import run as real_smoke
from gyrorestore.restore import restore
from gyrorestore.study import StudyConfig, run_study
from gyrorestore.validation import covariance_trial, physics_trial


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Independent IMU-guided restoration research")
    sub = parser.add_subparsers(dest="command", required=True)
    demo = sub.add_parser("demo", help="train and evaluate procedural development images")
    demo.add_argument("--output", required=True)
    demo.add_argument("--resume")
    demo.add_argument("--stop-after-epochs", type=int)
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
    replay.add_argument("--device", choices=["cpu", "mps"], default="cpu")
    inspect = sub.add_parser(
        "inspect", help="report raw capture facts without guessing synchronization"
    )
    inspect.add_argument("--imu", required=True)
    inspect.add_argument("--camera", required=True)
    intake = sub.add_parser(
        "intake", help="checksum and join raw TIFFs, clocks and explicit calibration"
    )
    intake.add_argument("--root", required=True)
    intake.add_argument("--output", required=True)
    intake.add_argument("--calibration")
    intake.add_argument(
        "--identity", help="JSON dataset/group/split/license evidence; absent means unknown"
    )
    restoration = sub.add_parser("restore", help="restore an eligible calibrated frame")
    restoration.add_argument("--root", required=True)
    restoration.add_argument("--manifest", required=True)
    restoration.add_argument("--frame-id", type=int, required=True)
    restoration.add_argument("--output", required=True)
    restoration.add_argument(
        "--method",
        choices=["tikhonov", "tv", "wiener", "separable", "learned", "dpir"],
        default="tikhonov",
    )
    restoration.add_argument("--strength", type=float, default=0.01)
    restoration.add_argument("--steps", type=int, default=100)
    restoration.add_argument("--samples", type=int, default=32)
    restoration.add_argument("--device", choices=["cpu", "mps"], default="cpu")
    restoration.add_argument("--checkpoint")
    restoration.add_argument(
        "--motion-source", choices=["gyrorestore", "gyrodeblurnet"], default="gyrorestore"
    )
    published = sub.add_parser("gyrodeblur", help="evaluate the official RGB checkpoint")
    published.add_argument("--manifest", required=True)
    published.add_argument("--checkpoint", required=True)
    published.add_argument("--output", required=True)
    published.add_argument("--device", choices=["cpu", "mps"], default="cpu")
    published.add_argument("--resume", action="store_true")
    preparation = sub.add_parser("prepare-gyroblur", help="freeze released test image/CMF hashes")
    preparation.add_argument("--root", required=True)
    preparation.add_argument("--output", required=True)
    preparation.add_argument("--expected-count", type=int, default=640)
    smoke = sub.add_parser("smoke-real", help="uncalibrated Mono16 smoke; no quality claims")
    smoke.add_argument("--root", required=True)
    smoke.add_argument("--checkpoint", required=True)
    smoke.add_argument("--output", required=True)
    smoke.add_argument("--frame-id", type=int, default=1)
    smoke.add_argument("--size", type=int, default=256)
    smoke.add_argument("--device", choices=["cpu", "mps"], default="mps")
    smoke.add_argument("--method", choices=["dpir", "ircnn"], default="dpir")
    smoke.add_argument("--parameters")
    learning = sub.add_parser("learn-penalties", help="Protocol 007: frozen IRCNN, eight scalars")
    learning.add_argument("--checkpoint", required=True)
    learning.add_argument("--output", required=True)
    learning.add_argument("--device", choices=["cpu", "mps"], default="mps")
    learning.add_argument("--resume")
    learning.add_argument("--stop-after-epochs", type=int)
    validation = sub.add_parser("validate-physics", help="independent simulated G2/G3 diagnostics")
    validation.add_argument("--output", required=True)
    study = sub.add_parser("study", help="run the capped procedural architecture/control screen")
    study.add_argument("--output", required=True)
    args = parser.parse_args(argv)
    torch.set_num_threads(1)
    if args.command == "demo":
        config = RunConfig(**{field.name: getattr(args, field.name) for field in fields(defaults)})
        report = train(
            config, args.output, resume=args.resume, stop_after_epochs=args.stop_after_epochs
        )
        summary = {
            "status": report["status"],
            "output": args.output,
            "training_mse": report["training_mse"],
            "evaluation": report["evaluation"],
        }
    elif args.command == "evaluate":
        report = evaluate(args.checkpoint, args.output, device=args.device)
        summary = {
            "status": report["status"],
            "output": args.output,
            "evaluation": report["evaluation"],
        }
    elif args.command == "intake":
        identity = {} if args.identity is None else json.loads(Path(args.identity).read_text())
        calibration = None if args.calibration is None else load_calibration(args.calibration)
        report = inventory(args.root, identity=identity, calibration=calibration)
        with Path(args.output).open("x") as stream:
            stream.write(json.dumps(report, indent=2, allow_nan=False) + "\n")
        summary = {
            "output": args.output,
            "frames": len(report["frames"]),
            "eligible": sum(row["eligible"] for row in report["frames"]),
        }
    elif args.command == "restore":
        summary = restore(
            args.root,
            args.manifest,
            args.frame_id,
            args.output,
            method=args.method,
            strength=args.strength,
            steps=args.steps,
            samples=args.samples,
            device=args.device,
            checkpoint=args.checkpoint,
            motion_source=args.motion_source,
        )
    elif args.command == "prepare-gyroblur":
        summary = prepare(args.root, args.output, expected_count=args.expected_count)
    elif args.command == "gyrodeblur":
        summary = published_run(
            args.manifest, args.checkpoint, args.output, device=args.device, resume=args.resume
        )
    elif args.command == "smoke-real":
        summary = real_smoke(
            args.root,
            args.checkpoint,
            args.output,
            frame_id=args.frame_id,
            size=args.size,
            device=args.device,
            method=args.method,
            parameters=args.parameters,
        )
    elif args.command == "learn-penalties":
        report = train_penalties(
            args.checkpoint,
            args.output,
            device=args.device,
            resume=args.resume,
            stop_after_epochs=args.stop_after_epochs,
        )
        summary = {"status": report["status"], "best_epoch": report["best_epoch"]}
    elif args.command == "validate-physics":
        summary = {"physics": physics_trial(), "uncertainty": covariance_trial()}
        with Path(args.output).open("x") as stream:
            stream.write(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    elif args.command == "study":
        report = run_study(StudyConfig(), args.output)
        summary = {"status": report["status"], "output": args.output, "scope": report["scope"]}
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
