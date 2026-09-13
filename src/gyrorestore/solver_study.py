"""Protocol 009: fixed development cases, no restoration-quality-based selection."""

import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from gyrorestore.cg_diagnostics import compare_dense, dense_reference
from gyrorestore.device import select_device
from gyrorestore.intake import sha256
from gyrorestore.motion_field import generate
from gyrorestore.operator import MotionBlur
from gyrorestore.pnp import schedule
from gyrorestore.solver import conjugate_gradient
from gyrorestore.synthetic import make_example

CONFIG = {
    "seeds": [91000, 91001, 91002],
    "sizes": [16, 64, 128],
    "multipliers": [1.0, 1.1982462406158447, 4.0],
    "budgets": [100, 300, 1000],
    "rtol": 1e-5,
    "atol": 1e-10,
    "noise_sigma": 0.01,
}


def run(output):
    """Measure the first HQS normal equation; retain all failures and precision tracks."""
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(1)
    devices = [("cpu", torch.float64), ("cpu", torch.float32)]
    if torch.backends.mps.is_available():
        select_device("mps")
        devices.append(("mps", torch.float32))
    rows, dense_rows = [], []
    for seed in CONFIG["seeds"]:
        for size in CONFIG["sizes"]:
            example = make_example(seed, size=size, noise_std=CONFIG["noise_sigma"])
            times = example.times.numpy()
            query = np.linspace(0.01, 0.05, 11)
            rates = np.stack(
                [np.interp(query, times, example.gyro.numpy()[:, i]) for i in range(3)], -1
            )
            field = generate(
                np.rint((query - query[0]) * 1e9).astype(np.int64),
                rates,
                example.intrinsics.numpy(),
                (size, size),
            )
            poses = torch.from_numpy(np.linalg.inv(field.point_homographies))
            weights = torch.tensor([0.5, 1, 1, 1, 1, 1, 1, 1, 0.5], dtype=torch.float64) / 8
            original = MotionBlur(poses, weights, (size, size))
            dense = None
            if size == 16:
                dense = dense_reference(
                    poses.numpy(), weights.numpy(), (size, size), original.mask.numpy()
                )
                actual = original.forward(example.observed.double()).numpy().ravel()
                error = np.max(np.abs(dense @ example.observed.double().numpy().ravel() - actual))
                if error > 1e-10:
                    raise RuntimeError("independent dense renderer parity failed")
            for multiplier in CONFIG["multipliers"]:
                rho = float(schedule(CONFIG["noise_sigma"], 8)[0][0]) * multiplier
                if dense is not None:
                    y = example.observed.double().numpy().ravel()
                    normal = dense.T @ dense + rho * np.eye(size * size)
                    dense_rows.append(
                        {
                            "seed": seed,
                            "multiplier": multiplier,
                            "renderer_max_abs": float(error),
                            **compare_dense(
                                normal,
                                dense.T @ y + rho * y,
                                y,
                                budgets=CONFIG["budgets"],
                                rtol=CONFIG["rtol"],
                            ),
                        }
                    )
                for device, dtype in devices:
                    op = MotionBlur(
                        poses.to(device=device, dtype=dtype),
                        weights.to(device=device, dtype=dtype),
                        (size, size),
                        mask=original.mask.to(device),
                    )
                    observed = example.observed.to(device=device, dtype=dtype)
                    rhs = op.adjoint(observed) + rho * observed
                    normalizer = float(rhs.norm())
                    for budget in CONFIG["budgets"]:
                        started = perf_counter()
                        result = conjugate_gradient(
                            lambda x, op=op, rho=rho: op.adjoint(op.forward(x)) + rho * x,
                            rhs,
                            initial=observed,
                            steps=budget,
                            rtol=CONFIG["rtol"],
                            atol=CONFIG["atol"],
                        )
                        result.image.cpu()
                        row = {
                            "seed": seed,
                            "size": size,
                            "multiplier": multiplier,
                            "rho": rho,
                            "device": device,
                            "dtype": str(dtype),
                            "budget": budget,
                            "iterations": result.iterations,
                            "true_relative_residual": result.residual_norm / normalizer,
                            "converged": result.converged,
                            "finite": bool(result.image.isfinite().all()),
                            "wall_seconds": perf_counter() - started,
                        }
                        rows.append(row)
                        with (output / "cases.jsonl").open("a") as stream:
                            stream.write(json.dumps(row) + "\n")
                print(
                    json.dumps(
                        {
                            "seed": seed,
                            "size": size,
                            "multiplier": multiplier,
                            "completed_solves": len(rows),
                        }
                    ),
                    flush=True,
                )
    acceptable = [
        budget
        for budget in CONFIG["budgets"]
        if all(r["converged"] and r["finite"] for r in rows if r["budget"] == budget)
    ]
    report = {
        "config": CONFIG,
        "scope": "first-stage development diagnosis, no benchmark quality selection",
        "mps_available": torch.backends.mps.is_available(),
        "smallest_all_case_cap": min(acceptable) if acceptable else None,
        "rows": rows,
        "dense_references": dense_rows,
        "source_hashes": {
            name: sha256(Path(__file__).with_name(name))
            for name in [
                "solver_study.py",
                "cg_diagnostics.py",
                "solver.py",
                "operator.py",
                "synthetic.py",
                "motion_field.py",
                "pnp.py",
            ]
        },
    }
    (output / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    return report
