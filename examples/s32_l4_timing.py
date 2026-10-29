#!/usr/bin/env python3
"""019 §32 L4 timing smoke of the joint training step (auditor-specified, 29 Oct).

    python examples/s32_l4_timing.py build --out CROPS.pt [--poses cg_conv.json]   (local, CPU)
    python examples/s32_l4_timing.py time --crops CROPS.pt --out DIR --device cuda  (the VM)

build: the first train crops (draw 0, 384², s30_table's crop) whose pose count P falls in each
band: the tail (P ≥ 190), the p95 (84–90) and the median (35–39) of the 200-crop count
(019 §32 stage 3b); saved as ChainBatch items plus the measured 200-crop pose list.
time: one joint training step (ChainLightningModule, configs/s32/joint, float32, cap 300) per
crop × (σ, c) ∈ {(255, 1) the slow corner, (49, 0.245) the fair re-fit} × 2 repeats at batch 1,
then 2 batch-8 steps of the median crop (the batching overhead). (σ, c) are pinned (the predictor
is bypassed: its cost is negligible). Records seconds, CG iterations/converged per solve, peak
CUDA memory and GPU utilisation; writes DIR/timing.json. Mechanics and timing only: no learning.
"""

from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
import threading
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).parent))

BANDS = {"tail": (190, 10_000), "p95": (84, 90), "median": (35, 39)}
POINTS = {"corner": (255.0, 1.0), "refit": (49.0, 0.245)}
REPEATS, BATCH8_STEPS = 2, 2


def build(out: Path, poses: Path | None) -> None:
    import r27_refiner as r27
    import s30_table as tab
    from gamma_wrap import FLOOR

    from gyrorestore import rsblur
    from gyrorestore.drunet import sigma_u_quantiles
    from gyrorestore.pnp import blind_sigma

    starts, st = tab.stream(tab.ROOT)
    mats, dev, items = rsblur.matrices(), torch.device("cpu"), {}
    for case in tab.table_ids("train"):
        k, p, rng = tab.draw_of(case, 0)
        op = r27.operator(case, p, starts, st, 0, dev)
        got = tab.crop_of(op, rng)
        if got is None:
            continue
        top, left, cop = got
        n = len(cop.weights)
        band = next((b for b, (lo, hi) in BANDS.items() if lo <= n <= hi and b not in items), None)
        if band is None:
            continue
        noisy, sharp = r27.observed(case, p, mats)
        light = tab.light_y(noisy)
        sigma_n = max(blind_sigma(noisy.numpy(), op.mask.numpy() & ~light), FLOOR)
        w = (slice(top, top + 384), slice(left, left + 384))
        y = noisy.permute(2, 0, 1).float()[:, w[0], w[1]].contiguous()
        g = torch.Generator().manual_seed(case)
        items[band] = {
            "case": torch.tensor(case), "k": torch.tensor(k), "draw": torch.tensor(0),
            "y": y, "sharp": torch.from_numpy(sharp[w]).permute(2, 0, 1).float() / 255,
            "support": torch.from_numpy(cop.mask.numpy() & ~light[w]),
            "light": torch.from_numpy(light[w])[None].float(),
            "poses": (cop.homographies.float(), cop.weights.float()),
            "sigma_n": torch.tensor(sigma_n), "sigma_n_hp": torch.tensor(sigma_n),
            "sigma_u_q": sigma_u_quantiles(y),  # the crop's, not the full frame's: timing only
            "inputs_h": torch.rand(9, 180, 320, generator=g),
            "inputs_hp": torch.rand(9, 180, 320, generator=g),
            "table_l1": torch.rand(9, 7, generator=g),
        }  # fmt: skip
        print("CROP", band, case, n, flush=True)
        if len(items) == len(BANDS):
            break
    dist = json.loads(poses.read_text())["poses"] if poses else None
    torch.save({"items": items, "pose_counts_200": dist}, out)


class GpuSampler(threading.Thread):
    """nvidia-smi utilisation every 0.5 s while running (None without nvidia-smi)."""

    def __init__(self) -> None:
        super().__init__(daemon=True)
        self.samples: list[float] = []
        self.stop = threading.Event()

    def run(self) -> None:
        cmd = ["nvidia-smi", "--query-gpu=utilization.gpu", "--format=csv,noheader,nounits"]
        while not self.stop.is_set():
            try:
                self.samples.append(float(subprocess.check_output(cmd, text=True).split()[0]))
            except (OSError, subprocess.CalledProcessError, ValueError, IndexError):
                return
            self.stop.wait(0.5)

    def mean(self) -> float | None:
        return sum(self.samples) / len(self.samples) if self.samples else None


def step(m, batch, point: tuple[float, float], device: torch.device) -> dict:
    """One joint training step (forward, loss, backward) at a pinned (σ, c)."""
    n = len(batch)
    s0, c0 = point
    log_s = torch.full((n,), math.log(s0), device=device, requires_grad=True)
    log_c = torch.full((n,), math.log(c0), device=device, requires_grad=True)
    m.model.predict_params = lambda *_: (log_s, log_c)
    m.model.cg_stats.clear()
    m.zero_grad(set_to_none=True)
    cuda = device.type == "cuda"
    if cuda:
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
    gpu = GpuSampler()
    gpu.start()
    t = time.perf_counter()
    out = m.outputs(batch)
    terms = m.loss_fns["chain"](out, batch)
    (terms["image_l1"] + 0.1 * terms["table_l1"]).backward()
    if cuda:
        torch.cuda.synchronize()
    seconds = time.perf_counter() - t
    gpu.stop.set()
    gpu.join()
    return {
        "seconds": seconds,
        "batch": n,
        "cg": [dict(s) for s in m.model.cg_stats],
        "peak_cuda_gb": torch.cuda.max_memory_allocated() / 2**30 if cuda else None,
        "gpu_util_mean": gpu.mean(),
        "finite_grad": bool(torch.isfinite(log_s.grad).all() and torch.isfinite(log_c.grad).all()),
    }


def save(record: dict, out: Path) -> None:
    """timing.json, rewritten whole after every row (atomic rename)."""
    tmp = out / "timing.json.tmp"
    tmp.write_text(json.dumps(record, indent=1) + "\n")
    tmp.replace(out / "timing.json")


def timing(
    crops: Path, out: Path, device: torch.device, drunet: str | None, commit_file: Path | None
) -> None:
    from gyrorestore.training.config import load_config
    from gyrorestore.training.datasets.chain import collate
    from gyrorestore.training.lightning_modules.chain_module import ChainLightningModule
    from gyrorestore.training.runners.training_runner import _git_commit, _git_dirty

    out.mkdir(parents=True, exist_ok=True)
    data = torch.load(crops, weights_only=False)
    cfg = load_config("gyrorestore.training.configs.s32.joint")
    if drunet:
        cfg.model.drunet.checkpoint = drunet
    m = ChainLightningModule(cfg).to(device).train()
    commit, dirty = _git_commit(), _git_dirty()
    if commit is None:  # a git-archive tree (the VM): the job writes the archived commit
        stamp = Path("/content/commit.txt") if commit_file is None else commit_file
        if not stamp.exists():
            raise RuntimeError("no git commit: neither .git nor the commit file exists")
        commit = stamp.read_text().strip()
    record = {"git_commit": commit, "git_dirty": dirty, "device": str(device),
              "gpu": torch.cuda.get_device_name() if device.type == "cuda" else None,
              "dtype": "float32", "cg_steps": m.cg_steps, "crops": {}, "rows": [],
              "pose_counts_200": data["pose_counts_200"], "complete": False}  # fmt: skip
    items = data["items"]
    for band, item in items.items():
        record["crops"][band] = {"case": int(item["case"]), "poses": len(item["poses"][1])}
    warm = collate([items["median"]]).to(device)  # CUDA/cuFFT warm-up, not recorded
    step(m, warm, POINTS["refit"], device)
    for band, item in items.items():
        batch = collate([item]).to(device)
        for name, point in POINTS.items():
            for r in range(REPEATS):
                row = {"band": band, "point": name, "repeat": r, **step(m, batch, point, device)}
                record["rows"].append(row)
                save(record, out)  # a timeout still leaves every finished row
                print("ROW", json.dumps(row), flush=True)
    batch8 = collate([items["median"]] * 8).to(device)
    for r in range(BATCH8_STEPS):
        row = {"band": "median×8", "point": "refit", "repeat": r,
               **step(m, batch8, POINTS["refit"], device)}  # fmt: skip
        record["rows"].append(row)
        save(record, out)
        print("ROW", json.dumps({k: v for k, v in row.items() if k != "cg"}), flush=True)
    record["complete"] = True
    save(record, out)
    print("TIMING_DONE", out / "timing.json", flush=True)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("--out", type=Path, required=True)
    b.add_argument("--poses", type=Path)
    t = sub.add_parser("time")
    t.add_argument("--crops", type=Path, required=True)
    t.add_argument("--out", type=Path, required=True)
    t.add_argument("--device", default="cuda")
    t.add_argument("--drunet")
    t.add_argument("--commit-file", type=Path, help="default /content/commit.txt without .git")
    a = ap.parse_args(argv)
    if a.cmd == "build":
        build(a.out, a.poses)
    else:
        timing(a.crops, a.out, torch.device(a.device), a.drunet, a.commit_file)


if __name__ == "__main__":
    main()
