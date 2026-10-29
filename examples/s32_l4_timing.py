#!/usr/bin/env python3
"""019 §32 L4 timing smokes of the joint training step (auditor-specified, 29 Oct).

    python examples/s32_l4_timing.py build --out CROPS.pt [--poses cg_conv.json]   (local, CPU)
    python examples/s32_l4_timing.py build-full --crops CROPS.pt --out FULL.pt       (local, CPU)
    python examples/s32_l4_timing.py time --crops CROPS.pt [--full FULL.pt] --out DIR --device cuda

build: the first train crops (draw 0, 384², s30_table's crop) whose pose count P falls in each
band: the tail (P ≥ 190), the p95 (84–90) and the median (35–39) of the 200-crop count
(019 §32 stage 3b); saved as ChainBatch items plus the measured 200-crop pose list.
build-full: the same three cases (same draw) as full 720×1280 frames with the full operator.
time: joint training steps (ChainLightningModule, configs/s32/joint, float32, cap 300) at a pinned
(σ, c) ∈ {(255, 1) the slow corner, (49, 0.245) the fair re-fit} (the predictor is bypassed: its
cost is negligible). Without --full (smoke 1, 9f457fb): crop × point × 2 repeats, then 2 batch-8
steps of the median crop. With --full (smoke 2): crop × point and the batch-8 step, each with
deterministic algorithms OFF and ON (ON exactly as Lightning's deterministic="warn" sets it);
then, deterministic ON, full frames at the re-fit point with the operator cached and streamed per
pose, and the median full frame at the corner (cached). Each row has a timeout and records OOM
instead of dying. Records seconds, CG iterations/converged per solve, peak CUDA memory and GPU
utilisation; writes DIR/timing.json after every row. Mechanics and timing only: no learning.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any

import torch
from torch import Tensor

sys.path.insert(0, str(Path(__file__).parent))

BANDS = {"tail": (190, 10_000), "p95": (84, 90), "median": (35, 39)}
POINTS = {"corner": (255.0, 1.0), "refit": (49.0, 0.245)}
REPEATS, BATCH8_STEPS = 2, 2
ROW_TIMEOUT = {"crop": 300, "full": 600}  # s; smoke 2 (auditor: per-row timeouts)


class RowTimeout(Exception):
    """A row ran past its timeout."""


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


def build_full(crops: Path, out: Path) -> None:
    """The crop cases as full frames: same draw, the full operator's poses and support."""
    import r27_refiner as r27
    import s30_table as tab

    from gyrorestore import rsblur
    from gyrorestore.drunet import sigma_u_quantiles

    starts, st = tab.stream(tab.ROOT)
    mats, items = rsblur.matrices(), {}
    for band, crop in torch.load(crops, weights_only=False)["items"].items():
        case = int(crop["case"])
        k, p, _ = tab.draw_of(case, 0)
        op = r27.operator(case, p, starts, st, 0, torch.device("cpu"))
        noisy, sharp = r27.observed(case, p, mats)
        light = tab.light_y(noisy)
        y = noisy.permute(2, 0, 1).float().contiguous()
        items[band] = {
            **{key: crop[key] for key in ("case", "k", "draw", "sigma_n", "sigma_n_hp",
                                           "inputs_h", "inputs_hp", "table_l1")},
            "y": y, "sharp": torch.from_numpy(sharp).permute(2, 0, 1).float() / 255,
            "support": torch.from_numpy(op.mask.numpy() & ~light),
            "light": torch.from_numpy(light)[None].float(),
            "poses": (op.homographies.float(), op.weights.float()),
            "sigma_u_q": sigma_u_quantiles(y),
        }  # fmt: skip
        print("FULL", band, case, len(op.weights), tuple(y.shape), flush=True)
    torch.save({"items": items}, out)


def build_geometry(crops: Path, out: Path) -> None:
    """Smoke 3: each timing crop's hprime.Geometry (its seeded s30 crop box, recomputed), the
    observed gyro RecipeNet reads (s30_table.gyro_of) and the true recipe labels."""
    import r27_refiner as r27
    import s30_table as tab

    from gyrorestore import hprime
    from gyrorestore.benchmark import K
    from gyrorestore.recipe_head import labels

    starts, st = tab.stream(tab.ROOT)
    items = {}
    for band, crop in torch.load(crops, weights_only=False)["items"].items():
        case = int(crop["case"])
        k, p, rng = tab.draw_of(case, 0)
        op = r27.operator(case, p, starts, st, 0, torch.device("cpu"))
        top, left, cop = tab.crop_of(op, rng)
        if not torch.allclose(cop.homographies.float(), crop["poses"][0]):
            raise RuntimeError(f"{band}: recomputed crop box disagrees with crops.pt")
        g = hprime.geometry(case, 0, p, (top, left), len(cop.weights), starts, st, K)
        items[band] = {"geometry": g, "box": (top, left),
                       "gyro": torch.as_tensor(tab.gyro_of(case, p, starts, st, 0)),
                       "recipe": labels(vars(p))}  # fmt: skip
        print("GEOMETRY", band, case, (top, left), len(cop.weights), flush=True)
    torch.save({"items": items}, out)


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


def guarded(m, batch_fn, point, device, timeout: int) -> dict:
    """step() under a timeout; a timeout or OOM becomes the row's status instead of an exit.
    The row's operators and batch are freed either way (an aborted backward never drops its
    cached operator), so the next row starts clean."""

    def alarm(*_):
        raise RowTimeout

    signal.signal(signal.SIGALRM, alarm)
    signal.alarm(timeout)
    t, batch = time.perf_counter(), None
    try:
        batch = batch_fn()
        return {"status": "ok", **step(m, batch, point, device)}
    except RowTimeout:
        return {"status": "timeout", "seconds": time.perf_counter() - t}
    except torch.cuda.OutOfMemoryError:
        peak = torch.cuda.max_memory_allocated() / 2**30
        return {"status": "oom", "seconds": time.perf_counter() - t, "peak_cuda_gb": peak}
    finally:
        signal.alarm(0)
        for op in getattr(batch, "ops", None) or ():
            op.drop_cache()
        del batch
        m.zero_grad(set_to_none=True)
        m.model.cg_stats.clear()
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()


def timing(
    crops: Path,
    out: Path,
    device: torch.device,
    drunet: str | None,
    commit_file: Path | None,
    full: Path | None = None,
    geom: Path | None = None,
) -> None:
    from gyrorestore.training import datasets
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

    def emit(row: dict) -> None:
        if record["rows"] and record["rows"][-1].get("status") == "oom":
            row["after_oom"] = True  # read with care: the previous row ran out of memory
        record["rows"].append(row)
        save(record, out)  # a timeout still leaves every finished row
        printed = {k: v for k, v in row.items() if k != "cg"}
        if row.get("cg"):  # the log alone must carry convergence (smoke 3 lost timing.json)
            keys = ("forward", "refine", "adjoint")
            printed["cg"] = [[c.get(f"{k}_iters") for k in keys]
                             + [all(c.get(f"{k}_converged", True) for k in keys)]
                             for c in row["cg"]]  # fmt: skip
        print("ROW", json.dumps(printed), flush=True)

    warm = collate([items["median"]]).to(device)  # CUDA/cuFFT warm-up, not recorded
    step(m, warm, POINTS["refit"], device)
    if full is None:  # smoke 1 (9f457fb), unchanged
        for band, item in items.items():
            batch = collate([item]).to(device)
            for name, point in POINTS.items():
                for r in range(REPEATS):
                    emit({"band": band, "point": name, "repeat": r,
                          **step(m, batch, point, device)})  # fmt: skip
        batch8 = collate([items["median"]] * 8).to(device)
        for r in range(BATCH8_STEPS):
            emit({"band": "median×8", "point": "refit", "repeat": r,
                  **step(m, batch8, POINTS["refit"], device)})  # fmt: skip
    elif geom is not None:  # smoke 3 (019 §32: gather adjoint, reproducibility, fully joint)
        smoke3(m, cfg, items, torch.load(geom, weights_only=False)["items"],
               None if full is None else torch.load(full, weights_only=False)["items"],
               device, emit)  # fmt: skip
    else:  # smoke 2: deterministic OFF/ON on crops, then full frames (deterministic ON)
        for det in (False, True):
            torch.use_deterministic_algorithms(det, warn_only=True)
            for band, item in items.items():
                for name, point in POINTS.items():
                    emit({"kind": "crop", "band": band, "point": name, "deterministic": det,
                          **guarded(m, lambda i=item: collate([i]).to(device), point, device,
                                    ROW_TIMEOUT["crop"])})  # fmt: skip
            emit({"kind": "crop", "band": "median×8", "point": "refit", "deterministic": det,
                  **guarded(m, lambda: collate([items["median"]] * 8).to(device),
                            POINTS["refit"], device, ROW_TIMEOUT["crop"])})  # fmt: skip
        torch.use_deterministic_algorithms(True, warn_only=True)
        frames = torch.load(full, weights_only=False)["items"]
        record["full"] = {b: {"case": int(i["case"]), "poses": len(i["poses"][1]),
                              "shape": list(i["y"].shape)} for b, i in frames.items()}  # fmt: skip
        plan = [(b, "refit", c) for b in ("median", "p95", "tail") for c in ("cached", "streamed")]
        plan.append(("median", "corner", "cached"))
        default = datasets.chain.CROP_CACHE_ENTRIES
        for band, name, cache in plan:
            datasets.chain.CROP_CACHE_ENTRIES = 10**12 if cache == "cached" else 0
            emit({"kind": "full", "band": band, "point": name, "operator": cache,
                  "deterministic": True,
                  **guarded(m, lambda i=frames[band]: collate([i]).to(device), POINTS[name],
                            device, ROW_TIMEOUT["full"])})  # fmt: skip
        datasets.chain.CROP_CACHE_ENTRIES = default
    record["complete"] = True
    save(record, out)
    print("TIMING_DONE", out / "timing.json", flush=True)


def fingerprint(m, batch, point, device) -> tuple[Tensor, list[Tensor]]:
    """One joint step at a pinned (σ, c): the loss and every gradient (pinned params included)."""
    n = len(batch)
    log_s = torch.full((n,), math.log(point[0]), device=device, requires_grad=True)
    log_c = torch.full((n,), math.log(point[1]), device=device, requires_grad=True)
    m.model.predict_params = lambda *_: (log_s, log_c)
    m.zero_grad(set_to_none=True)
    terms = m.loss_fns["chain"](m.outputs(batch), batch)
    loss = terms["image_l1"] + 0.1 * terms["table_l1"]
    loss.backward()
    grads = [log_s.grad, log_c.grad] + [q.grad for q in m.parameters() if q.grad is not None]
    return loss.detach().clone(), [gr.detach().clone() for gr in grads]


def smoke3(m, cfg, items, geoms, frames, device, emit) -> None:
    """Rows: crops × {corner, refit} + batch 8 with deterministic OFF and ON (the gather adjoint);
    one step under warn_only=False (strict); the run-to-run pair (tail refit, deterministic ON,
    torch.equal of the loss and every gradient); the pose-gradient pass per crop; one fully joint
    step per crop at the refit point; the median full frame at the refit point (gather adjoint)."""
    from gyrorestore.chain import pose_gradient
    from gyrorestore.operator import MotionBlur
    from gyrorestore.training.datasets.chain import collate
    from gyrorestore.training.lightning_modules.chain_module import ChainLightningModule

    for det in (False, True):
        torch.use_deterministic_algorithms(det, warn_only=True)
        for band, item in items.items():
            for name, point in POINTS.items():
                emit({"kind": "crop", "band": band, "point": name, "deterministic": det,
                      **guarded(m, lambda i=item: collate([i]).to(device), point, device,
                                ROW_TIMEOUT["crop"])})  # fmt: skip
        emit({"kind": "crop", "band": "median×8", "point": "refit", "deterministic": det,
              **guarded(m, lambda: collate([items["median"]] * 8).to(device), POINTS["refit"],
                        device, ROW_TIMEOUT["crop"])})  # fmt: skip
    torch.use_deterministic_algorithms(True, warn_only=False)
    try:
        step(m, collate([items["median"]]).to(device), POINTS["refit"], device)
        strict = {"status": "ok"}
    except RuntimeError as e:  # a nondeterministic op left on the training path
        strict = {"status": "error", "error": str(e)[:400]}
    emit({"kind": "strict", "band": "median", "point": "refit", **strict})
    torch.use_deterministic_algorithms(True, warn_only=True)
    batch = collate([items["tail"]]).to(device)
    (l1, g1), (l2, g2) = (fingerprint(m, batch, POINTS["refit"], device) for _ in range(2))
    same = all(torch.equal(a, b) for a, b in zip(g1, g2, strict=True))
    emit({"kind": "repro", "band": "tail", "point": "refit", "grads": len(g1),
          "loss_equal": bool(torch.equal(l1, l2)), "grads_equal": same})  # fmt: skip
    for band, item in items.items():
        h, w = (t.to(device) for t in item["poses"])
        op = MotionBlur(h, w, tuple(item["y"].shape[-2:]), cache_entries=0)
        gen = torch.Generator(device=device).manual_seed(0)
        image, target = (torch.randn(6, *item["y"].shape[-2:], generator=gen, device=device)
                         for _ in range(2))  # fmt: skip
        if device.type == "cuda":
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
        t = time.perf_counter()
        grad = pose_gradient(op, image, target)
        if device.type == "cuda":
            torch.cuda.synchronize()
        emit({"kind": "pose_gradient", "band": band, "seconds": time.perf_counter() - t,
              "finite": bool(grad.isfinite().all()),
              "peak_cuda_gb": torch.cuda.max_memory_allocated() / 2**30
              if device.type == "cuda" else None})  # fmt: skip
    from gyrorestore.training.config import load_config

    fj = load_config("gyrorestore.training.configs.s32.full_joint")
    fj.model.drunet.checkpoint = cfg.model.drunet.checkpoint
    full_joint = ChainLightningModule(fj).to(device).train()

    def joint_batch(band: str) -> Any:
        g = geoms[band]
        extra = {"geometry": g["geometry"], "gyro": g["gyro"].float(), "recipe": g["recipe"]}
        return collate([{**items[band], **extra}]).to(device)

    for band in items:
        emit({"kind": "full_joint", "band": band, "point": "refit", "deterministic": True,
              **guarded(full_joint, lambda b=band: joint_batch(b), POINTS["refit"], device,
                        ROW_TIMEOUT["crop"])})  # fmt: skip
    # the production path's backward (pose gradient, hprime graph, RecipeNet) on CUDA (auditor)
    torch.use_deterministic_algorithms(True, warn_only=False)
    try:
        step(full_joint, joint_batch("median"), POINTS["refit"], device)
        strict = {"status": "ok"}
    except RuntimeError as e:
        strict = {"status": "error", "error": str(e)[:400]}
    emit({"kind": "strict_full_joint", "band": "median", "point": "refit", **strict})
    torch.use_deterministic_algorithms(True, warn_only=True)
    batch = joint_batch("tail")
    (l1, g1), (l2, g2) = (fingerprint(full_joint, batch, POINTS["refit"], device) for _ in range(2))
    same = all(torch.equal(a, b) for a, b in zip(g1, g2, strict=True))
    recipe_grads = sum(q.grad is not None for q in full_joint.model.recipe.parameters())
    emit({"kind": "repro_full_joint", "band": "tail", "point": "refit", "grads": len(g1),
          "recipe_grads": recipe_grads, "loss_equal": bool(torch.equal(l1, l2)),
          "grads_equal": same})  # fmt: skip
    if frames is not None:
        emit({"kind": "full", "band": "median", "point": "refit", "operator": "gather",
              "deterministic": True,
              **guarded(m, lambda: collate([frames["median"]]).to(device), POINTS["refit"],
                        device, ROW_TIMEOUT["full"])})  # fmt: skip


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
    t.add_argument("--full", type=Path, help="full-frame items (smoke 2)")
    t.add_argument("--geom", type=Path, help="crop geometry (smoke 3)")
    f = sub.add_parser("build-full")
    f.add_argument("--crops", type=Path, required=True)
    f.add_argument("--out", type=Path, required=True)
    gb = sub.add_parser("build-geometry")
    gb.add_argument("--crops", type=Path, required=True)
    gb.add_argument("--out", type=Path, required=True)
    a = ap.parse_args(argv)
    if a.cmd == "build":
        build(a.out, a.poses)
    elif a.cmd == "build-full":
        build_full(a.crops, a.out)
    elif a.cmd == "build-geometry":
        build_geometry(a.crops, a.out)
    else:
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")  # as Lightning's deterministic
        timing(a.crops, a.out, torch.device(a.device), a.drunet, a.commit_file, a.full, a.geom)


if __name__ == "__main__":
    main()
