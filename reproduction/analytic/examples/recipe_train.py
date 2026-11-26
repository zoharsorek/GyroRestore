#!/usr/bin/env python3
"""Protocol 016: train the H-recipe network on S train with on-the-fly gyro corruption.

PROTOCOL: 016 sections 2-5 and 7 (tag freeze-016). Per step, on the device and in batch:
  corrupt   the clean full-stream window (S train, 19 samples around the 11 exposure
            samples) by recipe.draw_corruption at the ramp strength min(1, step / ramp);
  network   RecipeNet on the 128-step grid of the measured gyro (accelerometer missing);
  recipe    measured + delta at the exposure samples -> recipe.homographies (pose count
            from the clean gyro on the full frame, precomputed once per image);
  mask      E3: the crop's full-exposure mask of the CLEAN analytic H, minus sat_mask;
  loss      L_fwd / 0.01 + L_omega / 0.02 + 0.1 L_fid + 0.01 L_smooth, L_fwd against
            y = RSBlur(avg_blur crop) (rsblur.synthesize, train.py draws).

--smoke (016 §7.6, the only mode until the user approves a run): non-dev S train images
only, both learning-rate candidates {3e-4, 1e-3} with the 200-step warm-up, for --steps
steps each. Records step time, data wait, GPU utilisation (nvidia-smi), peak memory and
every train loss. Nothing is evaluated on S dev, V1 or R.

    uv run --frozen python examples/recipe_train.py --smoke --root data/GyroBlur-Synth \\
        --device cuda --steps 300
"""

import argparse
import json
import os
import subprocess
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from gyrorestore import recipe, rsblur
from gyrorestore.benchmark import K
from gyrorestore.data import listing

CROP, PAD, WARMUP = 256, 4, 200
LEARNING_RATES = (3e-4, 1e-3)
SHAPE = (720, 1280)
PRESENT = torch.tensor([True] * 3 + [False] * 3)


def windows(root, ids):
    """Per image: 19 window times (s, relative to exposure start) and clean rates."""
    starts = [
        int(x) for x in (root / "train/GyroBlur-Synth_train_starting_point.txt").read_text().split()
    ]
    rows = [line.split() for line in (root / "gyro_train.txt").read_text().splitlines()]
    t_ns = np.array([int(r[0]) for r in rows], np.int64)
    rates = np.array([[float(v) for v in r[1:]] for r in rows])
    times, values = [], []
    for i in ids:
        s = starts[i - 1]
        span = slice(s - PAD, s + 11 + PAD)
        times.append((t_ns[span] - t_ns[s]) * 1e-9)
        values.append(rates[span])
    return torch.tensor(np.array(times)), torch.tensor(np.array(values))


class Crops(torch.utils.data.Dataset):
    """`crops` random 256 x 256 crops per decoded image of sharp, avg_blur and sat_mask
    (uint8), with their offsets: one PNG decode serves several crops (016 §7.3)."""

    def __init__(self, root, ids, crops):
        self.root, self.ids, self.crops = root, ids, crops

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, index):
        x = torch.randint(SHAPE[1] - CROP + 1, (self.crops,))
        y = torch.randint(SHAPE[0] - CROP + 1, (self.crops,))

        def read(kind):
            with Image.open(self.root / f"train/{kind}/{self.ids[index]:06d}.png") as image:
                full = np.asarray(image.convert("RGB"))
            return torch.stack([torch.from_numpy(full[j : j + CROP, i : i + CROP].copy())
                                for i, j in zip(x.tolist(), y.tolist(), strict=True)])  # fmt: skip

        repeated = torch.full((self.crops,), index)
        return repeated, torch.stack((x, y), 1), read("sharp"), read("avg_blur"), read("sat_mask")


def step_loss(net, batch, data, strength, mats, device, geo, rng):
    index, offset, sharp, blur, sat = (t.flatten(0, 1) for t in batch)
    times, clean, counts = (t[index].to(device, non_blocking=True) for t in data)
    sharp, blur, sat = (
        t.to(device, non_blocking=True).float().div(255) for t in (sharp, blur, sat)
    )
    exposure = slice(PAD, PAD + 11)
    start, end = times[:, PAD], times[:, PAD + 10]
    measured = recipe.corrupt(
        times, clean, recipe.draw_corruption(len(index), times.shape[1], strength)
    )
    grid, absolute = recipe.grid_times(start, end)
    gyro = recipe.interp(times, measured, absolute).transpose(1, 2)
    imu = torch.cat((gyro, torch.zeros_like(gyro)), 1).float()
    tau = (end - start).float()
    meta = torch.stack(
        (
            tau,
            *(
                torch.full_like(tau, v)
                for v in (
                    K[0, 0] / SHAPE[1],
                    K[0, 2] / SHAPE[1],
                    K[1, 2] / SHAPE[0],
                    SHAPE[1] / SHAPE[0],
                )
            ),
        ),
        1,
    )
    with torch.autocast("cuda", torch.bfloat16, enabled=device.type == "cuda"):
        delta = net(imu, PRESENT.to(device).expand(len(index), -1), grid.float(), meta)
    delta = delta.to(geo)
    exp_times = times[:, exposure].contiguous()
    corrected = measured[:, exposure] + recipe.interp(absolute, delta.transpose(1, 2), exp_times)
    k = recipe.crop_intrinsics(torch.tensor(K, dtype=geo, device=device), offset.to(device))
    h, w = recipe.homographies(exp_times, corrected, k, start, end, counts)
    with torch.no_grad():
        h_clean, _ = recipe.homographies(exp_times, clean[:, exposure], k, start, end, counts)
        _, mask = recipe.render(sharp.permute(0, 3, 1, 2)[:, :1], h_clean, w)
        mask = mask & (sat.amax(-1) == 0)
        y = torch.stack(
            [
                rsblur.synthesize(b, s, rsblur.sample(rng), mats)
                for b, s in zip(blur, sat, strict=True)
            ]
        ).permute(0, 3, 1, 2)
    prediction, _ = recipe.render(sharp.permute(0, 3, 1, 2), h, w)
    fwd = ((prediction - y).abs() * mask[:, None]).sum() / (3 * mask.sum()).clamp_min(1)
    omega = (corrected - clean[:, exposure]).abs().mean()
    fid = (delta / 0.02).square().mean()
    smooth = (gyro + delta).diff(n=2, dim=-1).square().mean()
    terms = {"fwd": fwd, "omega": omega, "fid": fid, "smooth": smooth}
    loss = fwd / 0.01 + omega / 0.02 + 0.1 * fid + 0.01 * smooth
    return loss, {k: float(v.detach()) for k, v in terms.items()} | {
        "mask": float(mask.float().mean())
    }


def gpu_monitor():
    try:
        return subprocess.Popen(
            [
                "nvidia-smi",
                "--query-gpu=utilization.gpu,memory.used",
                "--format=csv,noheader,nounits",
                "-lms",
                "250",
            ],
            stdout=subprocess.PIPE,
            text=True,
        )
    except FileNotFoundError:
        return None


def train(args, ids, lr, device):
    torch.manual_seed(0)
    geo = torch.float64 if device.type == "cuda" else torch.float32
    times, clean = windows(args.root, ids)
    counts = torch.cat(
        [
            recipe.pose_counts(
                t.to(device),
                c.to(device),
                torch.tensor(K, dtype=t.dtype, device=device),
                t[:, PAD].to(device),
                t[:, PAD + 10].to(device),
                SHAPE,
            ).cpu()
            for t, c in zip(times[:, :].split(256), clean.split(256), strict=True)
        ]
    )
    data = (times.to(geo), clean.to(geo), counts)
    loader = torch.utils.data.DataLoader(
        Crops(args.root, ids, args.crops),
        batch_size=args.batch // args.crops,
        shuffle=True,
        drop_last=True,
        num_workers=args.workers,
        pin_memory=device.type == "cuda",
        persistent_workers=args.workers > 0,
    )
    net = recipe.RecipeNet().to(device)
    optimizer = torch.optim.Adam(net.parameters(), lr=lr)
    mats = tuple(m.to(device) for m in rsblur.matrices())
    rng = np.random.default_rng(0)
    rows, step, ramp = [], 0, max(1, args.steps // 2)
    monitor = gpu_monitor() if device.type == "cuda" else None
    wait_start = time.perf_counter()
    while step < args.steps:
        for batch in loader:
            ready = time.perf_counter()
            for group in optimizer.param_groups:
                group["lr"] = lr * min(1.0, (step + 1) / WARMUP)
            loss, terms = step_loss(net, batch, data, min(1.0, step / ramp), mats, device, geo, rng)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            if device.type == "cuda":
                torch.cuda.synchronize()
            done = time.perf_counter()
            rows.append(
                {
                    "step": step,
                    "loss": loss.item(),
                    "wait_s": ready - wait_start,
                    "step_s": done - ready,
                }
                | terms
            )
            if step % 25 == 0:
                print(
                    lr,
                    step,
                    f"{loss.item():.3f}",
                    f"wait {ready - wait_start:.3f}s step {done - ready:.3f}s",
                    flush=True,
                )
            wait_start, step = time.perf_counter(), step + 1
            if step >= args.steps:
                break
    usage = []
    if monitor is not None:
        monitor.terminate()
        usage = [
            list(map(float, line.split(",")))
            for line in monitor.stdout.read().splitlines()
            if line.strip()
        ]
    timed = rows[5:] or rows
    return {
        "lr": lr,
        "params": sum(p.numel() for p in net.parameters()),
        "pose_count_range": [int(counts.min()), int(counts.max())],
        "mean_step_s": float(np.mean([r["step_s"] for r in timed])),
        "mean_wait_s": float(np.mean([r["wait_s"] for r in timed])),
        "gpu_util_mean": float(np.mean([u[0] for u in usage])) if usage else None,
        "gpu_memory_used_max_mib": max((u[1] for u in usage), default=None),
        "peak_allocated_gib": torch.cuda.max_memory_allocated() / 2**30
        if device.type == "cuda"
        else None,
        "rows": rows,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--root", type=Path, default=Path("data/GyroBlur-Synth"))
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--steps", type=int, default=300)
    parser.add_argument("--workers", type=int, default=max(4, (os.cpu_count() or 6) - 2))
    parser.add_argument("--batch", type=int, default=8, help="crops per step")
    parser.add_argument("--crops", type=int, default=1, help="crops per decoded image")
    parser.add_argument("--out", type=Path, default=Path("reports/recipe-smoke.json"))
    args = parser.parse_args()
    if args.batch % args.crops:
        parser.error("--batch must be a multiple of --crops")
    if not args.smoke:
        raise SystemExit("training needs the user's go-ahead and 016's pre-run amendment")
    dev = set(json.loads(Path("reports/s-dev-split.json").read_text())["dev_ids"])
    on_disk = sorted(
        int(p.stem) for p in listing((args.root / "train/sharp").glob("*.png")) if p.stem.isdigit()
    )
    ids = [i for i in on_disk if i not in dev]
    assert ids and not dev & set(ids)
    device = torch.device(args.device)
    report = {
        "protocol": "016 §7.6 smoke",
        "batch": args.batch,
        "crops_per_image": args.crops,
        "workers": args.workers,
        "train_images": len(ids),
        "device": str(device),
    }
    if device.type == "cuda":
        report["gpu"] = torch.cuda.get_device_name()
    report["runs"] = [train(args, ids, lr, device) for lr in LEARNING_RATES]
    args.out.write_text(json.dumps(report, indent=1) + "\n")
    for run in report["runs"]:
        print({k: v for k, v in run.items() if k != "rows"})


if __name__ == "__main__":
    main()
