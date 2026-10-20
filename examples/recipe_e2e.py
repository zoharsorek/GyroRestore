#!/usr/bin/env python3
"""019 §9E: end-to-end RecipeNet mini-probe on V1 (spec in docs/019-hypernet-draft.md §9E).

RecipeNet maps (blurry frame at 1/4 resolution + coordinates, gyro resampled to 32 samples)
to the 10 recipe parameters (t_d, b xyz, dr xyz, w xyz) as A2 + 3 SD tanh(out), last layer
zero-initialised (step 0 is exactly A2). Training: random 256^2 crops of the streamed
train videos, H(recipe) with K shifted to the crop and poses frozen at A2, restored by the
018 model (8 iterations, CG 10, floor3) with the 018 A7 fine-tuned DRUNet, frozen; loss =
MSE vs the sharp crop on the crop's A2 valid mask; only RecipeNet trains (Adam 1e-3, batch 4,
seed 0). Test: the 40 held-out frames (2 seeded per calibration video, never its calibration
frame) at full resolution, A2 vs RecipeNet with the same restorer, each arm its own valid
mask, V1 PSNR on sRGB bytes; D with a cluster bootstrap over videos (10,000, default_rng(0));
PASS iff D >= +0.3 dB and CI low > 0. Labelled "018 CG10 restorer".

    python examples/recipe_e2e.py train --train-root DIR --test-root DIR --drunet CKPT \\
        --finetuned END_PT --steps N --out-dir OUT [--device cuda] [--crop 256]
    python examples/recipe_e2e.py smoke ...   (local MPS: memory/time, pose-freeze check)
"""

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.checkpoint import checkpoint

sys.path.insert(0, str(Path(__file__).parent))
import gate_g  # noqa: E402
import u018_pilot  # noqa: E402

from gyrorestore.benchmark import (  # noqa: E402
    V1_CAMERA_FROM_IMU,
    V1_K,
    gyrodvd_metrics,
    read_gyrodvd_frame,
)
from gyrorestore.data import listing
from gyrorestore.geometry import exposure_homographies, pose_count  # noqa: E402
from gyrorestore.operator import MotionBlur  # noqa: E402
from gyrorestore.pnp import blind_sigma  # noqa: E402
from gyrorestore.refine import Refiner  # noqa: E402
from gyrorestore.solver import conjugate_gradient  # noqa: E402

T_D = 0.005
FLOOR = 7.65 / 255
GYRO_SAMPLES, GYRO_PAD = 32, 0.02
DOWN, CROP, BOUND = 4, 256, 3.0
MARGIN, RESAMPLES = 0.3, 10_000
FIT_ROWS = Path("reports/v1-transfer-ceiling/ceiling.rows.jsonl")
END_SHA = "c528735fdd675d1d29ca44419423fd22ef5adab7ff6c1a4702258091ec40f53b"


def a2_base():
    base = torch.zeros(10, dtype=torch.float64)
    base[0] = T_D
    return base


def spread():
    """Per-component SD of the 20 §7 oracle fits (t_d, b, dr from nuisance; w)."""
    rows = [json.loads(x)["fit"] for x in FIT_ROWS.read_text().splitlines() if x.strip()]
    values = np.array([r["nuisance"] + r["w"] for r in rows])
    return torch.from_numpy(values.std(axis=0))


class RecipeNet(nn.Module):
    def __init__(self, sd):
        super().__init__()
        # float64 on the CPU, never moved to the device (MPS has no float64)
        self.base, self.sd = a2_base(), sd.clone().double()
        widths = (5, 32, 64, 128, 128)
        layers = []
        for a, b in zip(widths[:-1], widths[1:], strict=True):
            layers += [nn.Conv2d(a, b, 3, stride=2, padding=1), nn.ReLU(inplace=True),
                       nn.Conv2d(b, b, 3, padding=1), nn.ReLU(inplace=True)]  # fmt: skip
        self.cnn = nn.Sequential(*layers)
        self.gyro = nn.Sequential(nn.Linear(3 * GYRO_SAMPLES, 64), nn.ReLU(inplace=True))
        self.head = nn.Sequential(nn.Linear(2 * 128 + 64, 128), nn.ReLU(inplace=True),
                                  nn.Linear(128, 10))  # fmt: skip
        nn.init.zeros_(self.head[-1].weight)
        nn.init.zeros_(self.head[-1].bias)

    def forward(self, image, gyro):
        """image B x 3 x h x w (1/4 res, linear), gyro B x 96 -> B x 10 physical recipe."""
        b, _, h, w = image.shape
        yy, xx = torch.meshgrid(
            torch.linspace(-1, 1, h, device=image.device),
            torch.linspace(-1, 1, w, device=image.device),
            indexing="ij",
        )
        coords = torch.stack((yy, xx))[None].expand(b, -1, -1, -1)
        f = self.cnn(torch.cat([image, coords], 1))
        f = torch.cat([f.mean((2, 3)), f.amax((2, 3)), self.gyro(gyro)], 1)
        out = self.head(f).cpu().double()
        return self.base + BOUND * self.sd * torch.tanh(out)


def gyro_input(frame):
    """Rates linearly resampled to GYRO_SAMPLES over the padded exposure, flattened."""
    t = np.linspace(frame["start"] - GYRO_PAD, frame["end"] + GYRO_PAD, GYRO_SAMPLES)
    return torch.tensor(np.concatenate([np.interp(t, frame["times"], frame["rates"][:, k])
                                        for k in range(3)]), dtype=torch.float32)  # fmt: skip


def net_inputs(frame):
    blur = torch.from_numpy(frame["blur"]).permute(2, 0, 1)
    return F.avg_pool2d(blur[None], DOWN)[0], gyro_input(frame)


class Geometry:
    """One frame's fixed recipe inputs (gyro, exposure, K, axis mapping); V1's by default."""

    def __init__(self, frame):
        self.times = torch.as_tensor(frame["times"], dtype=torch.float64)
        self.rates = torch.as_tensor(frame["rates"], dtype=torch.float64)
        self.start, self.end = frame["start"], frame["end"]
        self.k = torch.as_tensor(frame.get("k", V1_K), dtype=torch.float64)
        self.align = torch.as_tensor(frame.get("align", V1_CAMERA_FROM_IMU), dtype=torch.float64)

    def window_k(self, top, left):
        k = self.k.clone()
        k[0, 2] -= left
        k[1, 2] -= top
        return k

    def poses(self, k, shape, recipe):
        return pose_count(self.times, self.rates, k, self.start, self.end, shape,
                          camera_from_imu=self.align, nuisance=recipe[:7],
                          translation=recipe[7:])  # fmt: skip

    def operator(self, recipe, k, shape, poses, device, mask=None):
        h, w = exposure_homographies(self.times, self.rates, k, self.start, self.end,
                                     samples=poses, camera_from_imu=self.align,
                                     nuisance=recipe[:7], translation=recipe[7:])  # fmt: skip
        # cast on the CPU first: MPS has no float64 for the backward cast
        return MotionBlur(h.float().to(device), w.float().to(device), shape, mask=mask,
                          cache_entries=gate_g.CACHE)  # fmt: skip


def unroll(model, y, sigma_y, op, mask, context, use_checkpoint):
    """The 018 model's forward, with optional activation checkpointing per iteration."""
    rho, sigma = model.schedule(sigma_y, context)
    rhs = op.adjoint(y * mask)
    z = y

    def step(z, k):
        solve = conjugate_gradient(
            lambda v: op.adjoint(op.forward(v) * mask) + rho[k] * v,
            rhs + rho[k] * z, initial=z, steps=model.cg_steps, rtol=model.rtol, check=False,
        )  # fmt: skip
        return model.denoise(solve.image, sigma[k])

    for k in range(model.iterations):
        z = checkpoint(step, z, k, use_reentrant=False) if use_checkpoint else step(z, k)
    return z


def restorer(drunet, finetuned, device):
    state = torch.load(finetuned, map_location="cpu") if finetuned else None
    head = state is not None and any(k.startswith("head.") for k in state)  # 019 §13
    refiner = Refiner.from_state(state) if state and "refiner.intro.weight" in state else None
    model, _ = u018_pilot.build_model(
        drunet, "denoiser", 8, 10, torch.device("cpu"), head=head, refiner=refiner
    )
    if state is not None:
        model.load_state_dict(state)
    return model.eval().requires_grad_(False).to(device)


def noise(y_np, support):
    sigma = blind_sigma(y_np, support)
    context, _, _ = u018_pilot.noise_context(y_np, max(sigma, FLOOR))
    return sigma, context


def crop_loss(net, model, frame, geometry, rng, device, crop, use_checkpoint):
    """One training sample: random crop, H(RecipeNet recipe), restored, MSE on the A2 mask."""
    image, gyro = net_inputs(frame)
    recipe = net(image[None].to(device), gyro[None].to(device))[0].cpu()
    h, w = frame["blur"].shape[:2]
    top, left = int(rng.integers(h - crop + 1)), int(rng.integers(w - crop + 1))
    k = geometry.window_k(top, left)
    base = a2_base()
    poses = geometry.poses(k, (crop, crop), base)
    mask = geometry.operator(base, k, (crop, crop), poses, device).mask
    if mask.sum() < crop:  # nearly no full-exposure pixel inside this crop: skip
        return None
    window = (slice(top, top + crop), slice(left, left + crop))
    y_np = np.ascontiguousarray(frame["blur"][window])
    y = torch.from_numpy(y_np).permute(2, 0, 1).contiguous().to(device)
    x = torch.from_numpy(frame["sharp"][window]).permute(2, 0, 1).to(device)
    sigma, context = noise(y_np, mask.cpu().numpy())
    op = geometry.operator(recipe, k, (crop, crop), poses, device, mask=mask)
    m3 = mask[None].expand(3, -1, -1)
    out = unroll(model, y, sigma, op, m3, context, use_checkpoint)
    return ((out - x) * m3).square().sum() / m3.sum(), recipe


# ---------------------------------------------------------------- data


def frames_of(root):
    """(video dir, 1-based index) for every blurry frame under root/GyroVD_Syn_train."""
    out = []
    for video in sorted(listing((root / "GyroVD_Syn_train").glob("*/*"))):
        for path in sorted(listing((video / "blur").glob("[0-9]*_blur.png"))):
            out.append((video, int(path.name.split("_")[0])))
    return out


def held_out(test_root=None):
    """2 seeded frames per calibration video, never the calibration frame (019 §9E).

    Chosen from indices 1-100 (every calibration video has exactly these; checked 14 Oct), so
    the choice does not depend on which frames are on disk (the job gets only the 40)."""
    rng = np.random.default_rng(0)
    picks = json.loads(Path("reports/v1-a2-calibration.json").read_text())["frames"]
    out = []
    for pick in picks:
        choices = [i for i in range(1, 101) if i != pick["index"]]
        out += [(pick["video"], int(i)) for i in rng.choice(choices, 2, replace=False)]
    return out


# ---------------------------------------------------------------- test


def cluster_bootstrap(videos, gains):
    """Mean D and a 95 % CI resampling videos (all their frames) with replacement."""
    keys = sorted(set(videos))
    by = {k: [g for v, g in zip(videos, gains, strict=True) if v == k] for k in keys}
    rng = np.random.default_rng(0)
    means = []
    for _ in range(RESAMPLES):
        sample = rng.integers(0, len(keys), len(keys))
        values = [g for s in sample for g in by[keys[s]]]
        means.append(np.mean(values))
    return float(np.mean(gains)), [float(np.quantile(means, 0.025)),
                                   float(np.quantile(means, 0.975))]  # fmt: skip


def reading(delta, ci):
    return "PASS" if delta >= MARGIN and ci[0] > 0 else "FAIL"


def restore_full(model, frame, geometry, recipe, device):
    shape = frame["blur"].shape[:2]
    poses = geometry.poses(geometry.k, shape, recipe)
    op = geometry.operator(recipe, geometry.k, shape, poses, device)
    sigma, context = noise(frame["blur"], op.mask.cpu().numpy())
    y = torch.from_numpy(frame["blur"]).permute(2, 0, 1).contiguous().to(device)
    with torch.no_grad():
        out, _ = model(y, sigma, op, op.mask[None].expand(3, -1, -1), context)
    return out


def test(net, model, test_root, device, out_dir, frames=None):
    rows = []
    for video, index in held_out(test_root)[:frames]:
        frame = read_gyrodvd_frame(test_root / "GyroVD_Syn_train" / video, index)
        geometry = Geometry(frame)
        reference = gate_g.stored_reference(test_root / "GyroVD_Syn_train" / video, index)
        image, gyro = net_inputs(frame)
        with torch.no_grad():
            recipe = net(image[None].to(device), gyro[None].to(device))[0].cpu()
        row = {"video": video, "index": index, "recipe": recipe.tolist()}
        for arm, r in (("a2", a2_base()), ("recipenet", recipe)):
            out = restore_full(model, frame, geometry, r, device)
            row[arm] = gyrodvd_metrics(gate_g.srgb_bytes(out), reference)["psnr_db"]
        rows.append(row)
        with (out_dir / "test.rows.jsonl").open("a") as f:
            f.write(json.dumps(row) + "\n")
    gains = [r["recipenet"] - r["a2"] for r in rows]
    delta, ci = cluster_bootstrap([r["video"] for r in rows], gains)
    sd = net.sd.cpu()
    moved = torch.tensor([r["recipe"] for r in rows]) - a2_base()
    groups = GROUPS
    return {
        "frames": len(rows),
        "delta": delta,
        "ci": ci,
        "improved": float(np.mean(np.array(gains) > 0)),
        "reading": reading(delta, ci),
        "movement_sd": {g: float((moved[:, s].abs() / sd[s]).mean()) for g, s in groups.items()},
        "label": "018 CG10 restorer (not comparable with the §7 DPIR CG300 ceiling)",
    }


# ---------------------------------------------------------------- main


GROUPS = {"t_d": slice(0, 1), "b": slice(1, 4), "dr": slice(4, 7), "w": slice(7, 10)}
BUDGET_S, MAX_STEPS, TIMED, LR = 25 * 60, 1500, 10, 1e-3
SATURATED = 2.9


def stability(losses, saturation):
    """Auditor's UNSTABLE label: rising loss (last third > first third) or saturated outputs
    (more than half the batch with any |recipe - A2| / SD > 2.9, on average over the last
    third of the steps)."""
    third = max(len(losses) // 3, 1)
    rising = float(np.mean(losses[-third:])) > float(np.mean(losses[:third]))
    saturated = float(np.mean(saturation[-third:])) > 0.5
    return {"loss_rising": rising, "saturated": saturated, "unstable": rising or saturated}


class Frames:
    """Training frames decoded once into RAM (float16), handed out as float32."""

    def __init__(self, pool):
        self.pool, self.cache = pool, {}

    def __call__(self, n):
        if n not in self.cache:
            f = read_gyrodvd_frame(*self.pool[n])
            f["blur"], f["sharp"] = f["blur"].astype(np.float16), f["sharp"].astype(np.float16)
            self.cache[n] = f
        f = dict(self.cache[n])
        f["blur"], f["sharp"] = f["blur"].astype(np.float32), f["sharp"].astype(np.float32)
        return f


def train(args, device):
    torch.manual_seed(0)
    rng = np.random.default_rng(0)
    model = restorer(args.drunet, args.finetuned, device)
    net = RecipeNet(spread()).to(device)
    pool = frames_of(args.train_root)
    frames = Frames(pool)
    image, gyro = net_inputs(frames(0))
    with torch.no_grad():  # step 0 is exactly A2
        assert torch.equal(net(image[None].to(device), gyro[None].to(device))[0].cpu(), a2_base())
    optimizer = torch.optim.Adam(net.parameters(), lr=LR)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    began, steps, step = time.perf_counter(), args.max_steps, 0
    losses_log, saturation = [], []
    while step < steps:
        optimizer.zero_grad()
        losses, moved = [], []
        while len(losses) < args.batch:
            frame = frames(int(rng.integers(len(pool))))
            result = crop_loss(net, model, frame, Geometry(frame), rng, device, args.crop,
                               args.checkpoint)  # fmt: skip
            if result is None:
                continue
            loss, recipe = result
            (loss / args.batch).backward()
            losses.append(float(loss))
            moved.append((recipe.detach() - a2_base()).abs() / net.sd)
        optimizer.step()
        moved = torch.stack(moved)
        losses_log.append(float(np.mean(losses)))
        saturation.append(float((moved.amax(1) > SATURATED).float().mean()))
        step += 1
        if step == TIMED:  # steps rule (auditor): fit 25 min at the measured pace, cap 1,500
            pace = (time.perf_counter() - began) / TIMED
            steps = min(int(BUDGET_S // pace), args.max_steps)
            print("STEPS_RULE", f"{pace:.2f} s/step", steps, flush=True)
        if step % 25 == 0 or step == steps:
            groups = {g: round(float(moved[:, s].mean()), 4) for g, s in GROUPS.items()}
            # auditor: share of the batch with a saturated output, per group
            sat = {g: round(float((moved[:, s].amax(1) > SATURATED).float().mean()), 2)
                   for g, s in GROUPS.items()}  # fmt: skip
            print("STEP", step, f"{losses_log[-1]:.6f}", json.dumps(groups), "sat",
                  json.dumps(sat), flush=True)  # fmt: skip
    torch.save(net.state_dict(), args.out_dir / "recipenet.pt")
    summary = (
        {}
        if args.test_frames == 0
        else test(  # 0: engineering dry run
            net, model, args.test_root, device, args.out_dir, args.test_frames
        )
    )
    summary |= {"steps": steps, "stability": stability(losses_log, saturation)}
    if summary["stability"]["unstable"]:
        summary["reading"] = "UNSTABLE/SATURATED"  # auditor, before output
    (args.out_dir / "summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    print("PROBE", json.dumps(summary), flush=True)


def pose_freeze_check(frame, device, sd):
    """Auditor (b): at the +-3 SD corner recipes, H x with A2-frozen vs recomputed poses."""
    geometry = Geometry(frame)
    shape = frame["blur"].shape[:2]
    x = torch.from_numpy(frame["sharp"]).permute(2, 0, 1).contiguous().to(device)
    frozen = geometry.poses(geometry.k, shape, a2_base())
    out = {}
    for sign in (1, -1):
        recipe = a2_base() + sign * BOUND * sd
        fresh = geometry.poses(geometry.k, shape, recipe)
        a = geometry.operator(recipe, geometry.k, shape, frozen, device).forward(x)
        b = geometry.operator(recipe, geometry.k, shape, fresh, device).forward(x)
        mse = float((a - b).square().mean())
        out[sign] = {"poses": [frozen, fresh], "psnr": 10 * math.log10(1 / max(mse, 1e-20))}
    return out


def smoke(args, device):
    """Local: pose-freeze check, memory and s/step at 128^2/256^2 with and without checkpoint."""
    model = restorer(args.drunet, args.finetuned, device)
    net = RecipeNet(spread()).to(device)
    # the calibration frame of calibration video 0: dev already, never a held-out frame
    pick = json.loads(Path("reports/v1-a2-calibration.json").read_text())["frames"][0]
    frame = read_gyrodvd_frame(args.train_root / "GyroVD_Syn_train" / pick["video"], pick["index"])
    print("POSEFREEZE", json.dumps(pose_freeze_check(frame, device, net.sd.cpu())), flush=True)
    for crop in (128, 256):
        for use in (False, True):
            if device.type == "mps":
                torch.mps.empty_cache()
            rng = np.random.default_rng(0)
            tick = time.perf_counter()
            result = None
            while result is None:
                result = crop_loss(net, model, frame, Geometry(frame), rng, device, crop, use)
            loss = result[0]
            loss.backward()
            peak = torch.mps.driver_allocated_memory() / 1e9 if device.type == "mps" else None
            grads = sum(float(p.grad.abs().sum()) for p in net.parameters() if p.grad is not None)
            net.zero_grad()
            print("MEM", crop, "ckpt" if use else "plain", f"{time.perf_counter() - tick:.1f} s",
                  f"peak {peak} GB", f"loss {float(loss):.6f}", f"gradsum {grads:.3e}",
                  flush=True)  # fmt: skip
    # 20 steps on this one frame (batch 1, 128^2): the loss must move off A2
    optimizer = torch.optim.Adam(net.parameters(), lr=LR)
    rng = np.random.default_rng(1)
    for step in range(args.steps):
        optimizer.zero_grad()
        result = None
        while result is None:
            result = crop_loss(net, model, frame, Geometry(frame), rng, device, 128, True)
        loss = result[0]
        loss.backward()
        optimizer.step()
        image, gyro = net_inputs(frame)
        with torch.no_grad():
            moved = net(image[None].to(device), gyro[None].to(device))[0].cpu() - a2_base()
        print(
            "SMOKESTEP",
            step,
            f"{float(loss):.6f}",
            f"max moved/SD {float((moved.abs() / net.sd.cpu()).max()):.4f}",
            flush=True,
        )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=("train", "smoke"))
    parser.add_argument("--train-root", type=Path, required=True)
    parser.add_argument("--test-root", type=Path)
    parser.add_argument("--drunet", required=True)
    parser.add_argument("--finetuned", required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--out-dir", type=Path)
    parser.add_argument("--steps", type=int, default=0, help="smoke steps")
    parser.add_argument("--max-steps", type=int, default=MAX_STEPS, help="dry runs only")
    parser.add_argument("--batch", type=int, default=4)
    parser.add_argument("--crop", type=int, default=CROP)
    parser.add_argument("--checkpoint", action="store_true")
    parser.add_argument("--test-frames", type=int, default=None)
    parser.add_argument("--cache-entries", type=int, default=None)
    args = parser.parse_args()
    gate_g.CACHE = args.cache_entries
    import hashlib

    if hashlib.sha256(Path(args.finetuned).read_bytes()).hexdigest() != END_SHA:
        raise SystemExit("finetuned checkpoint is not the recorded A7 end.pt")
    device = torch.device(args.device)
    (train if args.mode == "train" else smoke)(args, device)


if __name__ == "__main__":
    main()
