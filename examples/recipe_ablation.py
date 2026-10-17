#!/usr/bin/env python3
"""019 §9F: RecipeNet input ablation on S train + V1 train (spec: docs/019-hypernet-draft.md §9F).

Three arms with the same data stream, steps and seed; only the inputs differ:
  constant   one learned recipe per dataset (V1, S)
  gyro       gyro samples in pixel units (f * omega * exposure; roll by the half-diagonal)
  image      blurry frame at 1/4 resolution + coordinates + the pixel-unit gyro (§9E's design)
Recipe = base + bound * tanh(out), last layer zero-initialised, so step 0 is exactly the base
(V1: A2; S: zero). Bound per group = max(3 SD of the V1 spread, the S corruption maximum)
(auditor, C2). Restorer, always: the 018 model with the A7 fine-tuned DRUNet end.pt, frozen.
Each step = 2 V1 crops + 2 S crops (256^2). S crops: RSBlur noise on the full frame, the gyro
corrupted by 016 draw_corruption at strength 1 (the 018 A7 noise path), sigma and context as
018 (full frame, clean-gyro valid region minus sat_mask), pose count as 018 (clean gyro, full
frame). Loss: MSE vs sharp on the crop's base-recipe valid mask (minus sat_mask on S).
Readings: V1 rank split (8 of the 23 dev videos, 5 seeded frames each) and the S check (40
seeded S dev cases outside the 150 subset), recipe vs base, each arm its own valid mask.

    python examples/recipe_ablation.py train --arm image --s-root DIR --v1-train DIR \\
        --v1-dev DIR --drunet CKPT --finetuned END_PT --out-dir OUT [--steps N]
    python examples/recipe_ablation.py rank OUT_CONSTANT OUT_GYRO OUT_IMAGE
"""

import argparse
import hashlib
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torch import nn

sys.path.insert(0, str(Path(__file__).parent))
import gate_g  # noqa: E402
import u018_pilot  # noqa: E402
from recipe_e2e import (  # noqa: E402
    BOUND,
    END_SHA,
    FLOOR,
    GROUPS,
    LR,
    SATURATED,
    Frames,
    Geometry,
    a2_base,
    cluster_bootstrap,
    frames_of,
    restorer,
    spread,
    stability,
    unroll,
)
from recipe_train import PAD, windows  # noqa: E402

from gyrorestore import recipe as corruption  # noqa: E402
from gyrorestore import rsblur  # noqa: E402
from gyrorestore.benchmark import (  # noqa: E402
    K,
    gyroblur_metrics,
    gyrodvd_metrics,
    read_gyrodvd_frame,
)
from gyrorestore.data import listing
from gyrorestore.geometry import pose_count  # noqa: E402
from gyrorestore.pnp import blind_sigma  # noqa: E402

ARMS = ("constant", "gyro", "image")  # simplest first: the C4 ranking order
V1, S = 0, 1
SHAPE = (720, 1280)
GYRO_SAMPLES, GYRO_PAD, PX = 32, 0.015, 32.0  # S windows reach 19 ms past the exposure
CROP, STEPS, BATCH = 256, 250, 4
S_DRAW_MAX = {"t_d": 0.005, "b": 0.05, "dr": math.radians(1)}  # 016 draw_corruption, strength 1
WIN, RANK_VIDEOS, PER_VIDEO, S_CHECK, NO_HARM = 0.2, 8, 5, 40, 0.1


def bounds():
    """Per component: max(3 SD of the V1 spread, the S draw maximum); w keeps 3 SD."""
    out = BOUND * spread()
    for group, top in S_DRAW_MAX.items():
        out[GROUPS[group]] = out[GROUPS[group]].clamp(min=top)
    return out


def base(dataset):
    return a2_base() if dataset == V1 else torch.zeros(10, dtype=torch.float64)


def pixel_gyro(frame):
    """Rates resampled over the padded exposure, in camera axes, scaled to pixels of blur."""
    t = np.linspace(frame["start"] - GYRO_PAD, frame["end"] + GYRO_PAD, GYRO_SAMPLES)
    times, rates = np.asarray(frame["times"]), np.asarray(frame["rates"])
    sampled = np.stack([np.interp(t, times, rates[:, k]) for k in range(3)], 1)
    k, (h, w) = np.asarray(frame["k"]), frame["blur"].shape[:2]
    scale = np.array([k[1, 1], k[0, 0], math.hypot(h, w) / 2]) * (frame["end"] - frame["start"])
    # ponytail: one fixed 32 px divisor, a learned input norm if the gyro arm stalls
    return torch.tensor((sampled @ np.asarray(frame["align"]).T * scale).T.ravel() / PX,
                        dtype=torch.float32)  # fmt: skip


class RecipeNet(nn.Module):
    def __init__(self, arm, bound):
        super().__init__()
        self.arm, self.bound = arm, bound.clone().double()  # CPU float64 (MPS has none)
        if arm == "constant":
            self.table = nn.Parameter(torch.zeros(2, 10))
            return
        features = 64
        self.gyro = nn.Sequential(nn.Linear(3 * GYRO_SAMPLES, 64), nn.ReLU(inplace=True))
        if arm == "image":
            widths, layers = (5, 32, 64, 128, 128), []
            for a, b in zip(widths[:-1], widths[1:], strict=True):
                layers += [nn.Conv2d(a, b, 3, stride=2, padding=1), nn.ReLU(inplace=True),
                           nn.Conv2d(b, b, 3, padding=1), nn.ReLU(inplace=True)]  # fmt: skip
            self.cnn = nn.Sequential(*layers)
            features += 2 * 128
        self.head = nn.Sequential(nn.Linear(features, 128), nn.ReLU(inplace=True),
                                  nn.Linear(128, 10))  # fmt: skip
        nn.init.zeros_(self.head[-1].weight)
        nn.init.zeros_(self.head[-1].bias)

    def forward(self, frame, device):
        """One frame dict -> its 10-entry physical recipe (CPU float64)."""
        if self.arm == "constant":
            out = self.table[frame["dataset"]]
        else:
            f = [self.gyro(pixel_gyro(frame)[None].to(device))]
            if self.arm == "image":
                blur = torch.from_numpy(frame["blur"]).permute(2, 0, 1)[None]
                image = F.avg_pool2d(blur, 4).to(device)
                _, _, h, w = image.shape
                yy, xx = torch.meshgrid(torch.linspace(-1, 1, h, device=device),
                                        torch.linspace(-1, 1, w, device=device),
                                        indexing="ij")  # fmt: skip
                c = self.cnn(torch.cat([image, torch.stack((yy, xx))[None]], 1))
                f = [c.mean((2, 3)), c.amax((2, 3))] + f
            out = self.head(torch.cat(f, 1))[0]
        return base(frame["dataset"]) + self.bound * torch.tanh(out.cpu().double())


# ---------------------------------------------------------------- data


class V1Frames(Frames):
    def __call__(self, n):
        from gyrorestore.benchmark import V1_CAMERA_FROM_IMU, V1_K

        return super().__call__(n) | {"dataset": V1, "k": V1_K, "align": V1_CAMERA_FROM_IMU}


def s_ids(root):
    """018's training ids: the S train images on disk that are not S dev."""
    dev = set(json.loads(Path("reports/s-dev-split.json").read_text())["dev_ids"])
    return sorted(int(p.stem) for p in listing((root / "train/sharp").glob("*.png"))
                  if p.stem.isdigit() and int(p.stem) not in dev)  # fmt: skip


def read_s(root, case, kind):
    with Image.open(root / f"train/{kind}/{case:06d}.png") as image:
        return np.asarray(image.convert("RGB"), np.float32) / 255


def s_frame(root, case, noisy, times, clean, draw, device):
    """One S frame on the 018 A7 noise path: corrupted gyro, 018 sigma/context and pose count."""
    measured = corruption.corrupt(times[None], clean[None], draw)[0]
    t, c = times[PAD : PAD + 11], clean[PAD : PAD + 11]
    k = torch.tensor(K, dtype=torch.float64)
    end = float(times[PAD + 10])
    poses = pose_count(t, c, k, 0.0, end, SHAPE)
    sat = read_s(root, case, "sat_mask")
    light = sat.max(-1) > 0
    geometry = Geometry({"times": times, "rates": clean, "start": 0.0, "end": end,
                         "k": K, "align": np.eye(3)})  # fmt: skip
    valid = geometry.operator(torch.zeros(10, dtype=torch.float64), k, SHAPE, poses, device)
    sigma = blind_sigma(noisy, valid.mask.cpu().numpy() & ~light)
    context, _, _ = u018_pilot.noise_context(noisy, max(sigma, FLOOR))
    return {"dataset": S, "blur": noisy, "sharp": read_s(root, case, "sharp"), "light": light,
            "times": times.numpy(), "rates": measured.numpy(), "start": 0.0, "end": end,
            "k": K, "align": np.eye(3), "poses": poses, "sigma": sigma,
            "context": context}  # fmt: skip


class SFrames:
    """A random S train image per call, synthesised as 018 trains A7 (strength 1)."""

    def __init__(self, root, device):
        self.root, self.device, self.ids = root, device, s_ids(root)
        self.times, self.clean = windows(root, self.ids)
        self.mats = rsblur.matrices()

    def __call__(self, rng):
        j = int(rng.integers(len(self.ids)))
        case = self.ids[j]
        blur, sat = read_s(self.root, case, "avg_blur"), read_s(self.root, case, "sat_mask")
        gen = torch.Generator().manual_seed(int(rng.integers(1 << 62)))
        noisy = rsblur.synthesize(torch.from_numpy(blur), torch.from_numpy(sat),
                                  rsblur.sample(rng), self.mats, gen).numpy()  # fmt: skip
        draw = corruption.draw_corruption(1, self.times.shape[1], 1.0, generator=gen)
        return s_frame(self.root, case, noisy, self.times[j], self.clean[j], draw, self.device)


def crop_loss(net, model, frame, rng, device, crop=CROP):
    """One crop: H(recipe) with poses and mask frozen at the base, restored, masked MSE."""
    recipe = net(frame, device)
    geometry = Geometry(frame)
    h, w = frame["blur"].shape[:2]
    top, left = int(rng.integers(h - crop + 1)), int(rng.integers(w - crop + 1))
    k = geometry.window_k(top, left)
    b = base(frame["dataset"])
    poses = frame.get("poses") or geometry.poses(k, (crop, crop), b)
    window = (slice(top, top + crop), slice(left, left + crop))
    mask = geometry.operator(b, k, (crop, crop), poses, device).mask
    if "light" in frame:
        mask = mask & ~torch.from_numpy(frame["light"][window]).to(device)
    if mask.sum() < crop:  # nearly no full-exposure pixel inside this crop: skip
        return None
    y_np = np.ascontiguousarray(frame["blur"][window])
    if "sigma" in frame:
        sigma, context = frame["sigma"], frame["context"]
    else:  # V1, as §9E: blind sigma on the crop's mask
        sigma = blind_sigma(y_np, mask.cpu().numpy())
        context, _, _ = u018_pilot.noise_context(y_np, max(sigma, FLOOR))
    y = torch.from_numpy(y_np).permute(2, 0, 1).contiguous().to(device)
    x = torch.from_numpy(np.ascontiguousarray(frame["sharp"][window])).permute(2, 0, 1).to(device)
    op = geometry.operator(recipe, k, (crop, crop), poses, device, mask=mask)
    m3 = mask[None].expand(3, -1, -1)
    out = unroll(model, y, sigma, op, m3, context, True)
    return ((out - x) * m3).square().sum() / m3.sum(), recipe


# ---------------------------------------------------------------- readings


def v1_dev_videos():
    """The 23 local V1 videos not used by the 20 calibration frames (sorted)."""
    calibration = {p["video"] for p in json.loads(Path("reports/v1-a2-calibration.json")
                                                  .read_text())["frames"]}  # fmt: skip
    local = json.loads(Path("reports/v1-train-subset.json").read_text())["videos"]
    return sorted(v["id"] for v in local if v["id"] not in calibration)


def v1_splits():
    """C4: (8 rank videos, 15 eval videos) from one seeded permutation of the 23, frozen."""
    order = np.random.default_rng(0).permutation(v1_dev_videos()).tolist()
    return sorted(order[:RANK_VIDEOS]), sorted(order[RANK_VIDEOS:])


def rank_frames():
    """C4: 5 seeded frames from 1-100 (all have 1-100) per rank video."""
    rng = np.random.default_rng(0)
    rng.permutation(23)  # keeps the stream exactly as first frozen (3a3b4d9)
    videos = v1_splits()[0]
    return [(v, int(i)) for v in videos for i in sorted(rng.choice(range(1, 101), PER_VIDEO,
                                                                    replace=False))]  # fmt: skip


def s_check_cases():
    """C3: 40 seeded S dev cases outside the 150 subset (A7 saw all of S train)."""
    dev = json.loads(Path("reports/s-dev-split.json").read_text())["dev_ids"]
    subset = set(json.loads(Path(u018_pilot.SUBSET).read_text())["ids"])
    pool = sorted(c for c in dev if c not in subset)
    return sorted(int(c) for c in np.random.default_rng(0).choice(pool, S_CHECK, replace=False))


def restore_full(model, frame, recipe, device):
    geometry = Geometry(frame)
    shape = frame["blur"].shape[:2]
    poses = frame.get("poses") or geometry.poses(geometry.k, shape, recipe)
    op = geometry.operator(recipe, geometry.k, shape, poses, device)
    mask = op.mask & (~torch.from_numpy(frame["light"]).to(device) if "light" in frame else True)
    if "sigma" in frame:
        sigma, context = frame["sigma"], frame["context"]
    else:
        sigma = blind_sigma(frame["blur"], mask.cpu().numpy())
        context, _, _ = u018_pilot.noise_context(frame["blur"], max(sigma, FLOOR))
    y = torch.from_numpy(frame["blur"]).permute(2, 0, 1).contiguous().to(device)
    with torch.no_grad():
        out, _ = model(y, sigma, op, mask[None].expand(3, -1, -1), context)
    return out


def sealed(*roots):
    """Auditor: the 15 eval videos stay sealed until the winning arm is frozen."""
    eval_videos = v1_splits()[1]
    for root in roots:
        if root is not None:
            present = [v for v in eval_videos if (root / "GyroVD_Syn_train" / v).exists()]
            if present:
                raise SystemExit(f"eval videos must stay sealed, found under {root}: {present}")


def readings(net, model, args, device, limit=None):
    from gyrorestore.benchmark import V1_CAMERA_FROM_IMU, V1_K

    rows, rank_videos = [], set(v1_splits()[0])
    for video, index in rank_frames()[:limit]:
        assert video in rank_videos  # never an eval video
        root = args.v1_dev / "GyroVD_Syn_train" / video
        frame = read_gyrodvd_frame(root, index) | {"dataset": V1, "k": V1_K,
                                                   "align": V1_CAMERA_FROM_IMU}  # fmt: skip
        reference = gate_g.stored_reference(root, index)
        row = {"set": "v1", "video": video, "index": index}
        rows.append(score(net, model, frame, device, row, reference))
        log(args, rows[-1])
    starts = [int(x) for x in (args.s_root / "train/GyroBlur-Synth_train_starting_point.txt")
              .read_text().split()]  # fmt: skip
    rows_s = [line.split() for line in (args.s_root / "gyro_train.txt").read_text().splitlines()]
    stream = (np.array([int(r[0]) for r in rows_s], np.int64),
              np.array([[float(v) for v in r[1:]] for r in rows_s]))  # fmt: skip
    mats = rsblur.matrices()
    for case in s_check_cases()[:limit]:
        noisy, reference, _, _, _ = u018_pilot.dev_case(args.s_root, case, starts, stream, mats)
        times, clean = windows(args.s_root, [case])
        gen = torch.Generator().manual_seed(case)
        draw = corruption.draw_corruption(1, times.shape[1], 1.0, generator=gen)
        frame = s_frame(args.s_root, case, noisy.numpy(), times[0], clean[0], draw, device)
        row = {"set": "s", "video": case, "index": case}
        rows.append(score(net, model, frame, device, row, reference))
        log(args, rows[-1])
    return rows


def score(net, model, frame, device, row, reference):
    def metric(out):  # each set's own published convention
        if frame["dataset"] == V1:
            return gyrodvd_metrics(gate_g.srgb_bytes(out), reference)
        return gyroblur_metrics(out.cpu(), reference)

    with torch.no_grad():
        recipe = net(frame, device)
    row["recipe"] = recipe.tolist()
    for name, r in (("base", base(frame["dataset"])), ("recipe_psnr", recipe)):
        row[name] = metric(restore_full(model, frame, r, device))["psnr_db"]
    return row


def log(args, row):
    with (args.out_dir / "rows.jsonl").open("a") as f:
        f.write(json.dumps(row) + "\n")


def summarise(rows):
    out = {}
    for name in ("v1", "s"):
        part = [r for r in rows if r["set"] == name]
        if part:
            gains = [r["recipe_psnr"] - r["base"] for r in part]
            delta, ci = cluster_bootstrap([r["video"] for r in part], gains)
            out[name] = {"n": len(part), "delta": delta, "ci": ci}
    if "s" in out:  # auditor ruling 5: no-harm rule, case bootstrap
        harm = out["s"]["delta"] <= -NO_HARM and out["s"]["ci"][1] < 0
        out["s"]["check"] = "FAIL" if harm else "PASS"
    return out


def rank(rows_by_arm):
    """C4: keep the simpler arm unless the next beats it by >= 0.2 dB with CI low > 0."""
    keyed = {a: {(r["video"], r["index"]): r["recipe_psnr"] for r in rows if r["set"] == "v1"}
             for a, rows in rows_by_arm.items()}  # fmt: skip
    chosen, steps = ARMS[0], []
    for arm in ARMS[1:]:
        frames = sorted(keyed[chosen])
        gains = [keyed[arm][f] - keyed[chosen][f] for f in frames]
        delta, ci = cluster_bootstrap([f[0] for f in frames], gains)
        won = delta >= WIN and ci[0] > 0
        steps.append({"arm": arm, "vs": chosen, "delta": delta, "ci": ci, "wins": won})
        chosen = arm if won else chosen
    label = "recalibration (not RecipeNet)" if chosen == "constant" else "RecipeNet"
    return {"chosen": chosen, "label": label, "steps": steps}


# ---------------------------------------------------------------- main


def train(args, device):
    sealed(args.v1_dev, args.v1_train)
    torch.manual_seed(0)
    rng = np.random.default_rng(0)  # the same stream for every arm: skips depend on the base
    model = restorer(args.drunet, args.finetuned, device)
    net = RecipeNet(args.arm, bounds()).to(device)
    v1_pool = frames_of(args.v1_train)
    v1, s = V1Frames(v1_pool), SFrames(args.s_root, device)
    optimizer = torch.optim.Adam(net.parameters(), lr=LR)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    losses_log, saturation, began = [], [], time.perf_counter()
    for step in range(1, args.steps + 1):
        optimizer.zero_grad()
        losses, moved = [], []
        while len(losses) < BATCH:
            frame = v1(int(rng.integers(len(v1_pool)))) if len(losses) % 2 == 0 else s(rng)
            if step == 1 and not losses + moved:  # step 0 is exactly the base
                with torch.no_grad():
                    assert torch.equal(net(frame, device), base(frame["dataset"]))
            result = crop_loss(net, model, frame, rng, device, args.crop)
            if result is None:
                continue
            loss, recipe = result
            (loss / BATCH).backward()
            losses.append(float(loss))
            moved.append((recipe.detach() - base(frame["dataset"])).abs() / net.bound * BOUND)
        optimizer.step()
        moved = torch.stack(moved)  # |recipe - base| in units of bound / 3
        losses_log.append(float(np.mean(losses)))
        saturation.append(float((moved.amax(1) > SATURATED).float().mean()))
        if step % 25 == 0 or step == args.steps:
            groups = {g: round(float(moved[:, sl].mean()), 4) for g, sl in GROUPS.items()}
            pace = (time.perf_counter() - began) / step
            print("STEP", step, f"{losses_log[-1]:.6f}", json.dumps(groups),
                  f"{pace:.2f} s/step", flush=True)  # fmt: skip
    torch.save(net.state_dict(), args.out_dir / "recipenet.pt")
    rows = [] if args.test_frames == 0 else readings(net, model, args, device, args.test_frames)
    summary = {"arm": args.arm, "steps": args.steps, "bound": net.bound.tolist(),
               "stability": stability(losses_log, saturation)} | summarise(rows)  # fmt: skip
    (args.out_dir / "summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    print("ABLATION", json.dumps(summary), flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=("train", "rank"))
    parser.add_argument("dirs", nargs="*", type=Path, help="rank: constant, gyro, image out dirs")
    parser.add_argument("--arm", choices=ARMS)
    parser.add_argument("--s-root", type=Path)
    parser.add_argument("--v1-train", type=Path)
    parser.add_argument("--v1-dev", type=Path)
    parser.add_argument("--drunet")
    parser.add_argument("--finetuned")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--out-dir", type=Path)
    parser.add_argument("--steps", type=int, default=STEPS)
    parser.add_argument("--crop", type=int, default=CROP)
    parser.add_argument("--test-frames", type=int, default=None, help="0: dry run, no readings")
    parser.add_argument("--cache-entries", type=int, default=None)
    args = parser.parse_args()
    if args.mode == "rank":
        rows = {a: [json.loads(x) for x in (d / "rows.jsonl").read_text().splitlines()]
                for a, d in zip(ARMS, args.dirs, strict=True)}  # fmt: skip
        print("RANK", json.dumps(rank(rows)))
        return
    gate_g.CACHE = args.cache_entries
    if hashlib.sha256(Path(args.finetuned).read_bytes()).hexdigest() != END_SHA:
        raise SystemExit("finetuned checkpoint is not the recorded A7 end.pt")
    train(args, torch.device(args.device))


if __name__ == "__main__":
    main()
