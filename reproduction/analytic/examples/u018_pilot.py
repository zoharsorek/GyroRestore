#!/usr/bin/env python3
"""Protocol 018 pilot: train the unrolled gyro solver on S train, gated on S dev.

PROTOCOL: 018 (tag freeze-018) with Amendment 1; compute stage 2, user go 12 October 2026.

  Model     Unrolled(colour DRUNet from KAIR, fine-tuned), 8 iterations, CG 10, features 3,
            floor3 base, bound 2, AMP on the prior (018 §2; profiling 9e19f5c).
  Context   (log base, log a, log b): a, b by least squares of flat-region residual variance
            against brightness (A7's measure: 5 x 5 box high-pass, flat = smoothed gradient
            <= its 30th percentile, bins < 0.15 / 0.15-0.4 / > 0.4, > 500 flat px each);
            fewer than 2 bins -> a = 0, b = blind sigma^2, flagged. a, b clamped >= 1e-10.
            Context clipping: lo / hi = the running min / max of training contexts, set
            before every dev pass and saved with the checkpoint (018 §2 guard).
  Train     the 4,917 non-dev S train images, one random 128^2 crop per sample (E3 crop
            operator, pose count from the clean gyro on the full frame), RSBlur noise
            synthesised on the full frame then cropped; blind sigma and context computed on
            the full noisy frame with dev's estimator (clean-gyro valid region minus
            sat_mask), 018 Amendment 3
            (train.py draws), H from the gyro corrupted by 016 draw_corruption at strength
            min(1, (epoch + 1) / 3); data term on the crop's support minus sat_mask; loss
            full-frame MSE (018 §3). SAMPLES samples, BATCH per optimizer step by
            accumulation; Adam, DRUNet lr 1e-5, MLP lr 1e-3, 200-step linear warm-up then
            constant, gradient-norm clip 1.0 (fixed here, before any output).
  Coverage  the blind sigma of every training input is logged; pass if >= 10 % are >= 13.9/255
            and the max >= the S test max (22.63/255, reports/s-test-baseline shard0).
  Dev       S0(a) synthesis verbatim (default_rng(case), Generator(case), CPU float32 full
            frame); H from the clean gyro, support = valid minus sat_mask; official byte PSNR
            / SSIM (benchmark.gyroblur_metrics) and support / border / light region PSNR.
            init: full 583; 2/3: the 150 subset (random.Random(0), 50 per tercile of the
            inputs' saturated fraction); end: full 583.
  Stops     non-finite loss; the 150-subset mean more than 1 dB below its init mean; the
            projected total above 12 units at L4_UNITS_PER_HOUR after the init pass.
  Criterion (018 A1) printed at the end: end - init >= 0.5 on 583; end - S0(a) DPIR floor3
            (CG 300, reports/s0a-matched-gap.rows.jsonl) >= 0.5 on its 60 cases, paired;
            end - 2/3 > 0 on the 150 subset.

    python examples/u018_pilot.py --root data/GyroBlur-Synth --drunet CKPT --out DIR
"""

import argparse
import functools
import hashlib
import json
import math
import random
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

sys.path.insert(0, str(Path(__file__).parent))
from recipe_train import PAD, windows  # noqa: E402

from gyrorestore import recipe, rsblur  # noqa: E402
from gyrorestore.benchmark import K, gyroblur_metrics  # noqa: E402
from gyrorestore.data import listing
from gyrorestore.drunet import COLOR_CHECKPOINT_SHA256, load_drunet  # noqa: E402
from gyrorestore.geometry import exposure_homographies, pose_count  # noqa: E402
from gyrorestore.operator import MotionBlur  # noqa: E402
from gyrorestore.pnp import blind_sigma  # noqa: E402
from gyrorestore.refine import RefineHead  # noqa: E402
from gyrorestore.unrolled import Unrolled  # noqa: E402

FLOOR, SHAPE, CROP = 7.65 / 255, (720, 1280), 128
SAMPLES, BATCH, WARMUP = 30_000, 8, 200
REDRAWS = 20  # crop redraws when the motion leaves a crop entirely (counted in coverage)
LEAN_SAMPLES = 15_000  # lean pilot (auditor audit 12 Oct): every dev pass on the 150 subset
LR_PRIOR, LR_MLP, CLIP = 1e-5, 1e-3, 1.0
LR_HEAD = 1e-4  # 019 §13 refinement head
BINS = ((0, 0.15), (0.15, 0.4), (0.4, 1.01))
TEST_P90, TEST_MAX = 13.9 / 255, 22.63 / 255
UNITS_PER_HOUR = 1.7  # L4: `colab usage` measured 1.54/h on every run, + 10 % (auditor)
SUBSET = "reports/u018-subset150.json"
K64 = torch.tensor(K, dtype=torch.float64)
S0A_ROWS = "reports/s0a-matched-gap.rows.jsonl"


def noise_context(img, base):
    """(log base, log a, log b) and whether the a, b fit fell back; img H x W x 3 in [0, 1]."""
    t = torch.from_numpy(np.ascontiguousarray(img)).permute(2, 0, 1)[None]
    smooth = F.avg_pool2d(F.pad(t, (2, 2, 2, 2), mode="replicate"), 5, stride=1)
    resid, g = (t - smooth)[0], smooth[0].mean(0)
    grad = (g[1:, :-1] - g[:-1, :-1]).abs() + (g[:-1, 1:] - g[:-1, :-1]).abs()
    flat = torch.zeros(g.shape, dtype=torch.bool)
    flat[:-1, :-1] = grad <= torch.quantile(grad.flatten()[::7], 0.3)
    lum, r = g[flat], resid[:, flat]
    points = [
        (float(lum[m].mean()), float(r[:, m].var()))
        for lo, hi in BINS
        if (m := (lum >= lo) & (lum < hi)).sum() > 500
    ]
    if len(points) < 2:
        a, b, fallback, residual = 0.0, base**2, True, None
    else:
        x, v = np.array(points).T
        (a, b), res, *_ = np.linalg.lstsq(np.stack([x, np.ones_like(x)], 1), v, rcond=None)
        fallback, residual = False, float(res[0]) if len(res) else 0.0
    a, b = max(a, 1e-10), max(b, 1e-10)
    return [math.log(base), math.log(a), math.log(b)], fallback, residual


class Samples(torch.utils.data.Dataset):
    """One training sample per index: a random crop of a random non-dev train image."""

    def __init__(self, root, ids, times, clean, counts, masks, strength, seed, crop=CROP):
        self.root, self.ids, self.times, self.clean, self.masks = root, ids, times, clean, masks
        self.counts, self.strength, self.seed, self.crop = counts, strength, seed, crop
        self.mats = rsblur.matrices()

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, index):
        rng = np.random.default_rng((self.seed, index))
        j = index
        crop = self.crop
        top, left = int(rng.integers(SHAPE[0] - crop + 1)), int(rng.integers(SHAPE[1] - crop + 1))
        window = (slice(top, top + crop), slice(left, left + crop))

        start = time.perf_counter()

        def read(kind):
            with Image.open(self.root / f"train/{kind}/{self.ids[j]:06d}.png") as image:
                return torch.from_numpy(np.asarray(image.convert("RGB"), np.float32) / 255)

        blur, sat = read("avg_blur"), read("sat_mask")
        full = rsblur.synthesize(
            blur,
            sat,
            rsblur.sample(rng),
            self.mats,
            torch.Generator().manual_seed(int(rng.integers(1 << 62))),
        )
        exposure = slice(PAD, PAD + 11)
        t = self.times[j][exposure]
        # sigma and context on the full noisy frame with dev's estimator (clean-gyro valid
        # region minus sat_mask), so the MLP sees the same context type in training and dev
        light = sat.numpy().max(-1) > 0
        frame_valid = np.unpackbits(self.masks[j], count=SHAPE[0] * SHAPE[1]).reshape(SHAPE)
        frame_support = frame_valid.astype(bool) & ~light
        sigma = blind_sigma(full.numpy(), frame_support)
        context, fallback, _ = noise_context(full.numpy(), max(sigma, FLOOR))
        gen = torch.Generator().manual_seed(int(rng.integers(1 << 62)))
        draw = recipe.draw_corruption(1, self.times.shape[1], self.strength, generator=gen)
        measured = recipe.corrupt(self.times[j][None], self.clean[j][None], draw)[0]
        for redraws in range(REDRAWS + 1):
            if redraws:  # the motion left the crop entirely: a new position, deterministically
                again = np.random.default_rng((self.seed, index, redraws))
                top = int(again.integers(SHAPE[0] - crop + 1))
                left = int(again.integers(SHAPE[1] - crop + 1))
            shifted = K64.clone()
            shifted[0, 2] -= left
            shifted[1, 2] -= top
            h, w = exposure_homographies(
                t, measured[exposure], shifted, 0.0, float(t[-1]), samples=int(self.counts[j])
            )
            try:
                valid = MotionBlur(h.float(), w.float(), (crop, crop)).mask
                break
            except ValueError:  # "exposure has no valid observations"
                if redraws == REDRAWS:
                    return None  # skipped and counted; none expected at 128^2 (max path 85 px)
        window = (slice(top, top + crop), slice(left, left + crop))
        y, sharp = full[window], read("sharp")[window]
        corners = torch.tensor(
            [[0.0, crop - 1, 0, crop - 1], [0, 0, crop - 1, crop - 1], [1, 1, 1, 1]]
        )
        path = h @ corners.double()
        path = path[:, :2] / path[:, 2:]
        span = float((path.amax(0) - path.amin(0)).max())  # widest corrupted-gyro path, px
        support = valid & ~torch.from_numpy(light[window])
        return {
            "y": y.permute(2, 0, 1).contiguous(),
            "x": sharp.permute(2, 0, 1).contiguous(),
            "h": h.float(),
            "w": w.float(),
            "support": support,
            "sigma": sigma,
            "context": torch.tensor(context),
            "fallback": fallback,
            "redraws": redraws,
            "span": span,
            "data_seconds": time.perf_counter() - start,
        }


def dev_case(root, case, starts, stream, mats):
    """S0(a)'s noisy input for one dev case, its operator parts and its region masks."""

    def read(d):
        return (
            np.array(Image.open(root / f"train/{d}/{case:06d}.png").convert("RGB"), np.float32)
            / 255
        )

    clean, sat = read("avg_blur"), read("sat_mask")
    reference = np.array(Image.open(root / f"train/sharp/{case:06d}.png").convert("RGB"))
    s = starts[case - 1]
    t_ns, rates = stream[0][s : s + 11], stream[1][s : s + 11]
    observed = rsblur.synthesize(
        torch.from_numpy(clean),
        torch.from_numpy(sat),
        rsblur.sample(np.random.default_rng(case)),
        mats,
        torch.Generator().manual_seed(case),
    )
    t = torch.tensor((t_ns - t_ns[0]) * 1e-9, dtype=torch.float64)
    g = torch.tensor(rates, dtype=torch.float64)
    n = pose_count(t, g, K64, 0.0, float(t[-1]), SHAPE)
    h, w = exposure_homographies(t, g, K64, 0.0, float(t[-1]), samples=n)
    return observed, reference, sat.max(-1) > 0, h, w


def _dev_item(root, starts, stream, mats, case):
    return case, dev_case(root, case, starts, stream, mats)


def _one_thread(_):
    torch.set_num_threads(1)  # loader workers: no oversubscription


def sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize()
    elif device.type == "mps":
        torch.mps.synchronize()


def full_scale_units(rate, per_case, mask_seconds, samples, dev_cases, units_per_hour):
    """Projected units of a full run: training at `rate` s/sample, dev at `per_case` s/case."""
    return (samples * rate + per_case * dev_cases + mask_seconds) / 3600 * units_per_hour


def code_key():
    """sha256 over the code that determines an untrained evaluation (for the init cache)."""
    here = Path(__file__).resolve()
    files = sorted(listing((here.parents[1] / "src/gyrorestore").glob("*.py"))) + [here]
    return hashlib.sha256(b"".join(f.read_bytes() for f in files)).hexdigest()


def frame_masks(times, clean, counts, device):
    """Packed clean-gyro full-frame valid regions, one per train image."""
    masks = []
    for t, c, n in zip(times, clean, counts, strict=True):
        t, c = t[PAD : PAD + 11], c[PAD : PAD + 11]
        h, w = exposure_homographies(t, c, K64, 0.0, float(t[-1]), samples=int(n))
        op = MotionBlur(h.float().to(device), w.float().to(device), SHAPE, cache_entries=0)
        masks.append(np.packbits(op.mask.cpu().numpy()))
    return masks


def cached_masks(path, ids, build):
    """Load packed masks keyed by the train-id list, or build and save them; refuse a mismatch."""
    if path is not None and Path(path).exists():
        stored = np.load(path)
        if stored["ids"].tolist() != list(ids):
            raise ValueError(f"mask cache {path} was built for a different train-id list")
        return list(stored["masks"]), True
    masks = build()
    if path is not None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        np.savez(path, ids=np.array(ids), masks=np.stack(masks))
    return masks, False


def region_psnr(prediction, reference, mask):
    if not mask.any():
        return None
    converted = (prediction.detach().cpu().clamp(0, 1) * 255).to(torch.uint8)
    error = converted.permute(1, 2, 0).numpy().astype(np.float64) - reference
    mse = float(np.mean(error[mask] ** 2))
    return None if mse == 0 else 10 * np.log10(255**2 / mse)


@torch.no_grad()
def evaluate(model, ids, args, starts, stream, mats, device, label):
    model.eval()
    rows, start, split = [], time.perf_counter(), {"wait": 0.0, "estimate": 0.0, "model": 0.0}
    # dev_case (read, S0(a) synthesis, homographies) is prefetched by workers; per-case seeds
    # make it order-independent, so this only overlaps CPU work with the GPU
    cases = torch.utils.data.DataLoader(
        ids,
        batch_size=None,
        num_workers=args.workers,
        collate_fn=functools.partial(_dev_item, args.root, starts, stream, mats),
    )
    tick = time.perf_counter()
    for case, (observed, reference, light, h, w) in cases:
        split["wait"] += time.perf_counter() - tick
        tick = time.perf_counter()
        op = MotionBlur(h.float().to(device), w.float().to(device), SHAPE, cache_entries=args.cache)
        valid = op.mask.cpu().numpy()
        support = valid & ~light
        sigma = blind_sigma(observed.numpy(), support)
        context, fallback, residual = noise_context(observed.numpy(), max(sigma, FLOOR))
        split["estimate"] += time.perf_counter() - tick
        tick = time.perf_counter()
        y = observed.permute(2, 0, 1).float().contiguous().to(device)
        mask = torch.from_numpy(support).to(device)[None].expand(3, -1, -1)
        out, converged = model(y, sigma, op, mask, context=context)
        sync(device)
        split["model"] += time.perf_counter() - tick
        full = gyroblur_metrics(out.cpu(), reference)
        rows.append(
            {
                "id": case,
                "psnr": full["psnr_db"],
                "ssim": full["ssim"],
                "sigma": sigma,
                "fallback": fallback,
                "fit_residual": residual,
                "context": context,
                "support": region_psnr(out, reference, support),
                "border": region_psnr(out, reference, ~valid),
                "light": region_psnr(out, reference, light),
            }
        )
        tick = time.perf_counter()
    seconds = time.perf_counter() - start
    model.train()
    mean = float(np.mean([r["psnr"] for r in rows]))
    timing = {"n": len(rows), "psnr": mean, "seconds": seconds} | split
    print("DEV", label, json.dumps(timing), flush=True)
    return {"label": label, "rows": rows, "mean_psnr": mean} | timing


def subset150(root, dev_ids):
    fractions = {}
    for case in dev_ids:
        with Image.open(root / f"train/sat_mask/{case:06d}.png") as image:
            fractions[case] = float((np.asarray(image.convert("RGB")).max(-1) > 0).mean())
    ordered = sorted(dev_ids, key=lambda c: (fractions[c], c))
    terciles = [ordered[i * len(ordered) // 3 : (i + 1) * len(ordered) // 3] for i in range(3)]
    pick = random.Random(0)
    return sorted(c for part in terciles for c in pick.sample(part, 50))


def collate(items):
    return items


ARMS = ("both", "sigma", "denoiser")  # 018 A2: which parts train (sigma = MLP, denoiser = DRUNet)


def build_model(drunet, arm, iterations, cg_steps, device, head=False, refiner=None):
    prior = load_drunet(drunet, expected_sha256=COLOR_CHECKPOINT_SHA256, channels=3)
    model = Unrolled(
        prior,
        iterations=iterations,
        cg_steps=cg_steps,
        features=3,
        floor=FLOOR,
        bound=2.0,
        amp=True,
        head=RefineHead() if head else None,
        refiner=refiner,
    ).to(device)
    model.prior.requires_grad_(arm in ("both", "denoiser"))
    model.mlp.requires_grad_(arm in ("both", "sigma"))  # denoiser arm: MLP stays identity
    groups = [
        {"params": list(module.parameters()), "lr": lr, "base": lr}
        for module, lr, on in (
            (model.prior, LR_PRIOR, arm != "sigma"),
            (model.mlp, LR_MLP, arm != "denoiser"),
            (model.head, LR_HEAD, head),
        )
        if on
    ]
    return model.train(), torch.optim.Adam(groups)


def persist(files, target):
    """Copy run artefacts to durable storage and verify each copy's sha256."""
    target.mkdir(parents=True, exist_ok=True)
    ok = True
    for f in files:
        copy = target / f.name
        shutil.copyfile(f, copy)
        ok &= hashlib.sha256(f.read_bytes()).digest() == hashlib.sha256(copy.read_bytes()).digest()
    return ok


def paired(rows, key):
    """(row PSNR - S0(a)'s `key`) over the S0(a) cases present in rows."""
    s0a = {r["id"]: r for r in map(json.loads, Path(S0A_ROWS).read_text().splitlines())}
    return [r["psnr"] - s0a[r["id"]][key] for r in rows if s0a.get(r["id"], {}).get(key)]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path("data/GyroBlur-Synth"))
    parser.add_argument("--drunet", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--arm", choices=ARMS, default="both")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--cache", type=int, default=1_500_000_000)
    parser.add_argument("--samples", type=int, default=SAMPLES)
    parser.add_argument("--batch", type=int, default=BATCH)
    parser.add_argument("--crop", type=int, default=CROP)
    parser.add_argument("--iterations", type=int, default=8)
    parser.add_argument("--cg-steps", type=int, default=10)
    parser.add_argument("--train-limit", type=int, default=None, help="dry run only")
    parser.add_argument("--dev-limit", type=int, default=None, help="smoke only")
    parser.add_argument("--lean", action="store_true", help="every dev pass on the 150 subset")
    parser.add_argument("--cg-check", type=int, default=0, help="smoke: CG 300 init on N cases")
    parser.add_argument("--mask-cache", type=Path, default=None)
    parser.add_argument("--init-cache", type=Path, default=None)
    parser.add_argument("--persist", type=Path, default=None, help="durable copy, sha-checked")
    parser.add_argument("--budget", type=float, default=6.0, help="units the user approved")
    parser.add_argument("--units-per-hour", type=float, default=UNITS_PER_HOUR)
    args = parser.parse_args()
    device = torch.device(args.device)
    torch.manual_seed(0)
    args.out.mkdir(parents=True, exist_ok=True)
    dev_ids = sorted(json.loads(Path("reports/s-dev-split.json").read_text())["dev_ids"])
    on_disk = sorted(
        int(p.stem) for p in listing((args.root / "train/sharp").glob("*.png")) if p.stem.isdigit()
    )
    ids = [i for i in on_disk if i not in set(dev_ids)][: args.train_limit]
    dev_ids = [i for i in dev_ids if i in set(on_disk)]
    if args.dev_limit is not None:  # smoke: S0(a)'s cases first, so its parity checks have pairs
        s0a = {json.loads(x)["id"] for x in Path(S0A_ROWS).read_text().splitlines()}
        dev_ids = sorted(dev_ids, key=lambda c: (c not in s0a, c))[: args.dev_limit]
        sub = dev_ids
    else:
        sub = json.loads(Path(SUBSET).read_text())["ids"]
        if sub != [c for c in subset150(args.root, dev_ids) if c in dev_ids]:
            raise ValueError("the 150 subset differs from the committed list")
    if args.lean:
        dev_ids = sub
    print(
        "DATA", json.dumps({"train": len(ids), "dev": len(dev_ids), "subset": len(sub)}), flush=True
    )

    times, clean = windows(args.root, ids)
    counts = [
        pose_count(t[PAD : PAD + 11], c[PAD : PAD + 11], K64, 0.0, float(t[PAD + 10]), SHAPE)
        for t, c in zip(times, clean, strict=True)
    ]
    starts = [
        int(x)
        for x in (args.root / "train/GyroBlur-Synth_train_starting_point.txt").read_text().split()
    ]
    rows = [line.split() for line in (args.root / "gyro_train.txt").read_text().splitlines()]
    stream = (
        np.array([int(r[0]) for r in rows], np.int64),
        np.array([[float(v) for v in r[1:]] for r in rows]),
    )
    mats = rsblur.matrices()
    # the clean-gyro full-frame valid region per train image (sigma and context only; the data
    # term keeps the E3 crop-operator mask): fixed per image, so built once and cached
    tick = time.perf_counter()
    masks, loaded = cached_masks(
        args.mask_cache, ids, lambda: frame_masks(times, clean, counts, device)
    )
    mask_seconds = 0.0 if loaded else time.perf_counter() - tick
    spot = random.Random(0).sample(range(len(ids)), min(3, len(ids)))
    rebuilt = frame_masks(
        [times[j] for j in spot], [clean[j] for j in spot], [counts[j] for j in spot], device
    )
    mask_check = all(np.array_equal(masks[j], m) for j, m in zip(spot, rebuilt, strict=True))
    print(
        "MASKS",
        json.dumps(
            {"n": len(masks), "loaded": loaded, "seconds": mask_seconds, "spot_check": mask_check}
        ),
        flush=True,
    )

    model, optimizer = build_model(args.drunet, args.arm, args.iterations, args.cg_steps, device)
    seen = {
        "lo": None,
        "hi": None,
        "sigmas": [],
        "fallbacks": 0,
        "redraws": 0,
        "skipped": 0,
        "span": 0.0,
        "data_seconds": [],
        "contexts": [],
    }
    report = {
        "arm": args.arm,
        "lean": args.lean,
        "code": code_key(),
        "units_per_hour": args.units_per_hour,
        "budget": args.budget,
        "train_images": len(ids),
        "dev": len(dev_ids),
        "subset": sub,
        "mask_cache": {"loaded": loaded, "seconds": mask_seconds, "spot_check": mask_check},
        "evals": [],
        "step_losses": [],
    }
    wall = time.perf_counter()

    def set_clip():
        if seen["lo"] is not None:
            model.lo.copy_(torch.tensor(seen["lo"]))
            model.hi.copy_(torch.tensor(seen["hi"]))

    def save(name):
        torch.save(model.state_dict(), args.out / f"{name}.pt")
        (args.out / "report.json").write_text(
            json.dumps(report | {"coverage": coverage()}, indent=1) + "\n"
        )

    def finish(name):
        save(name)
        if args.persist is not None:
            report["persisted"] = persist(
                [args.out / f"{name}.pt", args.out / "report.json"], args.persist
            )
            reloaded, _ = build_model(args.drunet, args.arm, args.iterations, args.cg_steps, "cpu")
            reloaded.load_state_dict(torch.load(args.persist / f"{name}.pt", map_location="cpu"))
            report["persisted"] &= all(
                torch.equal(a.cpu(), b)
                for a, b in zip(
                    model.state_dict().values(), reloaded.state_dict().values(), strict=True
                )
            )
            save(name)  # the report now records the persistence check
            persist([args.out / "report.json"], args.persist)
            print("PERSISTED", json.dumps(report["persisted"]), flush=True)

    def stop(reason):
        report["stopped"] = reason
        finish("stopped")
        print("STOP", reason, flush=True)

    def coverage():
        s = np.array(seen["sigmas"]) if seen["sigmas"] else np.zeros(1)
        return {
            "n": len(seen["sigmas"]),
            "share_ge_p90": float((s >= TEST_P90).mean()),
            "max": float(s.max()),
            "pass": bool((s >= TEST_P90).mean() >= 0.1 and s.max() >= TEST_MAX),
            "fallbacks": seen["fallbacks"],
            "redraws": seen["redraws"],
            "skipped": seen["skipped"],
            "max_corrupted_span": seen["span"],
            "data_seconds_mean": float(np.mean(seen["data_seconds"] or [0])),
            "lo": seen["lo"],
            "hi": seen["hi"],
            "context_median": np.median(seen["contexts"], 0).tolist() if seen["contexts"] else None,
        }

    # the untrained model is identical in every arm: its dev pass is computed once and reused
    key = {
        "code": report["code"],
        "dev": dev_ids,
        "iterations": args.iterations,
        "cg_steps": args.cg_steps,
    }
    init = None
    if args.init_cache is not None and args.init_cache.exists():
        cached = json.loads(args.init_cache.read_text())
        init = cached["init"] if cached["key"] == key else None
    report["init_cached"] = init is not None
    if init is None:
        init = evaluate(model, dev_ids, args, starts, stream, mats, device, "init")
        if args.init_cache is not None:
            args.init_cache.parent.mkdir(parents=True, exist_ok=True)
            args.init_cache.write_text(json.dumps({"key": key, "init": init}) + "\n")
    report["evals"].append(init)
    if args.cg_check:  # bug check: the untrained model at CG 300 must reproduce S0(a)'s DPIR300
        model.cg_steps = 300
        report["cg300_check"] = evaluate(
            model, dev_ids[: args.cg_check], args, starts, stream, mats, device, "cg300"
        )["rows"]
        model.cg_steps = args.cg_steps
    init_sub = float(np.mean([r["psnr"] for r in init["rows"] if r["id"] in sub]))
    per_case = init["seconds"] / max(1, len(dev_ids))

    step, done, epoch, accum, batch_loss = 0, 0, 0, 0, 0.0
    two_thirds = int(args.samples * 2 / 3)
    check_at = min(1000, args.samples // 2)
    warm = check_at // 4  # the steady-state rate excludes loader start-up
    warm_time = time.perf_counter() if warm == 0 else None
    checked, costed = False, False
    while done < args.samples:
        dataset = Samples(
            args.root,
            ids,
            times,
            clean,
            counts,
            masks,
            min(1.0, (epoch + 1) / 3),
            epoch,
            args.crop,
        )
        order = torch.randperm(len(ids), generator=torch.Generator().manual_seed(epoch))
        loader = torch.utils.data.DataLoader(
            torch.utils.data.Subset(dataset, order.tolist()),
            batch_size=1,
            num_workers=args.workers,
            collate_fn=collate,
            prefetch_factor=4 if args.workers else None,
            worker_init_fn=_one_thread,
        )
        for (item,) in loader:
            if item is None:
                seen["skipped"] += 1
                continue
            seen["sigmas"].append(item["sigma"])
            seen["contexts"].append(item["context"].tolist())
            seen["fallbacks"] += int(item["fallback"])
            seen["redraws"] += item["redraws"]
            seen["span"] = max(seen["span"], item["span"])
            seen["data_seconds"].append(item["data_seconds"])
            c = item["context"].tolist()
            seen["lo"] = (
                c if seen["lo"] is None else [min(a, b) for a, b in zip(seen["lo"], c, strict=True)]
            )
            seen["hi"] = (
                c if seen["hi"] is None else [max(a, b) for a, b in zip(seen["hi"], c, strict=True)]
            )
            op = MotionBlur(item["h"].to(device), item["w"].to(device), (args.crop, args.crop))
            mask = item["support"].to(device)[None].expand(3, -1, -1)
            assert bool((mask[0] <= op.mask).all()), "data-term mask outside the crop operator"
            y, x = item["y"].to(device), item["x"].to(device)
            out, _ = model(y, item["sigma"], op, mask, context=c)
            loss = (out - x).square().mean()
            if done == 0:  # report only (auditor): untrained DPIR can sit near the input
                report["first_loss"] = float(loss.detach())
                report["first_identity_loss"] = float((y - x).square().mean())
            if not torch.isfinite(loss):
                return stop(f"non-finite loss at sample {done}")
            (loss / args.batch).backward()
            batch_loss += float(loss) / args.batch
            done, accum = done + 1, accum + 1
            if accum == args.batch:
                for group in optimizer.param_groups:
                    group["lr"] = group["base"] * min(1.0, (step + 1) / WARMUP)
                torch.nn.utils.clip_grad_norm_(model.parameters(), CLIP)
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                step, accum = step + 1, 0
                report["step_losses"].append(batch_loss)
                batch_loss = 0.0
                if step % 50 == 0:
                    hours = (time.perf_counter() - wall) / 3600
                    print(
                        "STEP",
                        json.dumps(
                            {"step": step, "samples": done, "loss": float(loss), "hours": hours}
                        ),
                        flush=True,
                    )
            if done == warm:
                sync(device)
                warm_time = time.perf_counter()
            if not costed and done >= max(check_at, 1) and warm_time is not None:
                costed = True
                sync(device)
                rate = (time.perf_counter() - warm_time) / max(1, done - warm)
                full = (LEAN_SAMPLES, 450) if args.lean else (SAMPLES, 1316)
                remaining = (args.samples - done) * rate + per_case * (len(sub) + len(dev_ids))
                units = (time.perf_counter() - wall + remaining) / 3600 * args.units_per_hour
                report["projection_measured"] = {
                    "seconds_per_sample": rate,
                    "per_case": per_case,
                    "units": units,
                    "full_scale_units": full_scale_units(
                        rate,
                        per_case,
                        report["mask_cache"]["seconds"],
                        *full,
                        args.units_per_hour,
                    ),
                }
                print("PROJECTION", json.dumps(report["projection_measured"]), flush=True)
                if units > args.budget:
                    return stop(f"measured projected cost above {args.budget} units")
            if not checked and done >= two_thirds:
                checked = True
                set_clip()
                mid = evaluate(model, sub, args, starts, stream, mats, device, "two_thirds")
                report["evals"].append(mid)
                save("two_thirds")
                if mid["mean_psnr"] < init_sub - 1.0:
                    return stop("150-subset more than 1 dB below init")
            if done >= args.samples:
                break
        epoch += 1

    set_clip()
    end = evaluate(model, dev_ids, args, starts, stream, mats, device, "end")
    report["evals"].append(end)
    by_end = {r["id"]: r["psnr"] for r in end["rows"]}
    mid_sub = report["evals"][1]["mean_psnr"] if len(report["evals"]) > 2 else None
    end_sub = float(np.mean([by_end[c] for c in sub]))
    to_dpir, to_b6 = (
        paired(end["rows"], "noisy_dpirfloor3_psnr"),
        paired(end["rows"], "noisy_gdn_psnr"),
    )
    report["criterion"] = {
        "a_end_minus_init": end["mean_psnr"] - init["mean_psnr"],
        "b_end_minus_dpir_cg300": float(np.mean(to_dpir)) if to_dpir else None,
        "b_pairs": len(to_dpir),
        "c_end_minus_two_thirds": None if mid_sub is None else end_sub - mid_sub,
        # the gap the thesis must close, on the same S0(a) cases (B6 = GyroDeblurNet)
        "end_minus_b6": float(np.mean(to_b6)) if to_b6 else None,
        "init_minus_b6": float(np.mean(paired(init["rows"], "noisy_gdn_psnr"))) if to_b6 else None,
        "b6_pairs": len(to_b6),
    }
    crit = report["criterion"]
    crit["continue"] = bool(
        crit["a_end_minus_init"] >= 0.5
        and crit["b_end_minus_dpir_cg300"] is not None
        and crit["b_end_minus_dpir_cg300"] >= 0.5
        and crit["c_end_minus_two_thirds"] is not None
        and crit["c_end_minus_two_thirds"] > 0
    )
    finish("end")
    print("CRITERION", json.dumps(report["criterion"]), flush=True)
    print("COVERAGE", json.dumps(coverage()), flush=True)


if __name__ == "__main__":
    main()
