#!/usr/bin/env python3
"""019 §35: extent scale g and timing t_d from point-light streaks (pre-registered 7fb067d).

A saturated point light draws the motion path. For a candidate (g, τ) the gyro predicts, at the
blob's centroid, the path of the RECORDED gyro read τ later in the correction convention (τ = the
record's t_d recovers the truth, as hprime.model_rates' corr["t_d"]) with every displacement scaled
by g (world image motion = g × the recorded-gyro motion; g = perturb's `ois` on synthetic data).
Dwell model (auditor M1): the dwell-weighted path splatted on a local grid, blurred by a source disc
of the blob's half minor-axis width; the predicted saturated set is its top-A pixels, A the blob's
area (the brightness nuisance b fitted exactly), aligned on the blob's centroid. Score: IoU.

    python examples/s35_streaks.py synthetic --out DIR [--count-only]
    python examples/s35_streaks.py real --out DIR [--count-only]
"""

from __future__ import annotations

import numpy as np
import torch
from scipy import ndimage

from gyrorestore import hprime, kernel_set
from gyrorestore.recipe_head import SD

G_GRID = np.round(np.arange(0.30, 1.3001, 0.05), 2)
TAU_MS = np.arange(-20, 21)
SAT, AREA = 0.98, (15, 3000)
FLAT = 0.02  # M4: best IoU − median over τ (at the best g) below this → t_d unidentified
SUB = 8  # path densification between consecutive trajectory points


def neutral_geometry(times, rates, frame, k) -> hprime.Geometry:
    """A recorded gyro stream (camera frame, s from the first exposure sample) with no synthetic
    error terms: the estimator's view of both real and synthetic data."""
    f64 = lambda v: torch.as_tensor(np.asarray(v, np.float64))  # noqa: E731
    z3 = torch.zeros(3, dtype=torch.float64)
    return hprime.Geometry(times=f64(times), rates=f64(rates), frame=f64(frame),
                           white=torch.zeros(11, 3, dtype=torch.float64),
                           noise=torch.zeros(11, 3, dtype=torch.float64), t_d=f64(0.0), bias=z3,
                           ois=f64(1.0), pivot=torch.zeros(2, dtype=torch.float64), focal=f64(1.0),
                           dr=z3, k=f64(k), box=(0, 0), count=81)  # fmt: skip


def path(g: hprime.Geometry, tau_ms: float, p: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(J×2 displacements of pixel p, J dwell weights inside the exposure) with the recorded gyro
    read τ later (correction convention)."""
    pred = torch.zeros(10)
    pred[0] = tau_ms * 1e-3 / SD[0]
    h, _, m = kernel_set.trajectory(g, pred, torch.tensor(kernel_set.S_MIN / 10))
    q = h @ torch.tensor([p[0], p[1], 1.0], dtype=h.dtype)
    d = (q[:, :2] / q[:, 2:] - torch.tensor(p, dtype=h.dtype)).numpy()
    return d, m.numpy()


def render(d: np.ndarray, m: np.ndarray, scale: float, radius: float, half: int) -> np.ndarray:
    """Dwell image of the scaled path on a (2·half+1)² grid centred on the path's weighted mean."""
    keep = m > 1e-6
    d, m = d[keep] * scale, m[keep]
    if len(d) < 2:
        return np.zeros((2 * half + 1,) * 2)
    t = np.linspace(0, 1, SUB, endpoint=False)
    pts = np.concatenate([d[:-1, None] + (d[1:] - d[:-1])[:, None] * t[None, :, None]], 0)
    pts = np.concatenate([pts.reshape(-1, 2), d[-1:]])
    w = np.concatenate([np.repeat((m[:-1] + m[1:]) / 2 / SUB, SUB), m[-1:] * 0])
    pts = pts - (pts * w[:, None]).sum(0) / max(w.sum(), 1e-12)
    img = np.zeros((2 * half + 1,) * 2)
    x, y = pts[:, 0] + half, pts[:, 1] + half
    ok = (x >= 0) & (x < 2 * half) & (y >= 0) & (y < 2 * half)
    x0, y0, fx, fy = np.floor(x[ok]).astype(int), np.floor(y[ok]).astype(int), x[ok] % 1, y[ok] % 1
    for dx, dy, ww in ((0, 0, (1 - fx) * (1 - fy)), (1, 0, fx * (1 - fy)), (0, 1, (1 - fx) * fy),
                       (1, 1, fx * fy)):  # fmt: skip
        np.add.at(img, (y0 + dy, x0 + dx), w[ok] * ww)
    if radius > 0.5:
        yy, xx = np.mgrid[-int(radius) - 1 : int(radius) + 2, -int(radius) - 1 : int(radius) + 2]
        disc = (xx**2 + yy**2 <= radius**2).astype(float)
        img = ndimage.convolve(img, disc / disc.sum(), mode="constant")
    return img


def predicted_mask(img: np.ndarray, area: int) -> np.ndarray:
    """Top-`area` pixels: the saturated set at the brightness that reproduces the blob's area."""
    if img.max() <= 0:
        return np.zeros_like(img, bool)
    cut = np.sort(img.ravel())[::-1][min(area, img.size) - 1]
    return img >= max(cut, 1e-12)


def iou(a: np.ndarray, b: np.ndarray) -> float:
    return float((a & b).sum() / max((a | b).sum(), 1))


def centre(mask: np.ndarray) -> np.ndarray:
    ys, xs = np.nonzero(mask)
    return np.array([xs.mean(), ys.mean()])


def fit_blob(blob: np.ndarray, centroid: np.ndarray, g: hprime.Geometry, radius: float) -> dict:
    """Grid fit of (g, τ) for one blob (a local boolean crop centred on its centroid)."""
    half = blob.shape[0] // 2
    area = int(blob.sum())
    scores = np.zeros((len(TAU_MS), len(G_GRID)))
    for i, tau in enumerate(TAU_MS):
        d, m = path(g, float(tau), centroid)
        for j, s in enumerate(G_GRID):
            pm = predicted_mask(render(d, m, s, radius, half), area)
            if pm.any():  # align centroids: the latent sharp position is unknown
                shift = np.round(centre(blob) - centre(pm)).astype(int)
                pm = np.roll(pm, (shift[1], shift[0]), (0, 1))
            scores[i, j] = iou(pm, blob)
    i, j = np.unravel_index(int(scores.argmax()), scores.shape)
    profile = scores[:, j]
    return {"g": float(G_GRID[j]), "tau_ms": float(TAU_MS[i]), "iou": float(scores[i, j]),
            "tau_sharpness": float(profile.max() - np.median(profile)),
            "tau_identified": bool(profile.max() - np.median(profile) >= FLAT)}  # fmt: skip


def blobs(y: np.ndarray, g: hprime.Geometry) -> list[dict]:
    """Eligible saturated components (019 §35, fixed before fitting): 15–3000 px, ≥ 20 px from the
    border, ≥ 80 % of the 2-px ring below 0.9, no other saturated component within the predicted
    trajectory's bounding box (g = 1, τ = 0) + 10 px. y: H×W×3 in [0, 1]."""
    sat = y.max(2) >= SAT
    lab, n = ndimage.label(sat)
    out = []
    for i, sl in enumerate(ndimage.find_objects(lab), 1):
        comp = lab[sl] == i
        area = int(comp.sum())
        if not AREA[0] <= area <= AREA[1]:
            continue
        r0, r1, c0, c1 = sl[0].start, sl[0].stop, sl[1].start, sl[1].stop
        if r0 < 20 or c0 < 20 or r1 > y.shape[0] - 20 or c1 > y.shape[1] - 20:
            continue
        full = lab == i
        ring = ndimage.binary_dilation(full, iterations=2) & ~full
        if (y.max(2)[ring] < 0.9).mean() < 0.8:
            continue
        ys, xs = np.nonzero(full)
        cen = np.array([xs.mean(), ys.mean()])
        d, m = path(g, 0.0, cen)
        ext = np.abs(d[m > 1e-6]).max(0) + 10
        box = (slice(max(int(cen[1] - ext[1]), 0), int(cen[1] + ext[1]) + 1),
               slice(max(int(cen[0] - ext[0]), 0), int(cen[0] + ext[0]) + 1))  # fmt: skip
        if (np.unique(lab[box]) > 0).sum() > 1:
            continue
        minor = 2 * np.sqrt(np.linalg.eigvalsh(np.cov(np.stack([xs, ys])))[0]) if area > 2 else 1
        out.append({"centroid": cen, "row": float(cen[1]), "area": area, "label": i,
                    "radius": float(max(minor / 2, 0.5)),
                    "half": int(max(ext.max(), 20))})  # fmt: skip
    return out


def crop(mask: np.ndarray, cen: np.ndarray, half: int) -> np.ndarray:
    pad = np.pad(mask, half)
    x, y = int(round(cen[0])) + half, int(round(cen[1])) + half
    return pad[y - half : y + half + 1, x - half : x + half + 1]


def synthetic_frames():
    """(case, y H×W×3, recorded-gyro geometry, g_true, t_d_true ms) for the 102 val-monitor
    frames: the recorded stream = (raw read t_d late + bias) · R(dr)ᵀ / ois, hprime.model_rates'
    convention without its 11-sample white/supplement noise."""
    from gyrorestore.benchmark import K
    from gyrorestore.recipe import so3_exp
    from gyrorestore.training.configs.s32.e2e import VAL_MONITOR
    from gyrorestore.training.datasets.frames import FramePatches

    frames = "/Volumes/PortableSSD/Zohar Research/benchmarks/s32-fast/frames"
    gyro = "/Volumes/PortableSSD/Zohar Research/repo-data/GyroBlur-Synth"
    val = FramePatches(frames, "val", gyro, cases=VAL_MONITOR, field=False)
    stream = hprime.stream(gyro)
    for i in range(len(val)):
        row = val.record(i)
        case = int(row["case"])
        g = hprime.geometry(case, int(row["draw"]), row["perturbation"], (0, 0),
                            len(row["weights"]), *stream, K)  # fmt: skip
        t = g.times.numpy()
        raw = np.stack([np.interp(t + float(g.t_d), t, g.rates[:, a].numpy()) for a in range(3)], 1)
        rec = (raw + g.bias.numpy()) @ so3_exp(g.dr).numpy().T / float(g.ois)
        yield (case, row["y"].float().permute(1, 2, 0).numpy(),
               neutral_geometry(t, rec, g.frame.numpy(), g.k.numpy()), float(g.ois),
               float(g.t_d) * 1e3)  # fmt: skip


def real_scenes():
    """(scene, y H×W×3, recorded-gyro geometry) for GBR calibration 10 (prep frames, K_S22/4)."""
    import json
    from pathlib import Path

    from PIL import Image

    prep = Path("/Users/zoharsorek/thesis/repo/data/GyroBlur-Real-prep")
    raw_root = Path("/Volumes/PortableSSD/Zohar Research/benchmarks/GyroBlur-Real_dl/GyroBlur-Real")
    axes = np.diag([1.0, -1.0, -1.0])  # r_factorial.AXES (GBR's documented convention)
    k = np.array([[3.18259180e03, 0, 1.45868721e03], [0, 3.17929832e03, 2.11425739e03], [0, 0, 1]])
    k[:2] /= 4  # r_gyroblur_real.K_S22 → the 1000 × 760 prep frame
    cal = json.loads(Path("/Users/zoharsorek/thesis/repo/reports/gbr-splits.json").read_text())
    for scene in cal["calibration"]:
        meta = json.loads((prep / f"{scene}.json").read_text())
        y = np.asarray(Image.open(prep / f"{scene}.png").convert("RGB"), np.float32) / 255
        rows = [r.split() for r in (raw_root / scene / "gyro.txt").read_text().splitlines()
                if r.strip()]  # fmt: skip
        origin = int(meta["times_ns"][0])
        t = (np.array([int(r[0]) for r in rows]) - origin) * 1e-9
        rates = np.array([[float(v) for v in r[1:4]] for r in rows]) @ axes.T
        frame = (np.asarray(meta["times_ns"], np.int64) - origin) * 1e-9
        yield scene, y, neutral_geometry(t, rates, frame, k)


def main() -> None:
    import argparse
    import json
    from pathlib import Path

    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=("synthetic", "real"))
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--count-only", action="store_true", help="eligibility counts (V1), no fit")
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    rows_path = args.out / ("count.jsonl" if args.count_only else "rows.jsonl")
    source = synthetic_frames() if args.mode == "synthetic" else real_scenes()
    with open(rows_path, "w") as fh:
        for item in source:
            name, y, g = item[:3]
            truth = {"g_true": item[3], "td_true_ms": item[4]} if args.mode == "synthetic" else {}
            elig = blobs(y, g)
            rec = {"id": name, "eligible": len(elig)} | truth
            if not args.count_only and len(elig) >= 2:
                sat = y.max(2) >= SAT
                lab, _ = ndimage.label(sat)
                rec["blobs"] = []
                for b in elig:
                    mask = crop(lab == b["label"], b["centroid"], b["half"])
                    fit = fit_blob(mask, b["centroid"], g, b["radius"])
                    rec["blobs"].append(fit | {"row": b["row"], "area": b["area"]})
                ok = rec["blobs"]
                rec["g_med"] = float(np.median([x["g"] for x in ok]))
                ident = [x["tau_ms"] for x in ok if x["tau_identified"]]
                rec["td_med_ms"] = float(np.median(ident)) if ident else None
                rec["td_identified"] = len(ident)
            fh.write(json.dumps(rec) + "\n")
            fh.flush()
            print("ITEM", name, "eligible", len(elig), flush=True)
    print("STREAKS_DONE", flush=True)


if __name__ == "__main__":
    main()
