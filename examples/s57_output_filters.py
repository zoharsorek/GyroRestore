#!/usr/bin/env python3
"""Display-domain filter sweep on the existing real-development gallery; no retraining."""

import argparse
import hashlib
import json
import shutil
import time
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage as ndi
from scipy.signal import fftconvolve
from skimage import restoration

SOURCE = Path("/Volumes/PortableSSD/Zohar Research/benchmarks/r20-gallery")
DEFAULT_OUT = Path("/Users/zoharsorek/thesis/artifacts/real-filter-sweep")


def digest(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def specifications():
    rows = []

    def add(family, label, **p):
        rows.append(dict(id=f"f{len(rows):02d}", family=family, label=label, parameters=p))

    for s in (0.5, 1.0, 2.0, 4.0):
        add("Gaussian", f"Gaussian σ={s:g}px", sigma=s)
    for s in (1.0, 2.0):
        add("Linear Gaussian", f"Linear-light Gaussian σ={s:g}px", sigma=s)
    for k in (3, 5):
        add("Median", f"Median {k}×{k}", size=k)
    for color in (0.03, 0.07, 0.12):
        add("Bilateral", f"Bilateral range={color:g}, spatial=3px", color=color)
    for w in (0.02, 0.06, 0.12):
        add("Total variation", f"TV weight={w:g}", weight=w)
    for s in (0.01, 0.03, 0.06):
        add("Wavelet", f"Wavelet soft σ={s:g}", sigma=s)
    for h in (0.02, 0.04, 0.08):
        add("Non-local means", f"Non-local means h={h:g}", h=h)
    for r, e in ((4, 0.001), (8, 0.004), (12, 0.01)):
        add("Self-guided", f"Self-guided radius={r}, ε={e:g}", radius=r, eps=e)
    for r, e in ((4, 0.001), (8, 0.004)):
        add("Blurry-guided", f"Blurry-guided radius={r}, ε={e:g}", radius=r, eps=e)
    for a in (0, 45, 90, 135):
        add("Directional", f"Directional Gaussian {a}°, σ=3/0.5px", angle=a)
    for cutoff in (0.25, 0.15, 0.08):
        add("Fourier low-pass", f"Smooth low-pass cutoff={cutoff:g} cycles/px", cutoff=cutoff)
    for w in (0.5, 2.0, 8.0):
        add("Laplacian smoothing", f"Laplacian penalty λ={w:g}", weight=w)
    for k in (2.0, 1.0):
        add("Local range clamp", f"Local median ±{k:g} robust deviations", factor=k)
    add("Sharpening control", "Unsharp control (can amplify ringing)", amount=0.4)
    for sigma in (5, 15, 25):
        add("DRUNet post-filter", f"Frozen DRUNet σ={sigma}/255", sigma=sigma)
    return rows


def luminance(x):
    return x @ np.array([0.2126, 0.7152, 0.0722], dtype=x.dtype)


def guided(x, guide, radius, eps):
    g = luminance(guide)
    box = lambda t: ndi.uniform_filter(t, size=2 * radius + 1, mode="reflect")  # noqa: E731
    mean_g = box(g)
    var = np.maximum(box(g * g) - mean_g * mean_g, 0)
    result = []
    for c in range(3):
        p = x[..., c]
        mp = box(p)
        a = (box(g * p) - mean_g * mp) / (var + eps)
        b = mp - a * mean_g
        result.append(box(a) * g + box(b))
    return np.stack(result, -1)


def spectral(x, family, value):
    pad = 64
    padded = np.pad(x, ((pad, pad), (pad, pad), (0, 0)), mode="reflect")
    h, w = padded.shape[:2]
    fy, fx = np.fft.fftfreq(h)[:, None], np.fft.rfftfreq(w)[None, :]
    if family == "Fourier low-pass":
        transfer = 1 / (1 + (np.hypot(fy, fx) / value) ** 8)
    else:
        lap = 4 - 2 * np.cos(2 * np.pi * fx) - 2 * np.cos(2 * np.pi * fy)
        transfer = 1 / (1 + value * lap**2)
    spec = np.fft.rfft2(padded, axes=(0, 1))
    out = np.fft.irfft2(spec * transfer[..., None], s=(h, w), axes=(0, 1))
    return out[pad:-pad, pad:-pad].astype(np.float32)


def directional(x, angle):
    yy, xx = np.mgrid[-12:13, -12:13]
    a = np.deg2rad(angle)
    along, across = xx * np.cos(a) + yy * np.sin(a), -xx * np.sin(a) + yy * np.cos(a)
    kernel = np.exp(-0.5 * ((along / 3) ** 2 + (across / 0.5) ** 2))
    kernel /= kernel.sum()
    padded = np.pad(x, ((12, 12), (12, 12), (0, 0)), mode="reflect")
    return np.stack([fftconvolve(padded[..., c], kernel, mode="valid") for c in range(3)], -1)


def apply_filter(x, blurry, spec, denoiser=None):
    family, p = spec["family"], spec["parameters"]
    if family in ("Gaussian", "Linear Gaussian"):
        data = x**2.2 if family == "Linear Gaussian" else x
        out = ndi.gaussian_filter(data, (p["sigma"], p["sigma"], 0), mode="reflect")
        if family == "Linear Gaussian":
            out = np.maximum(out, 0) ** (1 / 2.2)
    elif family == "Median":
        out = ndi.median_filter(x, size=(p["size"], p["size"], 1), mode="reflect")
    elif family == "Bilateral":
        out = restoration.denoise_bilateral(
            x,
            win_size=13,
            sigma_color=p["color"],
            sigma_spatial=3,
            bins=1024,
            mode="reflect",
            channel_axis=-1,
        )
    elif family == "Total variation":
        out = restoration.denoise_tv_chambolle(
            x, weight=p["weight"], max_num_iter=60, channel_axis=-1
        )
    elif family == "Wavelet":
        out = restoration.denoise_wavelet(
            x,
            sigma=p["sigma"],
            wavelet="db2",
            wavelet_levels=3,
            mode="soft",
            method="VisuShrink",
            channel_axis=-1,
        )
    elif family == "Non-local means":
        out = restoration.denoise_nl_means(
            x,
            patch_size=5,
            patch_distance=5,
            h=p["h"],
            fast_mode=True,
            preserve_range=True,
            channel_axis=-1,
        )
    elif family in ("Self-guided", "Blurry-guided"):
        out = guided(x, blurry if family == "Blurry-guided" else x, p["radius"], p["eps"])
    elif family == "Directional":
        out = directional(x, p["angle"])
    elif family in ("Fourier low-pass", "Laplacian smoothing"):
        out = spectral(x, family, p.get("cutoff", p.get("weight")))
    elif family == "Local range clamp":
        mid = ndi.median_filter(x, size=(5, 5, 1), mode="reflect")
        mad = ndi.median_filter(np.abs(x - mid), size=(5, 5, 1), mode="reflect")
        radius = p["factor"] * 1.4826 * mad + 2 / 255
        out = np.clip(x, mid - radius, mid + radius)
    elif family == "Sharpening control":
        out = x + p["amount"] * (x - ndi.gaussian_filter(x, (1, 1, 0), mode="reflect"))
    elif family == "DRUNet post-filter":
        if denoiser is None:
            raise ValueError("DRUNet requires the pinned pretrained denoiser")
        out = denoiser(x, p["sigma"] / 255)
    else:
        raise ValueError(f"Unknown filter family: {family}")
    if out.shape != x.shape or not np.isfinite(out).all():
        raise ValueError("Filter produced invalid values or shape")
    return np.asarray(out, np.float32)


def stats(x, original, flat):
    lum = luminance(x)
    gy, gx = np.gradient(lum)
    band = lum - ndi.gaussian_filter(lum, 1.5, mode="reflect")
    return dict(
        gradient_energy=float(np.mean(gx * gx + gy * gy)),
        flat_band_energy=float(np.mean(band[flat] ** 2)),
        change_mae=float(np.mean(np.abs(x - original))),
    )


def denoiser_on(device):
    import torch
    import torch.nn.functional as F

    from gyrorestore.drunet import COLOR_CHECKPOINT_SHA256, load_drunet

    torch.set_num_threads(4)
    path = Path.home() / "thesis/weights/drunet_color.pth"
    model = (
        load_drunet(path, expected_sha256=COLOR_CHECKPOINT_SHA256, channels=3, device=device)
        .eval()
        .requires_grad_(False)
    )

    @torch.no_grad()
    def run(x, sigma):
        y = torch.from_numpy(np.ascontiguousarray(x)).permute(2, 0, 1)[None].to(device)
        h, w = y.shape[-2:]
        y = F.pad(y, (0, -w % 8, 0, -h % 8), mode="reflect")
        noise = y.new_full((1, 1, *y.shape[-2:]), sigma)
        z = model(torch.cat((y, noise), 1))[0, :, :h, :w]
        return z.permute(1, 2, 0).cpu().numpy()

    return run, digest(path)


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=SOURCE)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--device", default="mps")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    images = args.out / "images"
    images.mkdir()
    split = json.loads(Path("reports/gbr-splits.json").read_text())
    scenes = split["monitor"]
    assert len(scenes) == 20 and not set(scenes) & set(split["sealed"])
    original_rows = [
        json.loads(line) for line in (args.source / "rows.jsonl").read_text().splitlines()
    ]
    assert [r["scene"] for r in original_rows] == scenes
    methods = specifications()
    run_dru, dru_hash = denoiser_on(args.device)
    manifest = dict(
        source=str(args.source),
        scenes=scenes,
        filters=methods,
        filter_count=len(methods),
        source_sha256={},
        drunet_sha256=dru_hash,
        domain="Saved display RGB, [0,1]; no new gamma transform except explicit linear controls",
        metrics_note="Descriptive only: lower ripple/gradient may mean more blur. No ground truth.",
        original_metrics=original_rows,
        results=[],
    )
    shutil.copyfile("reports/s57-filter-plan.json", args.out / "plan.json")
    shutil.copyfile(__file__, args.out / Path(__file__).name)
    for scene in scenes:
        arrays = {}
        for name in ("ours", "blurry", "b6"):
            src = args.source / f"{scene}_{name}.png"
            manifest["source_sha256"][src.name] = digest(src)
            shutil.copyfile(src, images / src.name)
            arrays[name] = np.asarray(Image.open(src).convert("RGB"), np.float32) / 255
        x, y = arrays["ours"], arrays["blurry"]
        gy, gx = np.gradient(luminance(y))
        gradient = gx * gx + gy * gy
        flat = gradient <= np.quantile(gradient[16:-16, 16:-16], 0.3)
        flat[:16] = flat[-16:] = False
        flat[:, :16] = flat[:, -16:] = False
        baseline = stats(x, x, flat)
        for name, a in arrays.items():
            manifest["results"].append(dict(scene=scene, filter=name, **stats(a, x, flat)))
        for method in methods:
            started = time.monotonic()
            out = apply_filter(x, y, method, run_dru)
            clipped = float(np.mean((out < 0) | (out > 1)))
            pixels = np.rint(np.clip(out, 0, 1) * 255).astype(np.uint8)
            path = images / f"{scene}_{method['id']}.png"
            Image.fromarray(pixels).save(path)
            row = dict(
                scene=scene,
                filter=method["id"],
                **stats(pixels / 255.0, x, flat),
                clipped_fraction=clipped,
                seconds=time.monotonic() - started,
                sha256=digest(path),
            )
            row["gradient_relative_to_ours"] = row["gradient_energy"] / max(
                baseline["gradient_energy"], 1e-15
            )
            row["ripple_relative_to_ours"] = row["flat_band_energy"] / max(
                baseline["flat_band_energy"], 1e-15
            )
            manifest["results"].append(row)
            print(scene, method["id"], method["label"], round(row["seconds"], 2), flush=True)
        write_json(args.out / "manifest.json", manifest)
    write_json(
        args.out / "status.json",
        dict(
            complete=True,
            images=20 * (3 + len(methods)),
            scenes=20,
            filters=len(methods),
            sealed_accessed=False,
        ),
    )


if __name__ == "__main__":
    main()
