#!/usr/bin/env python3
"""GyroBlur-Real, descriptive: B0 / B6 / ours on the same inputs, no-reference metrics + panels.

PROTOCOL: 002 Amendment 6, committed before any GyroBlur-Real output. User: "please run also
our's and baseline on the real testset" -> GyroBlur-Real, all scenes (one image each).

  Inputs    exactly B6's released real-data path (real_data/test.py): DNG demosaiced by
            rawpy (camera WB, raw colour space, gamma 1, 8-bit), rot90 k=3, crop 4000 x 3040,
            Lanczos resize to 760 x 1000 (cv2); the 11 gyro samples from the sample closest
            to the image timestamp over the 50 ms exposure; B6's hard-coded S22 K (the
            per-scene image_info K differs; recorded, not used, so both arms share K).
  B6        official GyroBlur-Synth checkpoint; its field from a line-by-line port of
            real_data/test.py's CMF (axes -x, y, -z; vectorised rotations; /4 rescale).
  Ours      A2 analytic H over the same 11 samples (K / 4), colour DRUNet DPIR, 8 stages,
            CG cap 300, sigma = max(blind, 7.65/255) (floor3, the V1 rule). camera_from_imu:
            the 24 proper signed permutations of the raw gyro axes, chosen by the forward
            floor ||M(H x_B6 - y)||^2 on 10 calibration scenes (random.Random("gbr-cal")),
            x_B6 = B6's output as the sharp proxy (no ground truth exists); fitted once,
            frozen, and the calibration scenes are excluded from every comparison.
  Score     outputs encoded as B6 saves them: (clip ** (1/2.2)) x 255, truncated to uint8.
            NIQE, BRISQUE (lower better) and TopIQ-NR KonIQ (higher better), pyiqa 0.1.16,
            the measures of GyroDVD's real-data table; stated to be weak. Per-scene paired
            differences ours - B6 with a scene bootstrap (10,000 draws, seed 0). Descriptive.
  Panels    fixed rule: the eval scenes at the min, median and max of TopIQ(ours) -
            TopIQ(B6), plus the first eval scene; full frames and one 256 x 256 crop at the
            maximum box-averaged gradient of B0.

    python examples/r_gyroblur_real.py --prep SRC --data DIR      # local, rawpy + cv2
    python examples/r_gyroblur_real.py --calibrate --data DIR --gdn CKPT     # local MPS
    python examples/r_gyroblur_real.py --run --data DIR --gdn CKPT --drunet CKPT --out DIR
    python examples/r_gyroblur_real.py --summarise DIR
"""

import argparse
import itertools
import json
import random
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from gyrorestore import gyrodeblur, perturb
from gyrorestore.data import listing
from gyrorestore.geometry import exposure_homographies, pose_count
from gyrorestore.operator import MotionBlur

K_S22 = np.array([[3.18259180e03, 0, 1.45868721e03], [0, 3.17929832e03, 2.11425739e03], [0, 0, 1]])
FLOOR, CAL = 7.65 / 255, 10
REPORT = Path("reports/gyroblur-real")


def prep(src, data):
    """B6's process_raw_blurry and gyro window, written once per scene (needs rawpy, cv2)."""
    import cv2
    import rawpy

    data.mkdir(parents=True, exist_ok=True)
    for folder in sorted(p for p in listing(src.iterdir()) if p.name.isdigit()):
        raw = rawpy.imread(str(folder / "blurry.dng"))
        rgb = raw.postprocess(use_camera_wb=True, output_color=rawpy.ColorSpace.raw,
                              no_auto_scale=False, no_auto_bright=False, gamma=(1, 1))  # fmt: skip
        blurry = ((np.rot90(rgb, k=3) / 255) * 255).astype(np.uint8)[0:4000, 0:3040, :]
        blurry = cv2.resize(src=blurry, dsize=(760, 1000), interpolation=cv2.INTER_LANCZOS4)
        Image.fromarray(blurry).save(data / f"{folder.name}.png")
        info = (folder / "image_info.txt").read_text().split()
        stamp, exposure = int(info[0]), float(info[2]) / 1e9
        rows = [r.split() for r in (folder / "gyro.txt").read_text().splitlines() if r.strip()]
        stamps = [int(r[0]) for r in rows]
        i = next(k for k in range(len(stamps)) if stamp < stamps[k])
        if abs(stamp - stamps[i]) > abs(stamp - stamps[i - 1]):
            i -= 1
        window = rows[i : i + int(exposure // 0.005) + 1][:: int(exposure // 0.05)]
        meta = {"scene": folder.name, "image_info": info, "times_ns": [int(r[0]) for r in window],
                "raw_rates": [[float(v) for v in r[1:4]] for r in window]}  # fmt: skip
        (data / f"{folder.name}.json").write_text(json.dumps(meta) + "\n")
    print(
        "prepared",
        len(list(listing(data.glob("*.png")))),
        "rawpy",
        rawpy.__version__,
        "cv2",
        cv2.__version__,
    )


def b6_field(meta, device):
    """real_data/test.py's CMF, ported line by line (CPU float32, then moved)."""
    t = torch.tensor(meta["times_ns"], dtype=torch.float64)
    raw = torch.tensor(meta["raw_rates"], dtype=torch.float32)
    x, y, z = -raw[:, 0], raw[:, 1], -raw[:, 2]
    k = torch.tensor(K_S22, dtype=torch.float32)
    index = torch.tensor([0, 2, 4, 6, 8, 0, 2, 4, 6, 8])
    coeff = ((t[1:] - t[:-1]) * (10 / 8) * 1e-9).float()
    ax, ay, az = ((v[:-1] + (v[1:] - v[:-1]) / 8 * index) * coeff for v in (x, y, z))

    def rotations(a, b, c):
        def pick(f, v):
            return torch.cat([f(v)[0:4], f(v)[5:9]])

        sx, cx, sy, cy, sz, cz = (pick(f, v) for v in (a, b, c) for f in (torch.sin, torch.cos))
        rx, ry, rz = (torch.zeros(8, 3, 3) for _ in range(3))
        rx[:, 0, 0], rx[:, 1, 1], rx[:, 1, 2], rx[:, 2, 1], rx[:, 2, 2] = 1, cx, -sx, sx, cx
        ry[:, 0, 0], ry[:, 0, 2], ry[:, 1, 1], ry[:, 2, 0], ry[:, 2, 2] = cy, sy, 1, -sy, cy
        rz[:, 0, 0], rz[:, 0, 1], rz[:, 1, 0], rz[:, 1, 1], rz[:, 2, 2] = cz, sz, -sz, cz, 1
        return torch.einsum("ijk, ikl, ilm -> ijm", rx, ry, rz)

    def hom(r):
        return k @ r @ torch.linalg.inv(k)

    rs = rotations(ax, ay, az)
    grid = np.mgrid[0:4000, 0:3040][::-1].transpose(1, 2, 0)[0::8, 0::8]
    cv = torch.tensor(
        np.concatenate([grid, np.ones(grid.shape[:2] + (1,))], -1), dtype=torch.float32
    )

    def disp(h):
        e = torch.einsum("ij, klj -> kli", h, cv)
        return (e / e[:, :, -1:])[:, :, :2] - cv[:, :, :2]

    r, pro = torch.eye(3), []
    for i in range(len(rs) // 2, len(rs)):
        r = rs[i] @ r
        pro.append(disp(hom(r)))
    r, pre = torch.eye(3), []
    for i in range(len(rs) // 2 - 1, -1, -1):
        r = r @ rs[i]
        pre.insert(0, disp(torch.linalg.inv(hom(r))))
    cmf = torch.cat(pre + pro, 2)
    for i in range(7, 4, -1):
        cmf[:, :, i * 2 : i * 2 + 2] -= cmf[:, :, i * 2 - 2 : i * 2]
    for j in range(0, 3):
        cmf[:, :, j * 2 : j * 2 + 2] -= cmf[:, :, j * 2 + 2 : j * 2 + 4]
    cmf[:, :, 0:8] = -cmf[:, :, 0:8]
    return (cmf / 4).permute(2, 0, 1).contiguous().to(device)


def load(data, scene, device):
    meta = json.loads((data / f"{scene}.json").read_text())
    y = np.asarray(Image.open(data / f"{scene}.png").convert("RGB"), np.float32) / 255
    return meta, torch.from_numpy(y).permute(2, 0, 1).contiguous().to(device)


def operator(meta, axes, shape, device, mask=None, cache=None, corr=None, pivot_scale=1.0):
    """`corr` (§31): RecipeNet's correction via perturb.geometry_correction (None = the frozen path,
    bit for bit; the pose count is recomputed under the correction)."""
    t = torch.tensor(meta["times_ns"], dtype=torch.float64)
    t = (t - t[0]) * 1e-9
    rates = torch.tensor(meta["raw_rates"], dtype=torch.float64)
    k = torch.tensor(K_S22, dtype=torch.float64).clone()
    k[:2] /= 4  # B6's own /4 mapping of the 4000 x 3040 crop to 1000 x 760
    align = torch.tensor(axes, dtype=torch.float64)
    kw = {"camera_from_imu": align}
    if corr is not None:
        rates, k, phi = perturb.geometry_correction(rates, k, align, corr, None, pivot_scale)
        kw["nuisance"] = phi
    n = pose_count(t, rates, k, 0.0, float(t[-1]), shape, **kw)
    h, w = exposure_homographies(t, rates, k, 0.0, float(t[-1]), samples=n, **kw)
    return MotionBlur(h.float().to(device), w.float().to(device), shape, mask=mask,
                      cache_entries=cache), n  # fmt: skip


def rotations24():
    out = []
    for perm in itertools.permutations(range(3)):
        for signs in itertools.product((1.0, -1.0), repeat=3):
            m = np.zeros((3, 3))
            for row, (col, sign) in enumerate(zip(perm, signs, strict=True)):
                m[row, col] = sign
            if np.linalg.det(m) > 0:
                out.append(m)
    return out


def scenes(data):
    allx = sorted(p.stem for p in listing(data.glob("*.png")) if p.stem.isdigit())
    cal = sorted(random.Random("gbr-cal").sample(allx, CAL))
    return cal, [s for s in allx if s not in cal]


def calibrate(args):
    device = torch.device("mps")
    gdn = gyrodeblur.load_network(args.gdn, device="mps")
    cal, _ = scenes(args.data)
    candidates = rotations24()
    floors = np.zeros(len(candidates))
    for scene in cal:
        meta, y = load(args.data, scene, device)
        x = gyrodeblur.predict(gdn, y, b6_field(meta, device))
        mask = torch.zeros(y.shape[-2:], dtype=torch.bool, device=device)
        mask[32:-32, 32:-32] = True
        for c, axes in enumerate(candidates):
            op, _ = operator(meta, axes, tuple(y.shape[-2:]), device, mask=mask)
            floors[c] += float(((op.forward(x) - y * mask).square()).sum() / (3 * mask.sum()))
    best = int(np.argmin(floors))
    ident = next(i for i, m in enumerate(candidates) if np.allclose(m, np.eye(3)))
    by_axes = {str(m.astype(int).tolist()): f for m, f in zip(candidates, floors, strict=True)}
    result = {"calibration_scenes": cal, "axes": candidates[best].astype(int).tolist(),
              "floor_ratio_best_vs_identity_axes": floors[best] / floors[ident],
              "floors": by_axes}  # fmt: skip
    REPORT.mkdir(parents=True, exist_ok=True)
    (REPORT / "calibration.json").write_text(json.dumps(result, indent=1) + "\n")
    print(json.dumps({k: result[k] for k in ("axes", "floor_ratio_best_vs_identity_axes")}))


def encode(image):
    """B6's save: (clip ** (1/2.2)) x 255, truncated."""
    return (
        ((image.detach().clamp(0, 1) ** (1 / 2.2)) * 255)
        .to(torch.uint8)
        .permute(1, 2, 0)
        .cpu()
        .numpy()
    )


def run(args):
    import pyiqa

    from gyrorestore.drunet import COLOR_CHECKPOINT_SHA256, denoise, load_drunet
    from gyrorestore.pnp import blind_sigma, restore_pnp

    device = torch.device("cuda")
    axes = np.array(json.loads((REPORT / "calibration.json").read_text())["axes"], float)
    gdn = gyrodeblur.load_network(args.gdn, device="cuda")
    dru = load_drunet(
        args.drunet, expected_sha256=COLOR_CHECKPOINT_SHA256, channels=3, device=device
    )
    metrics = {m: pyiqa.create_metric(m, device=device) for m in ("niqe", "brisque", "topiq_nr")}
    _, evals = scenes(args.data)
    args.out.mkdir(parents=True, exist_ok=True)
    for scene in evals:
        meta, y = load(args.data, scene, device)
        row = {"scene": scene}
        b6 = gyrodeblur.predict(gdn, y, b6_field(meta, device))
        op, n = operator(meta, axes, tuple(y.shape[-2:]), device, cache=200_000_000)
        support = op.mask.cpu().numpy()
        sigma = max(blind_sigma(y.permute(1, 2, 0).cpu().numpy(), support), FLOOR)
        result = restore_pnp(y, op.forward, op.adjoint, lambda x, s: denoise(dru, x, s),
                             noise_sigma=sigma, mask=op.mask[None].expand(3, -1, -1))  # fmt: skip
        row |= {
            "sigma": sigma,
            "poses": n,
            "nonconverged": sum(not r.converged for r in result.solves),
        }
        for arm, image in (("b0", y), ("b6", b6), ("ours", result.image)):
            encoded = encode(image)
            Image.fromarray(encoded).save(args.out / f"{scene}_{arm}.png")
            t = torch.from_numpy(encoded).permute(2, 0, 1)[None].float().div(255).to(device)
            with torch.no_grad():
                row[arm] = {m: float(f(t)) for m, f in metrics.items()}
        print("ROW", json.dumps(row), flush=True)


def summarise(path):
    from gyrorestore.analysis import paired_groups

    rows = [json.loads(x) for x in Path(path).read_text().splitlines()]
    summary = {"scenes": len(rows), "nonconverged": sum(r["nonconverged"] for r in rows)}
    for m in ("niqe", "brisque", "topiq_nr"):
        summary[m] = {a: float(np.mean([r[a][m] for r in rows])) for a in ("b0", "b6", "ours")}
        for base in ("b6", "b0"):
            pairs = [{"id": r["scene"], "group": r["scene"], "seed": 0,
                      "ours": r["ours"][m], "baseline": r[base][m]} for r in rows]  # fmt: skip
            summary[m][f"ours_minus_{base}"] = paired_groups(pairs)
    print(json.dumps(summary, indent=1))


def main():
    parser = argparse.ArgumentParser()
    for flag in ("--calibrate", "--run"):
        parser.add_argument(flag, action="store_true")
    parser.add_argument("--prep", type=Path)
    parser.add_argument("--summarise")
    parser.add_argument("--data", type=Path)
    parser.add_argument("--gdn")
    parser.add_argument("--drunet")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    if args.prep:
        prep(args.prep, args.data)
    elif args.calibrate:
        calibrate(args)
    elif args.run:
        run(args)
    else:
        summarise(args.summarise)


if __name__ == "__main__":
    main()
