#!/usr/bin/env python3
"""Visual panels: target | B0 | B6 | ours-floor3 on fixed frames, plus a misregistration check.

RULE (committed before any panel is rendered; user: "you must add the visualization the
restoration of GyroDeblurNet"; auditor's selection rule). VISUAL AND DIAGNOSTIC ONLY: no
number here enters the scoreboard.

  Frames    from the 100 V1 like-for-like frames (002 A4/A5 rows): the frames at the min,
            median (sorted index 50) and max of PSNR(ours-floor3) - PSNR(B6); plus
            calibration frame 1 (the status page's example; 20-frame calibration set).
  Arms      target (stored sRGB GT); B0; B6 (released checkpoint, 11-sample field, as in
            A4; run here on MPS, G6-checked); ours-floor3 (DPIR, sigma = max(blind,
            7.65/255), t_d = +5 ms, as in A5; V1 frames restored on an L4 by --restore,
            calibration frame 1 from the committed sigma-diagnostic panel). All panels are
            sRGB bytes round(clip ** (1/2.2) x 255).
  Numbers   each panel's PSNR / SSIM vs the target (gyrodvd_metrics), labelled with set and
            arm. Crop: 256 x 256 centred on the maximum of the 31 x 31 box-averaged gradient
            magnitude of the target (same crop for every arm of a frame).
  Shift     diagnostic: PSNR after the best global integer+subpixel shift (grid +-2 px,
            0.25 px, bilinear) of each output against the target; if ours gains much more
            than B6, misregistration is part of the gap. Never on the scoreboard.

    python examples/v1_visual_panels.py --select
    python examples/v1_visual_panels.py --restore --root DIR --drunet CKPT --out DIR   # L4
    python examples/v1_visual_panels.py --render --root DIR --cal-root DIR --gdn CKPT \\
        --ours DIR --out DIR                                                          # MPS
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

sys.path.insert(0, str(Path(__file__).parent))
import gate_g  # noqa: E402

from gyrorestore.benchmark import gyrodvd_metrics  # noqa: E402

T_D, FLOOR, CROP = 0.005, 7.65 / 255, 256


def select():
    new = {r["key"]: r for r in map(json.loads, open("reports/v1-lfl-floor3/rows.jsonl"))}
    old = [json.loads(x) for x in open("reports/v1-like-for-like/rows.jsonl")]
    diff = sorted(
        (new[r["key"]]["ours_floor3"]["psnr_db"] - r["b6"]["psnr_db"], r["key"]) for r in old
    )
    return {"min": diff[0], "median": diff[50], "max": diff[-1]}


def restore(args):
    from gyrorestore.drunet import COLOR_CHECKPOINT_SHA256, denoise, load_drunet
    from gyrorestore.pnp import blind_sigma, restore_pnp

    device = torch.device("cuda")
    gate_g.CACHE = 600_000_000
    dru = load_drunet(
        args.drunet, expected_sha256=COLOR_CHECKPOINT_SHA256, channels=3, device=device
    )
    nuisance = torch.zeros(7, dtype=torch.float64)
    nuisance[0] = T_D
    args.out.mkdir(parents=True, exist_ok=True)
    for _, key in select().values():
        video, index = key.rsplit("/", 1)
        frame = gate_g.Frame(args.root / "GyroVD_Syn_train" / video, int(index), device)
        frame.poses = gate_g.pose_count(
            frame.times, frame.rates, frame.k, frame.start, frame.end, frame.shape,
            camera_from_imu=frame.align, nuisance=nuisance,
        )  # fmt: skip
        op = frame.operator(nuisance, None)
        sigma = max(blind_sigma(frame.y_np, op.mask.cpu().numpy()), FLOOR)
        result = restore_pnp(
            frame.y, op.forward, op.adjoint, lambda x, s: denoise(dru, x, s),
            noise_sigma=sigma, mask=op.mask[None].expand(3, -1, -1),
        )  # fmt: skip
        name = key.replace("/", "_")
        Image.fromarray(gate_g.srgb_bytes(result.image)).save(args.out / f"{name}.png")
        print("RESTORED", key, flush=True)


def crop_box(target):
    gray = torch.from_numpy(target.astype(np.float32).mean(-1))[None, None]
    gx, gy = gray[..., :, 1:] - gray[..., :, :-1], gray[..., 1:, :] - gray[..., :-1, :]
    mag = F.pad(gx.abs(), (0, 1)) + F.pad(gy.abs(), (0, 0, 0, 1))
    smooth = F.avg_pool2d(mag, 31, stride=1, padding=15)[0, 0]
    h, w = smooth.shape
    half = CROP // 2
    inner = smooth[half : h - half, half : w - half]
    r, c = divmod(int(inner.argmax()), inner.shape[1])
    return c, r, c + CROP, r + CROP  # (left, top, right, bottom) in the target's frame


def best_shift_psnr(output, target):
    out = torch.from_numpy(output.astype(np.float32) / 255).permute(2, 0, 1)[None]
    ref = torch.from_numpy(target.astype(np.float32) / 255).permute(2, 0, 1)[None]
    h, w = ref.shape[-2:]
    best = -1.0
    m = 4  # ignore a border wider than the largest shift
    for dy in np.arange(-2, 2.01, 0.25):
        for dx in np.arange(-2, 2.01, 0.25):
            theta = torch.tensor([[[1, 0, 2 * dx / w], [0, 1, 2 * dy / h]]], dtype=torch.float32)
            grid = F.affine_grid(theta, out.shape, align_corners=False)
            moved = F.grid_sample(out, grid, mode="bilinear", align_corners=False)
            mse = (moved - ref)[..., m:-m, m:-m].square().mean()
            best = max(best, float(10 * torch.log10(1 / mse)))
    return best


def render(args):
    from v1_like_for_like import gdn_field

    from gyrorestore import gyrodeblur
    from gyrorestore.benchmark import read_gyrodvd_frame

    gdn = gyrodeblur.load_network(args.gdn, device="mps")
    picks = select()
    frames = [(label, key, args.root, args.ours / f"{key.replace('/', '_')}.png", "V1 100")
              for label, (_, key) in picks.items()]  # fmt: skip
    cal = json.loads(Path("reports/v1-a2-calibration.json").read_text())["frames"][1]
    frames.append(("example", f"{cal['video']}/{cal['index']:06d}", args.cal_root,
                   Path("reports/v1-sigma-diagnostic/a_1_floor3.png"), "calibration 20"))  # fmt: skip
    args.out.mkdir(parents=True, exist_ok=True)
    report = []
    for label, key, root, ours_path, subset in frames:
        video, index = key.rsplit("/", 1)
        folder = root / "GyroVD_Syn_train" / video
        data = read_gyrodvd_frame(folder, int(index))
        reference = gate_g.stored_reference(folder, int(index))
        target = np.ascontiguousarray(np.rot90(reference, -1))
        y = torch.from_numpy(data["blur"]).permute(2, 0, 1).contiguous().to("mps")
        b6 = gyrodeblur.predict(gdn, y, gdn_field(data, data["blur"].shape[:2]).to("mps"))
        panels = {"target": target, "b0": gate_g.srgb_bytes(y), "b6": gate_g.srgb_bytes(b6),
                  "ours_floor3": np.asarray(Image.open(ours_path).convert("RGB"))}  # fmt: skip
        box = crop_box(target)
        entry = {"label": label, "key": key, "set": subset, "crop": box, "arms": {}}
        for arm, image in panels.items():
            name = f"{label}_{arm}"
            Image.fromarray(image).save(args.out / f"{name}.png")
            Image.fromarray(image).crop(box).save(args.out / f"{name}_crop.png")
            if arm != "target":
                metrics = gyrodvd_metrics(image, reference)
                metrics["psnr_best_shift"] = best_shift_psnr(image, target)
                entry["arms"][arm] = metrics
        report.append(entry)
        print(label, key, {a: round(m["psnr_db"], 2) for a, m in entry["arms"].items()}, flush=True)
    (args.out / "panels.json").write_text(json.dumps(report, indent=1) + "\n")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--select", action="store_true")
    parser.add_argument("--restore", action="store_true")
    parser.add_argument("--render", action="store_true")
    parser.add_argument("--root", type=Path)
    parser.add_argument("--cal-root", type=Path)
    parser.add_argument("--drunet")
    parser.add_argument("--gdn")
    parser.add_argument("--ours", type=Path)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    if args.restore:
        restore(args)
    elif args.render:
        render(args)
    else:
        print(json.dumps(select(), indent=1))


if __name__ == "__main__":
    main()
