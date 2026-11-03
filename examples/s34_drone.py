#!/usr/bin/env python3
"""019 §34 add-on analysis, step 3: 6 seeded frames of the drone capture 120113 (visual only).

UNINTERPRETABLE FOR COMPARING METHODS (pre-registered, 3890be5): exposure 190 ms (75–500 px blur,
outside GyroDeblurNet's training regime) and the camera–IMU axis mapping is NOT established (axis
gate run 4 inconclusive); the GBR AXES are assumed, so a bad output cannot be told from a wrong
axis guess. Nominal intrinsics (f = 8 mm / 3.45 µm), host-anchored clock and the static-start
gyro bias as in axis_timing_gate.measure. No tuning.

Per frame (random.Random("s34-drone").sample of the frames whose exposure ± 10 samples lies in
the IMU record): the exposure resampled to 11 samples (+10 each side for the kernel set); arms
  identity     the blurred input
  gdn          GyroDeblurNet on its generator field from the (assumed-axis) gyro
  recipe       + the §32 RecipeNet's correction with log_ois = 0
  pma          + the §33 arm B PMA add-on, its RecipeNet's log_ois = 0
with the reblur RMSE of each output under the uncorrected operator. One strip per frame.

    python examples/s34_drone.py --chain-ckpt CKPT --pma-ckpt ARM_B_CKPT --gdn GDN_PT --out DIR
"""

import argparse
import json
import os
import random
import sys
from pathlib import Path

import numpy as np
import tifffile
import torch
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).parent))
import s30_table as tab  # noqa: E402
import s31_chain  # noqa: E402
from axis_timing_gate import FOCAL, SHAPE, STATIC_S, K  # noqa: E402
from r30_trust import drunet_on  # noqa: E402
from r_factorial import AXES  # noqa: E402
from r_gyroblur_real import encode  # noqa: E402
from s33_eval import chain_recipe, model_from  # noqa: E402
from s34_real_pma import CONFIG, OIS, no_ois, real_geometry  # noqa: E402

from gyrorestore import gyrodeblur, kernel_set  # noqa: E402
from gyrorestore.data import ClockMap, read_camera, read_yost  # noqa: E402
from gyrorestore.geometry import exposure_homographies, pose_count  # noqa: E402
from gyrorestore.motion_field import generate  # noqa: E402
from gyrorestore.operator import MotionBlur  # noqa: E402
from gyrorestore.recipe import so3_exp  # noqa: E402
from gyrorestore.recipe_head import to_correction  # noqa: E402

CAPTURE = "/Volumes/PortableSSD/Zohar Research/capture_20251215_120113"
ROOT = Path(os.environ.get("DRONE_ROOT", CAPTURE))  # the VM gets only the 6 picked frames + IMU
PICKS = (88, 95, 127, 196, 257, 411)  # the seed's picks from the 681 eligible frames (asserted)
CAPTION = "axis = GBR AXES (unverified), exposure 190 ms, outside the training regime"
EXT, N = 10, 6


def imu_and_frames():
    camera, imu = read_camera(ROOT / "camera_timestamps.csv"), read_yost(ROOT / "imu_yost.csv")
    first_host = int((ROOT / "camera_timestamps.csv").read_text().splitlines()[1].split(",")[1])
    clock = ClockMap(camera[0].hardware_ns, (first_host - int(imu.host_ns[0])) * 1e-9, 1e-9)
    times = ClockMap(int(imu.ticks[0]), 0.0, 1e-6)(imu.ticks)
    static = times < times[0] + STATIC_S
    gyro = imu.gyro - imu.gyro[static].mean(axis=0)
    frames = []
    for f in camera:
        t0, t1 = f.interval(clock, timestamp_event="start")
        dt = (t1 - t0) / 10
        ok = times[0] < t0 - (EXT + 1) * dt and t1 + (EXT + 1) * dt < times[-1]
        if ok and (ROOT / f"frame_{f.frame_id:06d}.tiff").exists():
            frames.append((f.frame_id, t0, t1))
    return times, gyro, frames


def field_of(t_ns, cam, shape):
    return kernel_set._encode_window(generate(t_ns, cam, K, shape).point_homographies, 0, 0, shape)


def corrected_cam(times, gyro, ts, corr):
    """Camera-frame rates under a correction (t̂ earlier, bias, R(d̂r); OIS gain left at 1)."""
    raw = np.stack([np.interp(ts - corr["t_d"], times, gyro[:, a]) for a in range(3)], 1)
    rot = so3_exp(torch.tensor(corr["dr"], dtype=torch.float64)).numpy()
    return (raw @ np.asarray(AXES, np.float64).T - np.asarray(corr["bias"])) @ rot


def main() -> None:
    p = argparse.ArgumentParser()
    for k in ("--chain-ckpt", "--pma-ckpt", "--gdn"):
        p.add_argument(k, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--device", default="cpu")
    p.add_argument("--limit", type=int, default=0, help="first N picks (mechanics only)")
    args = p.parse_args()
    dev = torch.device(args.device)
    args.out.mkdir(parents=True, exist_ok=True)
    times, gyro, frames = imu_and_frames()
    picks = sorted(random.Random("s34-drone").sample(frames, N))
    if len(frames) == N:  # the VM bundle: the 6 frames themselves
        picks = frames
    assert tuple(f for f, _, _ in picks) == PICKS, picks
    picks = picks[: args.limit] if args.limit else picks
    recipe = chain_recipe(args.chain_ckpt, dev)
    pma = model_from(CONFIG, args.pma_ckpt, args.gdn, dev)
    gdn = gyrodeblur.load_network(args.gdn, device=args.device)
    dru = drunet_on(dev)
    a = np.asarray(AXES, np.float64)
    with open(args.out / "rows.jsonl", "w") as fh:
        for fid, t0, t1 in picks:
            img = tifffile.imread(ROOT / f"frame_{fid:06d}.tiff").astype(np.float32) / 65535
            y = torch.from_numpy(img)[None].expand(3, -1, -1).contiguous().to(dev)
            dt = (t1 - t0) / 10
            ts = t0 + dt * np.arange(-EXT, 11 + EXT)  # 31 uniform samples, exposure = [10, 20]
            raw = np.stack([np.interp(ts, times, gyro[:, i]) for i in range(3)], 1)
            t_ns = np.round((ts - t0) * 1e9).astype(np.int64)
            cam = raw @ a.T
            ex = slice(EXT, EXT + 11)
            field = field_of(t_ns[ex], cam[ex], SHAPE).to(dev)
            tt = torch.tensor((ts - t0), dtype=torch.float64)
            kw = {"camera_from_imu": torch.tensor(a)}
            rr = torch.tensor(raw, dtype=torch.float64)
            kk = torch.tensor(K, dtype=torch.float64)
            n = pose_count(tt, rr, kk, 0.0, t1 - t0, SHAPE, **kw)
            h, w = exposure_homographies(tt, rr, kk, 0.0, t1 - t0, samples=n, **kw)
            op = MotionBlur(h.float().to(dev), w.float().to(dev), SHAPE)
            light = tab.light_y(y.permute(1, 2, 0).cpu())
            with torch.no_grad():
                _, _, maps, sigma_n = s31_chain.frame(y, light, op, dru)
                g_in = torch.as_tensor(tab.resample(ts[ex] - t0, cam[ex]))[None].to(dev)
                pred = recipe(maps.to(dev), sigma_n.to(dev), g_in)[0].cpu()
                pred[OIS] = 0.0
                corr = to_correction(pred)
                f_rec = field_of(t_ns[ex], corrected_cam(times, gyro, ts, corr)[ex], SHAPE)
                g = real_geometry(t_ns, raw, t_ns[ex], AXES, K)
                with no_ois(pma):
                    x_pma = pma(y[None], field[None], [g], maps.to(dev), sigma_n.to(dev),
                                g_in)["x_hat"][0]  # fmt: skip
                xs = {"identity": y, "gdn": gyrodeblur.predict(gdn, y, field),
                      "recipe": gyrodeblur.predict(gdn, y, f_rec.to(dev)),
                      "pma": x_pma}  # fmt: skip
                support = op.mask & torch.from_numpy(~light).to(dev)
                row = {"frame": fid, "t0": t0, "focal_px": FOCAL, "caption": CAPTION,
                       "corr_noois": {k: list(v) if isinstance(v, tuple) else v
                                      for k, v in corr.items()}}  # fmt: skip
                for k, x in xs.items():
                    r = (op.forward(x.clamp(0, 1)) - y)[:, support]
                    row[f"reblur_rmse_{k}"] = float(r.square().mean().sqrt())
            tiles = [encode(x) for x in xs.values()]
            strip = Image.fromarray(np.concatenate(tiles, 1))
            strip = strip.resize((strip.width // 2, strip.height // 2), Image.LANCZOS)
            draw = ImageDraw.Draw(strip)
            draw.text((8, 8), f"frame {fid}: {' | '.join(xs)} — {CAPTION}", fill=(255, 64, 64))
            strip.save(args.out / f"frame{fid:06d}.png")
            fh.write(json.dumps(row) + "\n")
            fh.flush()
            print("FRAME", fid, {k: round(v, 4) for k, v in row.items() if k.startswith("reblur")},
                  flush=True)  # fmt: skip
    print("DRONE_DONE", flush=True)


if __name__ == "__main__":
    sys.exit(main())
