#!/usr/bin/env python3
"""V1 like-for-like, new descriptive row: ours with the floor3 sigma rule and A2 t_d = +5 ms.

PROTOCOL: 002 Amendment 5, committed before any frame is restored.

  Frames    the same 100 frames of reports/v1-like-for-like-set.json; re-streamed with
            v1_like_for_like.stream, and every file SHA-256 must equal the committed set,
            else abort before any restoration.
  Ours      gate_g.Frame (A2 analytic H, placeholder axes diag(1, -1, -1)) with t_d = +5 ms
            (the A2 fit, reports/v1-a2-calibration.json) and its pose count; colour DRUNet
            DPIR, 8 stages, CG cap 300, rtol 1e-5; sigma = max(blind, 7.65/255) ("floor3").
            floor3 and t_d were chosen on the 20 calibration frames (43 reserved videos),
            disjoint from these 100; floor3 was the better of a preregistered pair.
  Reused    B0 and B6 rows from 2a32e9d (A100), not rerun; this row runs on an L4
            (user: "go with L4";
            B6 passed G6 against the same MPS outputs on L4 0.0046 dB and A100 0.0048 dB;
            stated as a device difference, not tested for DPIR).
  Score     as Amendment 4: gyrodvd_metrics on sRGB bytes, LPIPS pyiqa 0.1.16; paired
            video-level bootstrap vs B6, B0 and the old "ours" row. Descriptive.
  Output    one "ROW {json}" line per frame on stdout (the VM is released by `colab run`).

    python examples/v1_lfl_floor3.py --dest DIR --drunet CKPT      # on the VM
    python examples/v1_lfl_floor3.py --summarise ROWS_JSONL        # locally
"""

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).parent))
import gate_g  # noqa: E402
from v1_like_for_like import stream  # noqa: E402

from gyrorestore.analysis import paired_groups  # noqa: E402
from gyrorestore.benchmark import gyrodvd_metrics  # noqa: E402
from gyrorestore.drunet import COLOR_CHECKPOINT_SHA256, denoise, load_drunet  # noqa: E402
from gyrorestore.pnp import blind_sigma, restore_pnp  # noqa: E402

T_D, FLOOR = 0.005, 7.65 / 255
SET = Path("reports/v1-like-for-like-set.json")


def run(args):
    import pyiqa

    committed = json.loads(SET.read_text())
    stream(args.dest)
    for name, digest in committed["file_sha256"].items():
        actual = hashlib.sha256((args.dest / name).read_bytes()).hexdigest()
        if actual != digest:
            raise SystemExit(f"SHA mismatch {name}")
    print("SHA_OK", len(committed["file_sha256"]), flush=True)
    device = torch.device("cuda")
    gate_g.CACHE = args.cache_entries
    dru = load_drunet(
        args.drunet, expected_sha256=COLOR_CHECKPOINT_SHA256, channels=3, device=device
    )
    lpips = pyiqa.create_metric("lpips", device=device)
    nuisance = torch.zeros(7, dtype=torch.float64)
    nuisance[0] = T_D
    for video, indices in committed["frames"].items():
        folder = args.dest / "GyroVD_Syn_train" / video
        for index in indices:
            began = time.perf_counter()
            row = {"key": f"{video}/{index:06d}", "video": video, "index": index}
            frame = gate_g.Frame(folder, index, device)
            frame.poses = gate_g.pose_count(
                frame.times, frame.rates, frame.k, frame.start, frame.end, frame.shape,
                camera_from_imu=frame.align, nuisance=nuisance,
            )  # fmt: skip
            op = frame.operator(nuisance, None)
            sigma = max(blind_sigma(frame.y_np, op.mask.cpu().numpy()), FLOOR)
            mask3 = op.mask[None].expand(3, -1, -1)
            result = restore_pnp(
                frame.y, op.forward, op.adjoint, lambda x, s: denoise(dru, x, s),
                noise_sigma=sigma, mask=mask3,
            )  # fmt: skip
            encoded = gate_g.srgb_bytes(result.image)
            reference = gate_g.stored_reference(folder, index)
            row["ours_floor3"] = gyrodvd_metrics(encoded, reference)
            with torch.no_grad():
                pred = torch.from_numpy(encoded).permute(2, 0, 1)[None].float().div(255)
                gt = torch.from_numpy(np.rot90(reference, -1).copy()).permute(2, 0, 1)[None]
                row["ours_floor3"]["lpips"] = float(
                    lpips(pred.to(device), gt.float().div(255).to(device))
                )
            row |= {"sigma": sigma, "poses": frame.poses,
                    "nonconverged": sum(not r.converged for r in result.solves),
                    "seconds": time.perf_counter() - began,
                    "device": torch.cuda.get_device_name()}  # fmt: skip
            print("ROW", json.dumps(row), flush=True)


def summarise(path):
    new = {r["key"]: r for r in map(json.loads, Path(path).read_text().splitlines())}
    old = [
        json.loads(x) for x in Path("reports/v1-like-for-like/rows.jsonl").read_text().splitlines()
    ]
    ok = [r | {"ours_floor3": new[r["key"]]["ours_floor3"]} for r in old
          if r["key"] in new and all(a in r for a in ("b0", "b6", "ours"))]  # fmt: skip
    summary = {"frames": len(ok), "videos": len({r["video"] for r in ok}),
               "nonconverged": sum(new[r["key"]]["nonconverged"] for r in ok)}  # fmt: skip
    for metric in ("psnr_db", "ssim", "lpips"):
        arms = ("b0", "b6", "ours", "ours_floor3")
        summary[metric] = {a: float(np.mean([r[a][metric] for r in ok])) for a in arms}
        for base in ("b6", "b0", "ours"):
            pairs = [{"id": r["key"], "group": r["video"], "seed": 0,
                      "ours": r["ours_floor3"][metric], "baseline": r[base][metric]}
                     for r in ok]  # fmt: skip
            summary[metric][f"floor3_minus_{base}"] = paired_groups(pairs)
    print(json.dumps(summary, indent=1))
    return summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dest", type=Path)
    parser.add_argument("--drunet")
    parser.add_argument("--cache-entries", type=int, default=600_000_000)
    parser.add_argument("--summarise")
    args = parser.parse_args()
    summarise(args.summarise) if args.summarise else run(args)


if __name__ == "__main__":
    main()
