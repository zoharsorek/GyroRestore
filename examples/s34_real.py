#!/usr/bin/env python3
"""019 §34 step 1R: GyroDeblurNet on REAL images (the 20 GyroBlur-Real monitor scenes, R20) with
its own released real-data field (b6_field: real_data/test.py's CMF on the 11 recorded samples)
vs the same field rebuilt from the gyro corrected by the §32 chain RecipeNet. Forward only.

RecipeNet's inputs on a real frame are the chain's (s31_chain.frame: the 1-step early stop on the
own operator, its maps and blind σ_n, the camera-frame rates resampled to 3×64), as s31_eval's
R20 path. Its correction on the raw gyro.txt stream, in the camera frame c = A·raw (A = AXES):
read the gyro t̂ earlier, subtract the bias, rotate by R(d̂r), scale by the OIS gain (hprime.
model_rates' order); back to the raw frame; b6_field on the corrected samples at the recorded
timestamps. The pivot is not applied: GyroDeblurNet's field has none (as fair_field). A zero
correction rebuilds b6_field bit for bit (checked per scene, `zero_ok`).

No ground truth on real images: NR metrics (NIQE-MATLAB, TopIQ-NR; weak and known to reward
ghosting, so never read alone), the predicted corrections, and a blind gallery: per scene one
strip [blurry | X | Y] with (X, Y) a seeded permutation of (b6, b6_recipe); the key goes to
OUT/blind_key.json and its SHA-256 is printed before anyone looks.

    python examples/s34_real.py --chain-ckpt CKPT --gdn GDN_PT --out DIR [--device cuda --limit N]
"""

import argparse
import hashlib
import json
import os
import random
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).parent))
import s30_table as tab  # noqa: E402
import s31_chain  # noqa: E402
from r30_trust import drunet_on  # noqa: E402
from r_eval import SHAPE, SPLITS, nr_metrics  # noqa: E402
from r_factorial import AXES  # noqa: E402
from r_gyroblur_real import K_S22, b6_field, encode, load  # noqa: E402
from r_gyroblur_real import operator as own_operator  # noqa: E402
from r_t1 import PREP, RAW  # noqa: E402
from s33_eval import chain_recipe, model_from  # noqa: E402
from s34_real_pma import real_geometry  # noqa: E402

from gyrorestore import gyrodeblur, kernel_set  # noqa: E402
from gyrorestore.recipe import so3_exp  # noqa: E402
from gyrorestore.recipe_head import FIELDS, to_correction  # noqa: E402

SEED = "s34-real-blind"
PREP, RAW = (Path(os.environ.get(k, v)) for k, v in (("R20_PREP", PREP), ("R20_RAW", RAW)))  # VM


def corrected_meta(meta: dict, scene: str, corr: dict) -> dict:
    """meta with raw_rates rebuilt from gyro.txt under RecipeNet's correction (module docstring)."""
    rows = [r.split() for r in (RAW / scene / "gyro.txt").read_text().splitlines() if r.strip()]
    t = np.array([int(r[0]) for r in rows], np.float64)
    raw = np.array([[float(v) for v in r[1:4]] for r in rows])
    at = np.asarray(meta["times_ns"], np.float64) - corr["t_d"] * 1e9
    read = np.stack([np.interp(at, t, raw[:, a]) for a in range(3)], 1)
    a = np.asarray(AXES, np.float64)
    c = read @ a.T - np.asarray(corr["bias"])
    rot = so3_exp(torch.tensor(corr["dr"], dtype=torch.float64)).numpy()
    c = (c @ rot) * np.exp(corr["log_ois"])
    return meta | {"raw_rates": (c @ a).tolist()}


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--chain-ckpt", required=True)
    p.add_argument("--gdn", required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--device", default="cuda")
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--no-ois", action="store_true", help="log_ois = 0: no OIS-gain correction")
    p.add_argument(
        "--model-ckpt",
        help="§34 arm D: the whole model (RecipeNet + ΔV) on the real "
        "geometry replaces the RecipeNet-corrected b6_field arm",
    )
    p.add_argument("--config", default="gyrorestore.training.configs.s33.kset:arm_d")
    args = p.parse_args()
    dev = torch.device(args.device)
    (args.out / "strips").mkdir(parents=True, exist_ok=True)
    recipe = chain_recipe(args.chain_ckpt, dev)
    model = model_from(args.config, args.model_ckpt, args.gdn, dev) if args.model_ckpt else None
    k_real = np.asarray(K_S22, np.float64).copy()
    k_real[:2] /= 4  # the 1000 × 760 frame
    gdn = gyrodeblur.load_network(args.gdn, device=args.device)
    dru, nr = drunet_on(dev), nr_metrics(dev)
    scenes = json.loads(SPLITS.read_text())["monitor"]
    scenes = scenes[: args.limit] if args.limit else scenes
    rng, key = random.Random(SEED + ("-noois" if args.no_ois else "")), {}
    with open(args.out / "rows.jsonl", "w") as fh:
        for scene in scenes:
            meta, y = load(PREP, scene, dev)
            light = tab.light_y(y.permute(1, 2, 0).cpu())
            op = own_operator(meta, AXES, SHAPE, dev)[0]
            with torch.no_grad():
                _, _, maps, sigma_n = s31_chain.frame(y, light, op, dru)
                t = (np.asarray(meta["times_ns"], np.float64) - meta["times_ns"][0]) * 1e-9
                gyro = tab.resample(t, np.asarray(meta["raw_rates"]) @ np.asarray(AXES).T)
                raw = recipe(maps.to(dev), sigma_n.to(dev), torch.as_tensor(gyro)[None].to(dev))
                if args.no_ois:  # 019 §34 analysis: timing, bias and alignment only
                    raw[0, FIELDS.index("log_ois")] = 0.0
                corr = to_correction(raw[0].cpu())
                zero = {"t_d": 0.0, "bias": (0.0,) * 3, "log_ois": 0.0, "dr": (0.0,) * 3}
                field = b6_field(meta, dev)
                zero_ok = bool(torch.equal(b6_field(corrected_meta(meta, scene, zero), dev),
                                           field))  # fmt: skip
                if model is None:
                    f_rec = b6_field(corrected_meta(meta, scene, corr), dev)
                    xs = {"b6": gyrodeblur.predict(gdn, y, field),
                          "b6_recipe": gyrodeblur.predict(gdn, y, f_rec)}  # fmt: skip
                else:  # arm D: native field from its own RecipeNet + ΔV, on the real geometry
                    rows_g = [r.split() for r in (RAW / scene / "gyro.txt").read_text().splitlines()
                              if r.strip()]  # fmt: skip
                    g = real_geometry([int(r[0]) for r in rows_g],
                                      [[float(v) for v in r[1:4]] for r in rows_g],
                                      meta["times_ns"], AXES, k_real)  # fmt: skip
                    g_in = torch.as_tensor(gyro)[None].to(dev)
                    mo = model(y[None], None, [g], maps.to(dev), sigma_n.to(dev), g_in,
                               case=None, box=None)  # fmt: skip
                    raw = mo["recipe"].clone()
                    raw[0, FIELDS.index("log_ois")] = 0.0
                    corr = to_correction(raw[0].cpu())
                    # D2 (auditor): the reference shares arm D's field port (zero correction)
                    ref = kernel_set.native_field(
                        g, None, 0, 0, tuple(y.shape[-2:]), torch.zeros(10)
                    )
                    xs = {
                        "b6": gyrodeblur.predict(gdn, y, ref.to(dev)),
                        "b6_recipe": mo["x_hat"][0],
                    }
            physical = {k: list(v) if isinstance(v, tuple) else v for k, v in corr.items()}
            row = {"scene": scene, "zero_ok": zero_ok, "recipe_pred": raw[0].cpu().tolist(),
                   "corr": physical}  # fmt: skip
            pix = {"blurry": encode(y)} | {k: encode(x) for k, x in xs.items()}
            diff = np.abs(pix["b6"].astype(np.int16) - pix["b6_recipe"].astype(np.int16))
            row["diff_mean_255"], row["diff_max_255"] = float(diff.mean()), int(diff.max())
            row["no_visible_change"] = row["diff_mean_255"] < 1.0  # C5: < 1/255 on average
            for k, im in pix.items():
                Image.fromarray(im).save(args.out / f"{scene}_{k}.png")
                if k != "blurry" and nr:
                    tt = torch.from_numpy(im).permute(2, 0, 1)[None].float().div(255).to(dev)
                    with torch.no_grad():
                        row[k] = {m: float(f(tt)) for m, f in nr.items()}
            order = ["b6", "b6_recipe"]
            rng.shuffle(order)
            key[scene] = {"order": order, "no_visible_change": row["no_visible_change"]}
            strip = np.concatenate([pix["blurry"]] + [pix[k] for k in order], 1)
            Image.fromarray(strip).save(args.out / "strips" / f"{scene}.png")
            fh.write(json.dumps(row) + "\n")
            fh.flush()
            print("SCENE", scene, "zero_ok", zero_ok, flush=True)
    blob = json.dumps(key, sort_keys=True).encode()
    (args.out / "blind_key.json").write_bytes(blob)
    print("BLIND_KEY_SHA256", hashlib.sha256(blob).hexdigest(), flush=True)
    same = sum(v["no_visible_change"] for v in key.values())
    print("NO_VISIBLE_CHANGE", same, "of", len(key), flush=True)  # C5: printed, not hidden
    print("REAL_DONE", flush=True)


if __name__ == "__main__":
    sys.exit(main())
