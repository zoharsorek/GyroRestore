#!/usr/bin/env python3
"""019 §34 add-on analysis, step 2: the trained PMA kernel-set add-on (§33 arm B checkpoint) on the
20 R20 real scenes, full frame, GyroDeblurNet's own real field (b6_field). Forward only.

The add-on needs a Geometry; on a real frame `real_geometry` builds it from gyro.txt (camera frame
c = AXES·raw, the s31 R20 convention), the 11 recorded exposure samples, and K_S22 scaled to the
1000 × 760 frame, with every synthetic error field at its neutral value. Two arms against GDN:
  pma        the add-on as trained (its RecipeNet includes the OIS-gain term)
  pma_noois  the same with RecipeNet's log_ois output forced to 0
Gates logged per scene (019 §34, auditor Q2): `zero_ok` (first scene: the add-on zeroed equals GDN
bit for bit) and `extent` (the kernel set's exposure path length vs b6_field's motion magnitude,
both in px of the 1000 × 760 frame, mean over the frame; their ratio must be ≈ 1).
Blind gallery: one strip per scene and pair [blurry | X | Y], seeded order per pair, keys and their
SHA-256 printed, the no-visible-change count per pair.

    python examples/s34_real_pma.py --ckpt ARM_B_LAST_CKPT --gdn GDN_PT --out DIR [--device cpu]
"""

import argparse
import hashlib
import json
import os
import random
import sys
import time
from contextlib import contextmanager, nullcontext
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
from s33_eval import model_from  # noqa: E402

from gyrorestore import gyrodeblur, hprime, kernel_set  # noqa: E402
from gyrorestore.recipe_head import FIELDS  # noqa: E402

PREP, RAW = (Path(os.environ.get(k, v)) for k, v in (("R20_PREP", PREP), ("R20_RAW", RAW)))
CONFIG = "gyrorestore.training.configs.s33.kset:arm_b"
SEEDS = {"pma": "s34-real-pma", "pma_noois": "s34-real-pma-noois"}
OIS = FIELDS.index("log_ois")


def real_geometry(t_ns, raw, frame_ns, axes, k) -> hprime.Geometry:
    """A real frame's Geometry: the raw gyro stream (t_ns, N×3 IMU frame) in the camera frame
    c = A·raw, times from the first exposure sample, no synthetic error (t_d = bias = dr = 0,
    OIS gain 1, no pivot/focal error, no white or supplement noise), crop box (0, 0)."""
    f64 = lambda v: torch.as_tensor(np.asarray(v, np.float64))  # noqa: E731
    origin = int(frame_ns[0])
    zeros = torch.zeros(11, 3, dtype=torch.float64)
    return hprime.Geometry(
        times=f64((np.asarray(t_ns, np.int64) - origin) * 1e-9),
        rates=f64(np.asarray(raw, np.float64) @ np.asarray(axes, np.float64).T),
        frame=f64((np.asarray(frame_ns, np.int64) - origin) * 1e-9), white=zeros, noise=zeros,
        t_d=f64(0.0), bias=f64([0.0] * 3), ois=f64(1.0), pivot=f64([0.0] * 2), focal=f64(1.0),
        dr=f64([0.0] * 3), k=f64(k), box=(0, 0), count=81,
    )  # fmt: skip


def extent(g: hprime.Geometry, field: torch.Tensor, shape) -> dict:
    """Mean motion path length over the exposure (px): the kernel set (zero correction, cells
    inside t ∈ [0, 1]) and b6_field (sum of its 8 increments' norms)."""
    h, t, _ = kernel_set.trajectory(g, torch.zeros(10), torch.tensor(1.0))
    d = kernel_set.cell_sets(h, shape)  # N × J × 2
    inside = (t >= 0) & (t <= 1)
    path = (d[:, inside][:, 1:] - d[:, inside][:, :-1]).norm(dim=-1).sum(1).mean()
    b6 = field.view(8, 2, *field.shape[-2:]).norm(dim=1).sum(0).mean()
    return {"kernel_set_px": float(path), "b6_field_px": float(b6), "ratio": float(path / b6)}


@contextmanager
def no_ois(model):
    """RecipeNet emits log_ois = 0 inside the block (019 §34 step 2 arm ii). The add-on's hooks
    hold the module itself, so variants toggle the one model rather than copy it."""
    orig = model.recipe.with_scale

    def with_scale(*a):
        r, s = orig(*a)
        r = r.clone()
        r[:, OIS] = 0.0
        return r, s

    model.recipe.with_scale = with_scale
    try:
        yield model
    finally:
        del model.recipe.with_scale  # back to the class method


@contextmanager
def zeroed(model):
    """The add-on's Δ last layer and KAM convolutions at zero inside the block, restored after."""
    params = [model.restorer.delta[-1].weight, model.restorer.delta[-1].bias]
    params += [p for kam in model.restorer.kams for p in (kam.conv.weight, kam.conv.bias)]
    saved = [q.detach().clone() for q in params]
    with torch.no_grad():
        for q in params:
            q.zero_()
    try:
        yield model
    finally:
        with torch.no_grad():
            for q, v in zip(params, saved, strict=True):
                q.copy_(v)


def addon_sha(model) -> str:
    """sha256 of the add-on's Δ last layer and KAM convolutions (auditor F2: zeroed() must not
    leak into the readings)."""
    h = hashlib.sha256()
    params = [model.restorer.delta[-1].weight, model.restorer.delta[-1].bias]
    params += [p for kam in model.restorer.kams for p in (kam.conv.weight, kam.conv.bias)]
    for q in params:
        h.update(q.detach().cpu().numpy().tobytes())
    return h.hexdigest()


def write_keys(out: Path, keys: dict) -> None:
    """Both blind keys, rewritten after every scene (auditor F1: a timeout keeps the gallery)."""
    for a, key in keys.items():
        (out / f"blind_key_{a}.json").write_bytes(json.dumps(key, sort_keys=True).encode())


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", required=True)
    p.add_argument("--gdn", required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--device", default="cpu")
    p.add_argument("--limit", type=int, default=0)
    args = p.parse_args()
    dev = torch.device(args.device)
    (args.out / "strips").mkdir(parents=True, exist_ok=True)
    model = model_from(CONFIG, args.ckpt, args.gdn, dev)
    arms = {"pma": nullcontext, "pma_noois": no_ois}
    sha_before = addon_sha(model)
    print("ADDON_SHA_BEFORE", sha_before, flush=True)
    gdn = gyrodeblur.load_network(args.gdn, device=args.device)
    dru, nr = drunet_on(dev), nr_metrics(dev)
    k = np.asarray(K_S22, np.float64).copy()
    k[:2] /= 4  # the 4000 × 3040 calibration → the 1000 × 760 frame (r_t1.raw_operator)
    scenes = json.loads(SPLITS.read_text())["monitor"]
    scenes = scenes[: args.limit] if args.limit else scenes
    rngs = {a: random.Random(s) for a, s in SEEDS.items()}
    keys = {a: {} for a in arms}
    with open(args.out / "rows.jsonl", "w") as fh:
        for n, scene in enumerate(scenes):
            tick = time.perf_counter()
            meta, y = load(PREP, scene, dev)
            rows = [r.split() for r in (RAW / scene / "gyro.txt").read_text().splitlines()
                    if r.strip()]  # fmt: skip
            g = real_geometry([int(r[0]) for r in rows], [[float(v) for v in r[1:4]] for r in rows],
                              meta["times_ns"], AXES, k)  # fmt: skip
            light = tab.light_y(y.permute(1, 2, 0).cpu())
            op = own_operator(meta, AXES, SHAPE, dev)[0]
            with torch.no_grad():
                _, _, maps, sigma_n = s31_chain.frame(y, light, op, dru)
                t = (np.asarray(meta["times_ns"], np.float64) - meta["times_ns"][0]) * 1e-9
                gyro = tab.resample(t, np.asarray(meta["raw_rates"]) @ np.asarray(AXES).T)
                gyro = torch.as_tensor(gyro)[None].to(dev)
                field = b6_field(meta, dev)
                args_m = (y[None], field[None], [g], maps.to(dev), sigma_n.to(dev), gyro)
                xs = {"b6": gyrodeblur.predict(gdn, y, field)}
                row = {"scene": scene, "extent": extent(g, field.cpu(), tuple(y.shape[-2:]))}
                if n == 0:
                    with zeroed(model):
                        z = model(*args_m)["x_hat"][0]
                    row["zero_ok"] = bool(torch.equal(z, xs["b6"]))
                for a, variant in arms.items():
                    with variant(model):
                        out = model(*args_m)
                    xs[a] = out["x_hat"][0]
                    row[f"{a}_recipe"] = out["recipe"][0].cpu().tolist()
            pix = {"blurry": encode(y)} | {a: encode(x) for a, x in xs.items()}
            for a, im in pix.items():
                Image.fromarray(im).save(args.out / f"{scene}_{a}.png")
                if a != "blurry" and nr:
                    tt = torch.from_numpy(im).permute(2, 0, 1)[None].float().div(255).to(dev)
                    with torch.no_grad():
                        row[a] = {m: float(f(tt)) for m, f in nr.items()}
            for a in arms:
                diff = np.abs(pix["b6"].astype(np.int16) - pix[a].astype(np.int16))
                same = float(diff.mean()) < 1.0
                row[f"{a}_diff_mean_255"] = float(diff.mean())
                row[f"{a}_diff_max_255"] = int(diff.max())
                order = ["b6", a]
                rngs[a].shuffle(order)
                keys[a][scene] = {"order": order, "no_visible_change": same}
                strip = np.concatenate([pix["blurry"]] + [pix[o] for o in order], 1)
                Image.fromarray(strip).save(args.out / "strips" / f"{a}_{scene}.png")
            row["seconds"] = time.perf_counter() - tick
            fh.write(json.dumps(row) + "\n")
            fh.flush()
            write_keys(args.out, keys)
            print("SCENE", scene, f"{row['seconds']:.0f}s", "extent_ratio",
                  round(row["extent"]["ratio"], 3), "zero_ok", row.get("zero_ok"),
                  flush=True)  # fmt: skip
    sha_after = addon_sha(model)
    print("ADDON_SHA_AFTER", sha_after, flush=True)
    assert sha_after == sha_before, "the zeroed block leaked into the add-on's weights"
    for a, key in keys.items():
        blob = json.dumps(key, sort_keys=True).encode()
        print("BLIND_KEY_SHA256", a, hashlib.sha256(blob).hexdigest(), flush=True)
        same = sum(v["no_visible_change"] for v in key.values())
        print("NO_VISIBLE_CHANGE", a, same, "of", len(key), flush=True)
    print("REAL_PMA_DONE", flush=True)


if __name__ == "__main__":
    sys.exit(main())
