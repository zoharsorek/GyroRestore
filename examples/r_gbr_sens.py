#!/usr/bin/env python3
"""Gate R-paper, part 2 (002 Amendment 9): what moves B6's GyroBlur-Real-S TopIQ toward 0.548?

PROTOCOL: 002 Amendment 9, committed before any output of this script. B6 and B0 only; nothing
of ours is run, scored or selected. A8 left TopIQ unexplained (max 0.324 vs the paper's 0.548)
while NIQE matched (raw path, MATLAB NIQE 4.57). The paper (Table 1) names TopIQ trained on
KonIQ-10k; the supplement says the DNGs were demosaiced with rawpy postprocess(); the library,
its version and the scoring resolution are not stated.

  Inputs    all 99 scenes, decoded on the VM from blurry.dng (SHA-checked against the SSD copy),
            then B6's geometry (rot90 k=3, crop 4000 x 3040, cv2 Lanczos to 760 x 1000):
              raw8    the released call: camera WB, raw colour space, gamma 1, 8-bit (= A6/A8;
                      must equal the A6 prep PNG bit for bit, else RAW8_MISMATCH and stop)
              srgb8   the same, but output_color sRGB (the camera matrix applied)
              srgb16  srgb8 at 16 bits (output_bps=16), resized in float32, /65535
  B6        official checkpoint, field b6_field (A6 port); B0 = the input. Every output is saved
            as test.py saves it ((clip ** (1/2.2)) x 255, truncated) and kept.
  Metrics   pyiqa niqe, niqe_matlab, topiq_nr (KonIQ, the paper's); topiq_nr-flive and
            topiq_nr-spaq recorded as information only. Versions 0.1.16 (A8's), 0.1.13
            (Oct 2024, the last before CVPR 2025 submission) and 0.1.10 (Jan 2024), each in its
            own venv on the saved PNGs. A version or metric that fails to load is recorded,
            never replaced.
  Gate      as A8: reproduced if some (variant, version) gives B6 mean |NIQE - 4.47| <= 0.30
            (either implementation) AND |topiq_nr - 0.548| <= 0.030. Order: variants raw8,
            srgb8, srgb16; versions 0.1.16, 0.1.13, 0.1.10. The first match is reported as the
            paper's likely convention; otherwise "unresolved discrepancy" stands. Either way the
            per-factor B6 TopIQ means are reported (what each factor moves).

  A9 revision (17 Oct, after the smoke; auditor): the version axis is dead (topiq_nr and niqe
  identical to 3 decimals in 0.1.10/0.1.13/0.1.16 on scenes 001/050/100), so scoring uses 0.1.16
  only. Before any B6 full-resolution run, a model-free resolution test on the BLURRY INPUTS:
  Inputs    20 scenes, random.Random("a9-res").sample(sorted scenes, 20); variants raw8, srgb8,
            srgb-gamma (rawpy defaults: camera WB, sRGB, gamma 2.222/4.5, 8-bit, display-ready);
            each at full resolution (rot90 k=3, crop 4000 x 3040, no resize) and at 760 x 1000.
  Score     linear variants encoded as B6 saves (clip ** (1/2.2), truncated uint8); srgb-gamma
            as decoded. niqe_matlab and topiq_nr (KonIQ), pyiqa 0.1.16, on a Colab CPU VM.
  Go rule   the L4 B6 full-resolution run goes ahead only if, for some variant, full resolution
            raises the mean input topiq_nr by >= 0.10 over 760 x 1000 AND keeps the mean input
            niqe_matlab within 0.30 of its 760 x 1000 value. Otherwise A9 closes: "the paper's
            TopIQ setup is not recoverable from its sources; NIQE reproduces; TopIQ is reported
            head-to-head only under our fixed setup".

    python examples/r_gbr_sens.py inputs --src DNG_ROOT --out ROWS.jsonl --device cpu
    python examples/r_gbr_sens.py gorule ROWS.jsonl
    python examples/r_gbr_sens.py stage --src DNG_ROOT --out STAGED          # VM CPU
    python examples/r_gbr_sens.py run --prep PREP --staged STAGED --gdn CKPT --out IMGS
    python examples/r_gbr_sens.py score --images IMGS --tag 0.1.16 --out ROWS.jsonl
    python examples/r_gbr_sens.py summarise ROWS.jsonl [ROWS.jsonl ...]
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

from gyrorestore.data import listing

VARIANTS = ("raw8", "srgb8", "srgb16")
VERSIONS = ("0.1.16", "0.1.13", "0.1.10")
METRICS = ("niqe", "niqe_matlab", "topiq_nr", "topiq_nr-flive", "topiq_nr-spaq")
PAPER, TOL = {"niqe": 4.47, "topiq_nr": 0.548}, {"niqe": 0.30, "topiq_nr": 0.030}


def geometry(rgb):
    """B6's process_raw_blurry geometry on an HWC array (any dtype; float32 out for floats)."""
    import cv2

    out = np.ascontiguousarray(np.rot90(rgb, k=3))[0:4000, 0:3040, :]
    return cv2.resize(src=out, dsize=(760, 1000), interpolation=cv2.INTER_LANCZOS4)


def decode(path, variant, full=False):
    """HWC float32 in [0, 1] at 760 x 1000 (or full 3040 x 4000) for one variant."""
    import rawpy

    size = (
        (lambda a: np.ascontiguousarray(np.rot90(a, k=3))[0:4000, 0:3040, :]) if full else geometry
    )
    with rawpy.imread(str(path)) as raw:
        if variant == "srgb-gamma":
            return size(raw.postprocess(use_camera_wb=True)).astype(np.float32) / 255
        colour = rawpy.ColorSpace.raw if variant == "raw8" else rawpy.ColorSpace.sRGB
        bps = 16 if variant == "srgb16" else 8
        rgb = raw.postprocess(use_camera_wb=True, output_color=colour, no_auto_scale=False,
                              no_auto_bright=False, gamma=(1, 1), output_bps=bps)  # fmt: skip
    if bps == 8:
        return size(rgb.astype(np.uint8)).astype(np.float32) / 255
    return np.clip(size(rgb.astype(np.float32) / 65535), 0, 1)


INPUT_VARIANTS, GO = ("raw8", "srgb8", "srgb-gamma"), {"topiq_nr": 0.10, "niqe_matlab": 0.30}


def input_scenes(src):
    import random

    return sorted(random.Random("a9-res").sample(sorted(p.name for p in listing(src.iterdir())
                                                        if p.name.isdigit()), 20))  # fmt: skip


def inputs(args):
    import pyiqa
    import torch

    device = torch.device(args.device)
    metrics = {m: pyiqa.create_metric(m, device=device) for m in ("niqe_matlab", "topiq_nr")}
    print("INPUTS", pyiqa.__version__, input_scenes(args.src), flush=True)
    with open(args.out, "w") as out:
        for scene in input_scenes(args.src):
            for variant in INPUT_VARIANTS:
                for res in ("small", "full"):
                    x = decode(args.src / scene / "blurry.dng", variant, full=res == "full")
                    if variant != "srgb-gamma":
                        x = x ** (1 / 2.2)
                    x = np.floor(np.clip(x, 0, 1) * 255) / 255  # B6's truncated uint8 save
                    t = torch.from_numpy(x).permute(2, 0, 1)[None].float().to(device)
                    with torch.no_grad():
                        row = {m: float(f(t)) for m, f in metrics.items()}
                    out.write(
                        json.dumps({"scene": scene, "variant": variant, "res": res} | row) + "\n"
                    )
                    out.flush()
            print("INPUT", scene, flush=True)


def gorule(paths):
    rows = [json.loads(x) for p in paths for x in Path(p).read_text().splitlines()]
    out = {"scenes": len({r["scene"] for r in rows}), "means": {}, "go": []}
    for v in INPUT_VARIANTS:
        m = {res: {k: float(np.mean([r[k] for r in rows if r["variant"] == v and r["res"] == res]))
                   for k in GO} for res in ("small", "full")}  # fmt: skip
        out["means"][v] = m
        if (
            m["full"]["topiq_nr"] - m["small"]["topiq_nr"] >= GO["topiq_nr"]
            and abs(m["full"]["niqe_matlab"] - m["small"]["niqe_matlab"]) <= GO["niqe_matlab"]
        ):
            out["go"].append(v)
    out["verdict"] = "GO full-res B6" if out["go"] else "CLOSE A9"
    return out


def stage(args):
    from PIL import Image

    args.out.mkdir(parents=True, exist_ok=True)
    for folder in sorted(p for p in listing(args.src.iterdir()) if p.name.isdigit()):
        for variant in VARIANTS:
            np.save(
                args.out / f"{folder.name}_{variant}.npy", decode(folder / "blurry.dng", variant)
            )
        mine = np.round(np.load(args.out / f"{folder.name}_raw8.npy") * 255).astype(np.uint8)
        a6 = np.asarray(Image.open(args.prep / f"{folder.name}.png").convert("RGB"))
        if not np.array_equal(mine, a6):
            print(
                "RAW8_MISMATCH", folder.name, int(np.abs(mine.astype(int) - a6).max()), flush=True
            )
            raise SystemExit(1)
        print("STAGED", folder.name, flush=True)


def run(args):
    import torch
    from PIL import Image

    sys.path.insert(0, str(Path(__file__).parent))
    from r_gyroblur_real import b6_field, encode

    from gyrorestore import gyrodeblur

    device = torch.device(args.device)
    gdn = gyrodeblur.load_network(args.gdn, device=args.device)
    args.out.mkdir(parents=True, exist_ok=True)
    for meta_path in sorted(listing(args.prep.glob("*.json"))):
        scene = meta_path.stem
        field = b6_field(json.loads(meta_path.read_text()), device)
        for variant in VARIANTS:
            y = torch.from_numpy(np.load(args.staged / f"{scene}_{variant}.npy")).permute(2, 0, 1)
            y = y.float().to(device)
            for arm, image in (("b0", y), ("b6", gyrodeblur.predict(gdn, y, field))):
                Image.fromarray(encode(image)).save(args.out / f"{scene}_{variant}_{arm}.png")
        print("RAN", scene, flush=True)


def score(args):
    import pyiqa
    import torch
    from PIL import Image

    device = torch.device(args.device)
    metrics, failed = {}, {}
    for m in METRICS:
        try:
            metrics[m] = pyiqa.create_metric(m, device=device)
        except Exception as error:  # noqa: BLE001 - recorded, not replaced
            failed[m] = repr(error)[:300]
    loaded = json.dumps({"loaded": list(metrics), "failed": failed})
    print("METRICS", args.tag, pyiqa.__version__, loaded, flush=True)
    with open(args.out, "w") as out:
        for path in sorted(listing(args.images.glob("*.png"))):
            scene, variant, arm = path.stem.split("_")
            rgb = np.asarray(Image.open(path).convert("RGB"))
            t = torch.from_numpy(rgb).permute(2, 0, 1)[None].float().div(255).to(device)
            with torch.no_grad():
                row = {m: float(f(t)) for m, f in metrics.items()}
            out.write(json.dumps({"version": args.tag, "scene": scene, "variant": variant,
                                  "arm": arm} | row) + "\n")  # fmt: skip
    print("SCORED", args.tag, flush=True)


def summarise(paths):
    rows = [json.loads(x) for p in paths for x in Path(p).read_text().splitlines()]
    means = {}
    for r in rows:
        key = f"{r['version']}/{r['variant']}/{r['arm']}"
        for m in METRICS:
            if m in r:
                means.setdefault(key, {}).setdefault(m, []).append(r[m])
    out = {"scenes": {k: len(v["niqe"]) for k, v in means.items() if "niqe" in v}}
    out["means"] = {k: {m: float(np.mean(v)) for m, v in d.items()} for k, d in means.items()}
    gate = None
    for variant in VARIANTS:
        for version in VERSIONS:
            b6 = out["means"].get(f"{version}/{variant}/b6", {})
            niqe_ok = any(abs(b6[n] - PAPER["niqe"]) <= TOL["niqe"]
                          for n in ("niqe", "niqe_matlab") if n in b6)  # fmt: skip
            topiq_ok = (
                "topiq_nr" in b6 and abs(b6["topiq_nr"] - PAPER["topiq_nr"]) <= TOL["topiq_nr"]
            )
            if gate is None and niqe_ok and topiq_ok:
                gate = {"variant": variant, "version": version}
    out["gate"] = gate or "unresolved discrepancy"
    return out


def demo():
    rows = [{"version": "0.1.16", "scene": "001", "variant": "raw8", "arm": "b6",
             "niqe": 6.9, "niqe_matlab": 4.57, "topiq_nr": 0.324},
            {"version": "0.1.13", "scene": "001", "variant": "srgb8", "arm": "b6",
             "niqe": 6.0, "niqe_matlab": 4.40, "topiq_nr": 0.540}]  # fmt: skip
    tmp = Path("/tmp/r_gbr_sens_demo.jsonl")
    tmp.write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    s = summarise([tmp])
    assert s["gate"] == {"variant": "srgb8", "version": "0.1.13"}, s["gate"]
    tmp.write_text(json.dumps(rows[0]) + "\n")
    assert summarise([tmp])["gate"] == "unresolved discrepancy"
    base = [{"scene": "s", "variant": v, "res": r, "topiq_nr": 0.2, "niqe_matlab": 6.6}
            for v in INPUT_VARIANTS for r in ("small", "full")]  # fmt: skip
    tmp.write_text("\n".join(json.dumps(r) for r in base) + "\n")
    assert gorule([tmp])["verdict"] == "CLOSE A9"
    base[1] |= {"topiq_nr": 0.31, "niqe_matlab": 6.8}  # raw8 full: +0.11 TopIQ, NIQE +0.2
    tmp.write_text("\n".join(json.dumps(r) for r in base) + "\n")
    assert gorule([tmp])["go"] == ["raw8"]
    base[1]["niqe_matlab"] = 7.0  # NIQE drifts 0.4: no go
    tmp.write_text("\n".join(json.dumps(r) for r in base) + "\n")
    assert gorule([tmp])["verdict"] == "CLOSE A9"
    a = np.arange(4000 * 3040 * 3 // 3 * 3, dtype=np.float32).reshape(3040, 4000, 3) % 7 / 7
    assert geometry(a).shape == (1000, 760, 3) and geometry(a).dtype == np.float32


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "mode", choices=("stage", "run", "score", "summarise", "demo", "inputs", "gorule")
    )
    parser.add_argument("paths", nargs="*")
    parser.add_argument("--src", type=Path)
    parser.add_argument("--prep", type=Path)
    parser.add_argument("--staged", type=Path)
    parser.add_argument("--gdn")
    parser.add_argument("--images", type=Path)
    parser.add_argument("--tag")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    if args.mode in ("summarise", "gorule"):
        print(
            json.dumps({"summarise": summarise, "gorule": gorule}[args.mode](args.paths), indent=1)
        )
    else:
        {"stage": stage, "run": run, "score": score, "demo": demo, "inputs": inputs}[args.mode](
            *(() if args.mode == "demo" else (args,)))  # fmt: skip


if __name__ == "__main__":
    main()
