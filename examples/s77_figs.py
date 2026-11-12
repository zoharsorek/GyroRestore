#!/usr/bin/env python3
"""Figures for the §77 summary report (S-test, already spent by E1; CPU, no new claims).

Example ids are chosen by a fixed rule before any image is viewed: per condition (none, pg, std),
the id whose display Δ(ours − GDN fair) is closest to that condition's median over the 640 E1
rows. Each example is re-restored on CPU and its PSNRs are checked against the E1 row (L4).
  forest   claims.json → forest.pdf (Δ per condition, CI, both GDN arms)
  examples rows + data → <id>_<cond>_{gt,y,ours,gdn}.png and examples.json
    python examples/s77_figs.py forest --claims C --out DIR
    python examples/s77_figs.py examples --rows DIR --prep DIR --out DIR
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).parent))
from s77_e1 import SSD_ROOT, C, geometry, load_png, operator, psnr, split_stream  # noqa: E402

CONDS = ("none", "pg", "std")
LEGEND = ("vs exact gyro", "vs noisy gyro (official)")


def forest(args):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    res = json.loads(Path(args.claims).read_text())
    rows = [("none", "y = Hx"), ("g005", "Hx + Gaussian"), ("pg", "Hx + camera noise"),
            ("std", "dataset y")]  # fmt: skip
    fig, ax = plt.subplots(figsize=(4.6, 2.2))
    for i, (key, _label) in enumerate(rows):
        r = res[key]
        for j, (arm, mk) in enumerate((("gdn_exact", "o"), ("gdn_fair", "s"))):
            d = r[f"ours_minus_{arm}_disp"]
            yy = i + (j - 0.5) * 0.22
            ax.errorbar(d["mean"], yy, xerr=[[d["mean"] - d["ci"][0]], [d["ci"][1] - d["mean"]]],
                        fmt=mk, color="k" if j == 0 else "0.5", ms=4, capsize=2, lw=1,
                        label=None if i else LEGEND[j])  # fmt: skip
    ax.axvline(0, color="0.3", lw=0.8, ls="--")
    ax.set_yticks(range(len(rows)), [lab for _, lab in rows])
    ax.invert_yaxis()
    ax.set_xlabel("ours − GyroDeblurNet, display PSNR (dB)")
    ax.legend(loc="lower right", fontsize=7, frameon=False)
    fig.tight_layout()
    fig.savefig(Path(args.out) / "forest.pdf")


def pick(rows):
    """Per condition: the id whose Δ(ours − GDN fair, display) is closest to the median."""
    out = {}
    for cond in CONDS:
        d = {r["id"]: r[cond]["ours"]["disp"] - r[cond]["gdn_fair"]["disp"] for r in rows}
        med = float(np.median(list(d.values())))
        out[cond] = min(d, key=lambda k: (abs(d[k] - med), k))
    return out


def save_png(img, path):
    from PIL import Image

    a = ((img.float().clamp(0, 1) ** (1 / 2.2)) * 255).floor().to(torch.uint8)
    Image.fromarray(a.permute(1, 2, 0).numpy()).save(path)


def examples(args):
    from s68_controls import masks
    from s73_b2 import restore
    from s77_sweep import pg_observe

    from gyrorestore import gyrodeblur, hprime, kernel_set, rsblur
    from gyrorestore.drunet import COLOR_CHECKPOINT_SHA256, load_drunet
    from gyrorestore.operator import MotionBlur

    torch.manual_seed(0)
    rows = [json.loads(line) for p in sorted(Path(args.rows).glob("rows_*.jsonl"))
            for line in p.read_text().splitlines()]  # fmt: skip
    by_id = {r["id"]: r for r in rows}
    chosen = pick(rows)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    root, stream = SSD_ROOT, split_stream(SSD_ROOT, "test")
    boxes = json.loads((Path(args.prep) / "crops.json").read_text())["boxes"]
    dru = load_drunet(Path(args.drunet), expected_sha256=COLOR_CHECKPOINT_SHA256, channels=3,
                      device=torch.device("cpu"))  # fmt: skip
    gdn = gyrodeblur.load_network(Path(args.gdn), device="cpu")
    report = {"rule": "id closest to the median display Δ(ours − GDN fair) per condition"}
    for cond, case in chosen.items():
        top, left = boxes[str(case)]
        x = load_png(root / f"test/sharp/{case:06d}.png")[:, top : top + C, left : left + C]
        op = operator(case, (top, left), stream)
        scope = masks(x, op.mask)["score"]
        if cond == "std":
            full = load_png(root / f"test/avg_blur/{case:06d}.png")
            y = full[:, top : top + C, left : left + C].contiguous()
            field = kernel_set.native_field(geometry(case, (0, 0), stream, exact=False), case, 0,
                                            0, full.shape[1:]).float()  # fmt: skip
            g = gyrodeblur.predict(gdn, full, field)[:, top : top + C, left : left + C]
        else:
            h64, w64 = hprime.poses(geometry(case, (top, left), stream))
            hx = MotionBlur(h64.double(), w64.double(), (C, C), cache_entries=0)
            hx = hx.forward(x.double()).float()
            draw = rsblur.sample(np.random.default_rng(case))
            y = hx if cond == "none" else pg_observe(hx, draw, rsblur.matrices(), case + 1)
            field = kernel_set.native_field(geometry(case, (top, left), stream, exact=False), case,
                                            top, left, C).float()  # fmt: skip
            g = gyrodeblur.predict(gdn, y, field)
        res, _ = restore(y, op, dru, op.mask, "baseline", "box5")
        o = res.image
        got = dict(ours=psnr(o, x, scope, True), gdn_fair=psnr(g, x, scope, True))
        ref = {k: by_id[case][cond][k]["disp"] for k in got}
        report[cond] = dict(id=case, box=[top, left], cpu=got, l4=ref,
                            max_abs_diff=max(abs(got[k] - ref[k]) for k in got))  # fmt: skip
        for name, img in dict(gt=x, y=y, ours=o, gdn=g).items():
            save_png(img, out / f"{case}_{cond}_{name}.png")
        print(cond, json.dumps(report[cond]), flush=True)
    (out / "examples.json").write_text(json.dumps(report, indent=1))


def main():
    a = argparse.ArgumentParser()
    a.add_argument("mode", choices=["forest", "examples"])
    a.add_argument("--out", required=True)
    a.add_argument("--claims")
    a.add_argument("--rows")
    a.add_argument("--prep")
    a.add_argument("--drunet", default="../weights/drunet_color.pth")
    a.add_argument("--gdn", default="../weights/gdn_synth_epoch300.pt")
    args = a.parse_args()
    {"forest": forest, "examples": examples}[args.mode](args)


if __name__ == "__main__":
    sys.exit(main())
