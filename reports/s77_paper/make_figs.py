"""Report figures from EXISTING outputs only (no re-restoration).

ladder.png: one §76b dev crop (GDN-seen S-train) at three observation types, columns y / ours
(current8) / GyroDeblurNet / sharp. The crop is the one with the median R0 PSNR gap
(current8 − GDN, §68 central-192 scope, display encoding); the window is the 160² with the most
sharp-image edge energy inside the support (§76b viewer rule).
stest.png: the 3 sealed S-test examples re-restored by examples/s77_figs.py examples (median rule,
PSNR checked against the E1 rows), central 192² (the scored region): y / ours / GDN / sharp.
real.png: R20 scenes 002 and 028 (§70 outputs): input / GyroDeblurNet / ours, §70 max-gradient crop.
    .venv/bin/python reports/s77_paper/make_figs.py
"""

import json
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "examples"))
from s68_controls import masks  # noqa: E402

from gyrorestore.operator import MotionBlur  # noqa: E402

S76B = Path("/Volumes/PortableSSD/Zohar Research/benchmarks/s76b")
R20 = REPO.parent / "artifacts/real-development-stages-v1"
OUT = Path(__file__).parent
WIN, SHAPE, GAP = 160, (384, 384), 4
STEST = Path("/Volumes/PortableSSD/Zohar Research/benchmarks/s77-paper/examples")
CONDS = (("none", "y = Hx"), ("pg", "Hx + camera noise"), ("std", "dataset y (x4)"))
STD_GAIN = 4
RUNGS = (("R0", "y = Hx"), ("R1", "frame-avg. + objects"), ("R3", "+ sat., RAW noise"))


def enc(img):
    return ((img.float().clamp(0, 1) ** (1 / 2.2)) * 255).floor() / 255


def psnr(a, b, m):
    return float(-10 * torch.log10(((enc(a) - enc(b)) ** 2)[:, m].mean()))


def window(x, sup):
    g = (x[:, 1:, 1:] - x[:, :-1, 1:]).abs().sum(0) + (x[:, 1:, 1:] - x[:, 1:, :-1]).abs().sum(0)
    best, pos = -1.0, (0, 0)
    for ty in range(0, SHAPE[0] - WIN + 1, 16):
        for tx in range(0, SHAPE[1] - WIN + 1, 16):
            if bool(sup[ty : ty + WIN, tx : tx + WIN].all()):
                e = float(g[ty : ty + WIN - 1, tx : tx + WIN - 1].sum())
                if e > best:
                    best, pos = e, (ty, tx)
    return pos


def tile(img):
    a = (enc(img) * 255).to(torch.uint8).permute(1, 2, 0).numpy()
    return Image.fromarray(a)


def grid(tiles, labels_left, labels_top, size):
    rows, cols = len(tiles), len(tiles[0])
    font = ImageFont.load_default(size=22)
    lw, th = 215, 28
    W, H = lw + cols * (size + GAP), th + rows * (size + GAP)
    canvas = Image.new("RGB", (W, H), "white")
    d = ImageDraw.Draw(canvas)
    for j, t in enumerate(labels_top):
        d.text((lw + j * (size + GAP) + 4, 2), t, fill="black", font=font)
    for i, row in enumerate(tiles):
        d.text((4, th + i * (size + GAP) + size // 2 - 8), labels_left[i], fill="black", font=font)
        for j, im in enumerate(row):
            canvas.paste(im.resize((size, size)), (lw + j * (size + GAP), th + i * (size + GAP)))
    return canvas


def ladder():
    gaps, data = {}, {}
    for case in json.loads((S76B / "summary.json").read_text())["crops"]:
        d = torch.load(S76B / f"{case}.pt", weights_only=True)
        op = MotionBlur(d["h"].float(), d["w"].float(), SHAPE, cache_entries=0)
        x = d["X"].float()
        m = masks(x, op.mask)["score"]
        arms = ("y", "current8", "gdn")
        ps = {r: {a: psnr(d[r][a].float(), x, m) for a in arms} for r, _ in RUNGS}
        gaps[case] = ps["R0"]["current8"] - ps["R0"]["gdn"]
        data[case] = (d, op, ps)
    med = float(np.median(list(gaps.values())))
    case = min(gaps, key=lambda k: (abs(gaps[k] - med), k))
    d, op, ps = data[case]
    ty, tx = window(d["X"].float(), op.mask)

    def cut(im):
        return tile(im.float()[:, ty : ty + WIN, tx : tx + WIN])

    rows = [[cut(d[r][a]) for a in ("y", "current8", "gdn")] + [cut(d["X"])] for r, _ in RUNGS]
    left = [lab for _, lab in RUNGS]
    top = ["observed y", "ours", "GyroDeblurNet", "sharp x"]
    grid(rows, left, top, WIN).save(OUT / "ladder.png")
    info = dict(case=case, window=[ty, tx], median_r0_gap=med, psnr=ps,
                rule="median R0 gap (current8 - gdn), display, central-192 scope")  # fmt: skip
    (OUT / "ladder.json").write_text(json.dumps(info, indent=1))
    print(json.dumps(info))


def real():
    rows, size = [], 192
    for scene in ("002", "028"):
        strip = Image.open(R20 / scene / "crop_max_grad_b6.png").convert("RGB")
        w = strip.width // 5  # input, gdn_cached, old_eight, one_tight, eight_tight
        top = strip.height - w
        rows.append([strip.crop((k * w, top, (k + 1) * w, strip.height)) for k in (0, 1, 4)])
    grid(rows, ["R20 scene 002", "R20 scene 028"], ["input", "GyroDeblurNet", "ours"], size).save(
        OUT / "real.png"
    )


def stest():
    info = json.loads((STEST / "examples.json").read_text())
    c0, c1 = 96, 288
    rows = []
    for cond, _ in CONDS:
        case = info[cond]["id"]
        row = [Image.open(STEST / f"{case}_{cond}_{k}.png").crop((c0, c0, c1, c1))
               for k in ("y", "ours", "gdn", "gt")]  # fmt: skip
        if cond == "std":  # dark night scene: same display gain on all 4 tiles, for viewing only
            row = [im.point(lambda v: min(255, v * STD_GAIN)) for im in row]
        rows.append(row)
    left = [f"{lab}\nid {info[c]['id']}" for c, lab in CONDS]
    top = ["observed y", "ours", "GyroDeblurNet", "sharp x"]
    grid(rows, left, top, 192).save(OUT / "stest.png")


if __name__ == "__main__":
    stest()
    real()
