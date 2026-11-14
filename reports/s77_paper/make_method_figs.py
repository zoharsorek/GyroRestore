"""TikZ data for the operator and restorer sections (TRAIN data only, CPU, illustrative).

operator_traj.tex: per-pixel blur trajectories on a 5x3 grid over the full 1280x720 frame, for one
    TRAIN frame (a) as built (spatially varying) and (b) with the centre trajectory copied
    everywhere (spatially invariant). Frame rule: among every 25th TRAIN case, the one with the
    largest corner-vs-centre trajectory difference whose centre path is <= 40 px (visibility).
operator_kernels.tex: the exact kernel (row of H) at the centre and two corners of that frame.
schedule.tex: sigma_k and rho_k of the 8-stage schedule at sigma = 0.005 and 0.03.
filter.tex: the data step's per-frequency data share |H|^2 / (|H|^2 + rho_k), 1-D 15-px box blur
    (spatially invariant intuition only) at stages 1, 4 and 8, sigma = 0.005.
    .venv/bin/python reports/s77_paper/make_method_figs.py
"""

import json
import sys
from pathlib import Path

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "examples"))
from s77_e1 import SSD_ROOT, geometry, split_stream  # noqa: E402

from gyrorestore import hprime  # noqa: E402
from gyrorestore.operator import MotionBlur  # noqa: E402
from gyrorestore.pnp import schedule  # noqa: E402

OUT = Path(__file__).parent
H, W = 720, 1280
GRID = [(x, y) for y in (60, 360, 660) for x in (60, 350, 640, 930, 1220)]
SCALE = 6.0 / W  # frame drawn 6 cm wide


def paths(h, pts):
    p = torch.tensor([[x, y, 1.0] for x, y in pts], dtype=h.dtype).T
    q = h @ p
    return (q[:, :2] / q[:, 2:]).permute(2, 0, 1).numpy()  # points x poses x 2


def pick(stream, n):
    best = None
    for case in range(1, n + 1, 25):
        h, _ = hprime.poses(geometry(case, (0, 0), stream))
        t = paths(h, [(640, 360), (60, 60), (1220, 60), (60, 660), (1220, 660)])
        rel = t - t[:, :1]  # displacement from the pose-0 position
        centre = np.linalg.norm(np.diff(rel[0], axis=0), axis=1).sum()
        spread = max(np.abs(rel[k] - rel[0]).max() for k in range(1, 5))
        if centre <= 40 and (best is None or spread > best[0]):
            best = (spread, case, centre)
    return best


def traj_tex(h, mag):
    t = paths(h, GRID)
    lines = []
    for panel, dx in (("varying", 0.0), ("invariant", 6.6)):
        lines.append(f"\\draw[gray] ({dx},0) rectangle ({dx + W * SCALE:.3f},{H * SCALE:.3f});")
        for k, (x, y) in enumerate(GRID):
            rel = t[k] - t[k].mean(0) if panel == "varying" else t[7] - t[7].mean(0)
            pts = [(x + mag * u, y + mag * v) for u, v in rel[::4]]
            c = " -- ".join(f"({dx + px * SCALE:.3f},{(H - py) * SCALE:.3f})" for px, py in pts)
            lines.append(f"\\draw[line width=0.6pt] {c};")
            lines.append(f"\\fill ({dx + x * SCALE:.3f},{(H - y) * SCALE:.3f}) circle (0.6pt);")
    return "\n".join(lines) + "\n"


def kernel_tex(h, w):
    op = MotionBlur(h.float(), w.float(), (H, W), mask=torch.ones(H, W, dtype=torch.bool))
    out, size = [], 0.045
    for j, (x, y) in enumerate([(60, 60), (640, 360), (1220, 660)]):
        e = torch.zeros(1, H, W)
        e[0, y, x] = 1
        k = op.adjoint(e)[0].numpy()  # row (y, x) of H as an image over the sharp frame
        ys, xs = np.nonzero(k > 0)
        cy, cx = (ys.min() + ys.max()) // 2, (xs.min() + xs.max()) // 2
        win = k[cy - 20 : cy + 21, cx - 20 : cx + 21] / k.max()
        x0 = j * 2.2
        out.append(f"\\draw[gray!40] ({x0},0) rectangle ({x0 + 41 * size:.3f},{41 * size:.3f});")
        for r, c in zip(*np.nonzero(win > 0.02), strict=True):
            g = int(100 * min(1.0, win[r, c] * 1.5))
            out.append(f"\\fill[black!{g}] ({x0 + c * size:.3f},{(40 - r) * size:.3f}) "
                       f"rectangle +({size},{size});")  # fmt: skip
        out.append(f"\\node[below] at ({x0 + 20.5 * size:.3f},0) {{\\scriptsize $({x},{y})$}};")
    return "\n".join(out) + "\n"


def schedule_tex():
    out = []
    for sigma, style in ((0.005, "solid"), (0.03, "dashed")):
        rhos, levels = schedule(sigma)
        s = " -- ".join(f"({k},{np.log10(v * 255):.4f})" for k, v in enumerate(levels, 1))
        r = " -- ".join(f"({k},{np.log10(v):.4f})" for k, v in enumerate(rhos, 1))
        out.append(f"\\draw[{style}, thick] {s};")
        out.append(f"\\draw[{style}, thick, gray] {r};")
    return "\n".join(out) + "\n", {
        str(s): dict(sigma_255=(schedule(s)[1] * 255).round(2).tolist(),
                     rho=[float(f"{v:.3g}") for v in schedule(s)[0]])
        for s in (0.005, 0.03)}  # fmt: skip


def filter_tex():
    f = np.linspace(0.002, 0.5, 400)
    h2 = (np.sin(np.pi * 15 * f) / (15 * np.sin(np.pi * f))) ** 2
    curve = " -- ".join(f"({a * 10:.3f},{b * 3:.3f})" for a, b in zip(f, h2, strict=True))
    out = [f"\\draw[gray] {curve};"]
    rhos, _ = schedule(0.005)
    for k, style in ((0, "dotted"), (3, "dashed"), (7, "solid")):
        share = h2 / (h2 + rhos[k])
        pts = " -- ".join(
            f"({a * 10:.3f},{b * 3:.3f})" for a, b in zip(f[::2], share[::2], strict=True)
        )
        out.append(f"\\draw[{style}, thick] {pts};")
    return "\n".join(out) + "\n"


def main():
    stream = split_stream(SSD_ROOT, "train")
    spread, case, centre = pick(stream, len(stream[0]))
    h, w = hprime.poses(geometry(case, (0, 0), stream))
    t = paths(h, GRID)
    rel = t - t.mean(1, keepdims=True)
    mag = 120 / (np.abs(rel).max() * 2)  # largest drawn trajectory ~ 120 frame px
    (OUT / "operator_traj.tex").write_text(traj_tex(h, mag))
    (OUT / "operator_kernels.tex").write_text(kernel_tex(h, w))
    tex, sched = schedule_tex()
    (OUT / "schedule.tex").write_text(tex)
    (OUT / "filter.tex").write_text(filter_tex())
    lengths = np.linalg.norm(np.diff(t, axis=1), axis=2).sum(1)
    dev = np.abs(rel - rel[7]).max((1, 2))
    info = dict(case=int(case), split="train", magnification=round(float(mag), 2),
                centre_path_px=round(float(centre), 2), corner_spread_px=round(float(spread), 2),
                grid_path_px=lengths.round(2).tolist(),
                grid_max_dev_from_centre_px=dev.round(2).tolist(), schedule=sched)  # fmt: skip
    (OUT / "method_figs.json").write_text(json.dumps(info, indent=1))
    print(json.dumps(info))


if __name__ == "__main__":
    main()
