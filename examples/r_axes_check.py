"""019 §19 step 1(a): do A6's axes diag(1, -1, -1) reproduce B6's documented CMF convention? (input only)

Pixel trajectories of a 5x5 grid under our analytic H (each of the 24 signed permutations) vs the
decoded B6 field (s_fair_eval.converted, unshift), time-normalised, mean-centred, either time order.

    python examples/r_axes_check.py reports/s19/axes_check.json
"""

import json
import sys

sys.path.insert(0, "examples")
import numpy as np
import torch
from r_eval import DATA, K_R, SHAPE, SPLITS, field
from r_gyroblur_real import K_S22, rotations24
from s_fair_eval import converted

from gyrorestore.geometry import exposure_homographies, pose_count

H, W = SHAPE
g = np.stack(np.meshgrid(np.linspace(0, W - 1, 5), np.linspace(0, H - 1, 5)), -1).reshape(-1, 2)
P = np.concatenate([g, np.ones((len(g), 1))], 1)


def traj(
    h,
):  # h: N x 3 x 3 sampling homographies -> N x 25 x 2 pixel positions, resampled to 64 steps
    q = np.einsum("nij,pj->npi", h, P)
    q = q[..., :2] / q[..., 2:]
    s = np.linspace(0, 1, len(q))
    t = np.linspace(0, 1, 64)
    out = np.stack(
        [np.stack([np.interp(t, s, q[:, p, c]) for c in range(2)], -1) for p in range(q.shape[1])],
        1,
    )
    return out - out.mean(0)


def own(meta, axes):
    t = torch.tensor(meta["times_ns"], dtype=torch.float64)
    t = (t - t[0]) * 1e-9
    rates = torch.tensor(meta["raw_rates"], dtype=torch.float64)
    k = torch.tensor(K_S22, dtype=torch.float64).clone()
    k[:2] /= 4
    a = torch.tensor(axes, dtype=torch.float64)
    n = pose_count(t, rates, k, 0.0, float(t[-1]), SHAPE, camera_from_imu=a)
    h, _ = exposure_homographies(t, rates, k, 0.0, float(t[-1]), samples=n, camera_from_imu=a)
    return h.numpy()


cal = json.loads(SPLITS.read_text())["calibration"]
cands = rotations24()
a6 = np.diag([1.0, -1.0, -1.0])
res = {}
for scene in cal:
    meta = json.loads((DATA / f"{scene}.json").read_text())
    b6 = traj(converted(field(meta), "unshift", K_R)[0].numpy())
    ext = np.sqrt((b6**2).sum(-1).mean())
    errs = []
    for c in cands:
        o = traj(own(meta, c))
        e = min(
            np.sqrt(((o - b6) ** 2).sum(-1).mean()), np.sqrt(((o[::-1] - b6) ** 2).sum(-1).mean())
        )
        errs.append(e / ext)
    best = int(np.argmin(errs))
    ia6 = [i for i, c in enumerate(cands) if np.allclose(c, a6)][0]
    res[scene] = {
        "extent_px": float(ext),
        "rel_err_a6": float(errs[ia6]),
        "best": cands[best].astype(int).tolist(),
        "rel_err_best": float(errs[best]),
        "rel_err_second": float(sorted(errs)[1]),
    }
    print(scene, json.dumps(res[scene]), flush=True)
json.dump(res, open(sys.argv[1], "w"), indent=1)
