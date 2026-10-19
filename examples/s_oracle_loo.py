#!/usr/bin/env python3
"""019 §12: consistency of the bounded oracle fits and the leave-one-out constant recipe (rule 443de39).

uv run python examples/s_oracle_loo.py --finetuned R2A_END --drunet DRUNET --device mps
"""

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).parent))
import u018_pilot  # noqa: E402
from recipe_e2e import noise, restorer  # noqa: E402
from s_fair_eval import ROOT, SHAPE, fair_field, stream, window  # noqa: E402
from s_oracle_recipe import KM, apply, bootstrap_low, operator  # noqa: E402
from shift_model_check import fit_shift  # noqa: E402

from gyrorestore import rsblur  # noqa: E402
from gyrorestore.benchmark import gyroblur_metrics  # noqa: E402
from gyrorestore.motion_field import decode, resample  # noqa: E402
from gyrorestore.operator import MotionBlur  # noqa: E402
from gyrorestore.recipe import centre_shift  # noqa: E402

BOUNDED = Path("reports/s-oracle-recipe-bounded.json")


def consistency(vectors):
    signs = np.sign(vectors)
    majority = [float(max((s > 0).mean(), (s < 0).mean())) for s in signs.T]
    units = vectors / np.linalg.norm(vectors, axis=1, keepdims=True)
    return {
        "majority_sign_share": majority,
        "resultant_length": float(np.linalg.norm(units.mean(0))),
    }


def unshift_poses(case, starts, st):
    field = decode(fair_field(case, *window(case, starts, st))[0])
    shift = fit_shift(field.point_homographies, KM)
    return resample(centre_shift(field.point_homographies, -shift), field.pose_count(2.0), KM)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--finetuned", required=True)
    parser.add_argument("--drunet", required=True)
    parser.add_argument("--device", default="mps")
    args = parser.parse_args()
    rows = json.loads(BOUNDED.read_text())["rows"]
    params = np.array([r["params"] for r in rows])
    out = {
        "restorer_sha": hashlib.sha256(Path(args.finetuned).read_bytes()).hexdigest(),
        "consistency": {"dr": consistency(params[:, 4:]), "b": consistency(params[:, 1:4])},
    }
    print("CONSISTENCY", json.dumps(out["consistency"]), flush=True)
    device = torch.device(args.device)
    model = restorer(args.drunet, args.finetuned, device)
    starts, st = stream()
    mats = rsblur.matrices()
    loo = []
    for i, r in enumerate(rows):
        p = np.delete(params, i, 0).mean(0)
        observed, reference, light, _, _ = u018_pilot.dev_case(ROOT, r["case"], starts, st, mats)
        h, w = operator(apply(unshift_poses(r["case"], starts, st), p))
        op = MotionBlur(h.float().to(device), w.float().to(device), SHAPE, cache_entries=0)
        support = op.mask.cpu().numpy() & ~light
        sigma, context = noise(observed.numpy(), support)
        mask = torch.from_numpy(support).to(device)[None].expand(3, -1, -1)
        y = observed.permute(2, 0, 1).float().contiguous().to(device)
        with torch.no_grad():
            restored, _ = model(y, sigma, op, mask, context=context)
        psnr = gyroblur_metrics(restored.cpu(), reference)["psnr_db"]
        loo.append({"case": r["case"], "loo_psnr": psnr, "delta": psnr - r["unshift_psnr"]})
        print("ROW", json.dumps(loo[-1]), flush=True)
    delta = [x["delta"] for x in loo]
    mean, low = float(np.mean(delta)), bootstrap_low(delta)
    rng = np.random.default_rng(0)
    high = float(
        np.percentile([np.mean(rng.choice(delta, len(delta))) for _ in range(10_000)], 97.5)
    )
    if mean >= 0.3 and low > 0:
        reading = "systematic"
    elif mean < 0.1 or low <= 0:
        reading = "per-case noise absorption"
    else:
        reading = "user's call"
    g = params.mean(0)
    out |= {
        "loo": loo,
        "mean_delta": mean,
        "ci95": [low, high],
        "positive": int(sum(d > 0 for d in delta)),
        "reading": reading,
        "global": {
            "t": float(g[0]),
            "b": g[1:4].tolist(),
            "dr_deg": float(np.degrees(np.linalg.norm(g[4:]))),
            "dr_axis": (g[4:] / np.linalg.norm(g[4:])).tolist(),
            "dr": g[4:].tolist(),
        },
    }
    Path("reports/s-oracle-loo.json").write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps({k: v for k, v in out.items() if k != "loo"}, indent=1))


if __name__ == "__main__":
    main()
