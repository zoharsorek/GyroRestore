#!/usr/bin/env python3
"""019 §17: frozen-backbone outputs for the MonitorEval callback (built once per backbone).

s   S dev150 on the method path (B6-fair field, unshift, light_y): x_K, sharp uint8, support.
r   the 20 GyroBlur-Real monitor scenes via r_eval (B6's field, gated mode): x_K, y, the
    sampling homographies (h, w) and the support, for the reblur residual.

  python examples/monitor_cache.py s|r --finetuned BACKBONE --drunet D --out FILE [--device cuda]
"""

import argparse
import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).parent))
import r_eval  # noqa: E402
import u018_pilot  # noqa: E402
from recipe_e2e import noise, restorer  # noqa: E402
from s_fair_eval import SHAPE, converted, fair_field, light_y, stream, window  # noqa: E402

from gyrorestore import rsblur  # noqa: E402
from gyrorestore.operator import MotionBlur  # noqa: E402


def s_items(model, device, root, limit, ids=None):
    ids = (ids or json.loads(Path("reports/u018-subset150.json").read_text())["ids"])[:limit]
    starts, st = stream(root)
    mats = rsblur.matrices()
    for case in ids:
        observed, reference, _, _, _ = u018_pilot.dev_case(root, case, starts, st, mats)
        vectors, _, _ = fair_field(case, *window(case, starts, st))
        h, w = converted(vectors, "unshift")
        op = MotionBlur(h.float().to(device), w.float().to(device), SHAPE)
        support = op.mask.cpu().numpy() & ~light_y(observed)
        sigma, context = noise(observed.numpy(), support)
        y = observed.permute(2, 0, 1).float().contiguous().to(device)
        mask = torch.from_numpy(support).to(device)[None].expand(3, -1, -1)
        with torch.no_grad():
            x_k, _ = model(y, sigma, op, mask, context=context)
        yield {"case": case, "x_k": x_k.half().cpu(), "x": reference,
               "support": torch.from_numpy(support)}  # fmt: skip


def smoke_dev(n):
    """§16 smoke (auditor): n seeded dev ids OUTSIDE subset150, which stays clean for §16."""
    import random

    dev = json.loads(Path("reports/s-dev-split.json").read_text())["dev_ids"]
    used = set(json.loads(Path("reports/u018-subset150.json").read_text())["ids"])
    return sorted(random.Random("s16-smoke-dev").sample(sorted(set(dev) - used), n))


def r_items(model, device, data, limit):
    mode = json.loads(r_eval.GATE.read_text())["mode"]
    for scene in json.loads(r_eval.SPLITS.read_text())["monitor"][:limit]:
        meta, y = r_eval.load(data, scene, device)
        h, w = converted(r_eval.field(meta), mode, r_eval.K_R)
        op = MotionBlur(h.float().to(device), w.float().to(device), r_eval.SHAPE)
        x_k, mask = r_eval.restore(model, y, op)
        yield {"scene": scene, "x_k": x_k.half().cpu(), "y": y.cpu(), "h": h.float(),
               "w": w.float(), "support": mask[0].cpu()}  # fmt: skip


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("set", choices=("s", "r"))
    parser.add_argument("--finetuned", required=True)
    parser.add_argument("--drunet", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--root", type=Path, default=Path("data/GyroBlur-Synth"))
    parser.add_argument("--data", type=Path, default=r_eval.DATA)
    parser.add_argument("--limit", type=int, default=None, help="smoke only")
    parser.add_argument("--smoke-dev", type=int, help="§16 smoke: N dev ids outside subset150")
    args = parser.parse_args()
    device = torch.device(args.device)
    model = restorer(args.drunet, args.finetuned, device)
    ids = smoke_dev(args.smoke_dev) if args.smoke_dev else None
    items = (s_items(model, device, args.root, args.limit, ids) if args.set == "s"
             else r_items(model, device, args.data, args.limit))  # fmt: skip
    out = []
    for item in items:
        out.append(item)
        print("CACHED", item.get("case", item.get("scene")), flush=True)
    torch.save(out, args.out)
    print("MONITOR_CACHE", args.set, len(out), flush=True)


if __name__ == "__main__":
    main()
