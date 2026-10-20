#!/usr/bin/env python3
"""019 §15 stage 1: cache a FROZEN restorer's outputs on fixed, paired S train crops.

Crops: r1_train.FairSamples on the method path (unshift, light_y), 384^2, seeds
(7_000_000, 0, index) over a fixed permutation (Generator seed 7_000_000) of the 4,917 non-dev
train ids; the same crops for every backbone (paired arms). Shards of `--shard` crops:
  common_NNNN.pt   case, y (fp16), x (uint8), support (bool), h, w (float32), sigma, context
  xk_ARM_NNNN.pt   x_k (fp16), the backbone's output (eval mode, no grad, the training forward)
Each shard is written via .tmp + rename + a <name>.sha256 sidecar, then copied the same way to the
per-arm --persist dir (bounded, size-checked). A shard is done only if its SHA matches the sidecar.
Tags: PACE / GATE_PACE_FAIL (exit 3), SHARD, CACHE_DONE, RESTORED, PAIRING_OK / PAIRING_FAIL.
§16 `--mode refiner` (the x_K-only refiner): 256² crops, tag 8_000_000, one shard kind
  ref_NNNN.pt      case, x_k (fp16), x (uint8), support (bool: the training loss mask)

    python examples/head_cache.py --backbone a --weights s13A.pt --drunet DRUNET --crops 6000 \
        --out DIR [--persist DRIVE_DIR]
"""

import argparse
import hashlib
import json
import random
import subprocess
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).parent))
import u018_pilot as u  # noqa: E402
from r1_train import FairSamples, train_ids  # noqa: E402
from s_fair_eval import stream  # noqa: E402

from gyrorestore.operator import MotionBlur  # noqa: E402

TAG, CROP = 7_000_000, 384
A_SHA = "f2f71cfb64cc5f012091d3d347834b5c44e25ec7ad2daa06d54407e42002d34e"


def backbone(kind, weights, drunet, device):
    """a: the §13 arm A end state (SHA-checked); p: the pretrained DRUNet solver (MLP identity)."""
    model, _ = u.build_model(drunet, "denoiser", 8, 10, torch.device("cpu"))
    if kind == "a":
        if hashlib.sha256(Path(weights).read_bytes()).hexdigest() != A_SHA:
            raise SystemExit("not the §13 arm A checkpoint")
        model.load_state_dict(torch.load(weights, map_location="cpu"))
    return model.eval().requires_grad_(False).to(device)


def restore(model, item, device):
    """The training forward (r1_train), frozen: crop operator, support mask, sigma, context."""
    op = MotionBlur(item["h"].to(device), item["w"].to(device), item["y"].shape[-2:])
    mask = item["support"].to(device)[None].expand(3, -1, -1)
    with torch.no_grad():
        out, _ = model(
            item["y"].to(device), item["sigma"], op, mask, context=item["context"].tolist()
        )
    return out


def crops(root, n, tag=TAG, crop=CROP, subset=None):
    ids = train_ids(root)
    if subset:  # §16 smoke: a seeded fraction of the train images, e.g. (0.2, "s16-smoke")
        ids = sorted(random.Random(subset[1]).sample(ids, round(subset[0] * len(ids))))
    order = torch.randperm(len(ids), generator=torch.Generator().manual_seed(tag)).tolist()
    starts, st = stream(root)
    # one crop per image per pass: more crops than images need further passes (epoch e draws fresh
    # seeds (tag, e, index)); pass 0 is unchanged
    passes = -(-n // len(ids))
    sets = [FairSamples(root, ids, starts, st, e, crop, tag, "unshift", "y") for e in range(passes)]
    data = torch.utils.data.ConcatDataset([torch.utils.data.Subset(d, order) for d in sets])
    return data, [ids[i] for i in order] * passes


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def valid(path):
    """A shard counts only if it exists AND matches its <name>.sha256 sidecar (written last)."""
    path, side = Path(path), Path(f"{path}.sha256")
    return path.exists() and side.exists() and side.read_text().strip() == sha(path)


def write(rows, path):
    """torch.save to .tmp, rename, then the sidecar: a crash leaves no valid-looking shard."""
    torch.save(rows, f"{path}.tmp")
    Path(f"{path}.tmp").replace(path)
    Path(f"{path}.sha256").write_text(sha(path))


def copy(src, dst, seconds=600):
    """Bounded copy to dst.tmp, size check, rename, sidecar. False (dst left invalid) on failure."""
    tmp = Path(f"{dst}.tmp")
    try:  # a hung Drive copy must not stall the run
        subprocess.run(["cp", str(src), str(tmp)], timeout=seconds, check=False)
    except subprocess.TimeoutExpired:
        print("PERSIST_TIMEOUT", Path(src).name, flush=True)
        return False
    if not tmp.exists() or tmp.stat().st_size != Path(src).stat().st_size:
        return False
    tmp.replace(dst)
    Path(f"{dst}.sha256").write_text(Path(f"{src}.sha256").read_text())
    return valid(dst)


def persist(path, target):
    if target is not None and not valid(target / path.name):
        target.mkdir(parents=True, exist_ok=True)
        copy(path, target / path.name)


def restore_shards(persist_dir, out):
    """Copy every valid persisted shard into the local cache (SHA-verified); corrupt or missing
    shards are not copied, so the cache run regenerates them. Returns the names restored."""
    out.mkdir(parents=True, exist_ok=True)
    restored = []
    for path in sorted(Path(persist_dir).glob("*.pt")):
        if valid(path) and (valid(out / path.name) or copy(path, out / path.name)):
            restored.append(path.name)
    print("RESTORED", len(restored), flush=True)
    return restored


def verify_pairing(dir_a, dir_p):
    """The common_* shards of the two arms are the same crops: identical names and SHAs."""

    def side(folder):
        return {f.name: f.read_text().strip() for f in Path(folder).glob("common_*.pt.sha256")}

    a, p = side(dir_a), side(dir_p)
    ok = bool(a) and a == p
    print(
        "PAIRING_OK" if ok else "PAIRING_FAIL", json.dumps({"a": len(a), "p": len(p)}), flush=True
    )
    return ok


def run(args, data, cases, model, device):
    """The cache loop. Exit code 3 after the pace gate fails (finished shards are persisted)."""
    common, xk, index, shard, computed, tick = [], [], 0, 0, 0, None
    loader = torch.utils.data.DataLoader(
        data, batch_size=1, num_workers=args.workers, collate_fn=u.collate,
        worker_init_fn=u._one_thread if args.workers else None,
    )  # fmt: skip
    for position, (item,) in enumerate(loader):
        if index >= args.crops:
            break
        if item is None:  # the motion left every crop position: skipped, as in training
            continue
        refiner = getattr(args, "mode", "head") == "refiner"
        names = (
            (f"ref_{shard:04d}.pt",)
            if refiner
            else (f"common_{shard:04d}.pt", f"xk_{args.backbone}_{shard:04d}.pt")
        )
        if not all(valid(args.out / n) for n in names):  # finished shards are skipped
            x = (item["x"] * 255).round().to(torch.uint8)
            tick = tick or time.perf_counter()
            x_k = restore(model, item, device).cpu().half()
            if refiner:  # §16: only what the x_K-only refiner and its loss need
                common.append({"case": cases[position], "x_k": x_k, "x": x,
                               "support": item["support"]})  # fmt: skip
            else:
                common.append({
                    "case": cases[position], "y": item["y"].half(), "x": x,
                    "support": item["support"], "h": item["h"], "w": item["w"],
                    "sigma": item["sigma"], "context": item["context"],
                })  # fmt: skip
                xk.append(x_k)
            computed += 1
            if computed == args.pace_after:
                s_crop = (time.perf_counter() - tick) / computed
                pace = {
                    "stage": "cache", "crops_measured": computed, "s_per_crop": s_crop,
                    "projected_h": s_crop * args.crops / 3600, "budget_h": args.budget_hours,
                }  # fmt: skip
                print("PACE", json.dumps(pace), flush=True)
                if pace["projected_h"] > args.budget_hours:
                    print("GATE_PACE_FAIL", json.dumps(pace), flush=True)
                    return 3
        index += 1
        if index % args.shard == 0 or index == args.crops:
            for name, rows in zip(names, (common, xk)[: len(names)], strict=True):
                if rows and not valid(args.out / name):
                    write(rows, args.out / name)
                persist(args.out / name, args.persist)
            print("SHARD", shard, index, flush=True)
            common, xk, shard = [], [], shard + 1
    if common:  # the data ran out before --crops: keep the partial last shard
        names = (f"ref_{shard:04d}.pt",) if refiner else (
            f"common_{shard:04d}.pt", f"xk_{args.backbone}_{shard:04d}.pt")  # fmt: skip
        for name, rows in zip(names, (common, xk)[: len(names)], strict=True):
            write(rows, args.out / name)
            persist(args.out / name, args.persist)
        print("SHARD", shard, index, flush=True)
    print("CACHE_DONE", index, flush=True)
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--backbone", choices=("a", "p"))
    parser.add_argument("--weights")
    parser.add_argument("--drunet")
    parser.add_argument("--root", type=Path, default=Path("data/GyroBlur-Synth"))
    parser.add_argument("--crops", type=int, default=6000)
    parser.add_argument("--shard", type=int, default=250)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--persist", type=Path, help="per-arm Drive dir, e.g. probe/s15/cache/a")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--workers", type=int, default=10)
    parser.add_argument("--budget-hours", type=float, default=float("inf"))
    parser.add_argument("--pace-after", type=int, default=100)
    parser.add_argument("--restore", action="store_true", help="only copy valid persisted shards")
    parser.add_argument("--verify-pairing", nargs=2, type=Path, metavar=("DIR_A", "DIR_P"))
    parser.add_argument("--mode", choices=("head", "refiner"), default="head", help="§16: refiner")
    parser.add_argument("--tag", type=int)
    parser.add_argument("--crop", type=int)
    parser.add_argument("--subset", nargs=2, metavar=("FRACTION", "SEED"), help="§16 smoke")
    args = parser.parse_args(argv)
    if args.verify_pairing:
        return 0 if verify_pairing(*args.verify_pairing) else 1
    if args.persist:
        restore_shards(args.persist, args.out)
    if args.restore:
        return 0
    args.out.mkdir(parents=True, exist_ok=True)  # also without --persist (local smoke)
    device = torch.device(args.device)
    model = backbone(args.backbone, args.weights, args.drunet, device)
    refiner = args.mode == "refiner"
    tag = args.tag or (8_000_000 if refiner else TAG)
    subset = (float(args.subset[0]), args.subset[1]) if args.subset else None
    data, cases = crops(args.root, args.crops, tag, args.crop or (256 if refiner else CROP), subset)
    return run(args, data, cases, model, device)


if __name__ == "__main__":
    raise SystemExit(main())
