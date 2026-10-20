#!/usr/bin/env python3
"""019 §15 stage 1: cache a FROZEN restorer's outputs on fixed, paired S train crops.

Crops: r1_train.FairSamples on the method path (unshift, light_y), 384^2, seeds
(7_000_000, 0, index) over a fixed permutation (Generator seed 7_000_000) of the 4,917 non-dev
train ids; the same crops for every backbone (paired arms). Shards of `--shard` crops:
  common_NNNN.pt   case, y (fp16), x (uint8), support (bool), h, w (float32), sigma, context
  xk_ARM_NNNN.pt   x_k (fp16), the backbone's output (eval mode, no grad, the training forward)
Written locally, then each finished shard is copied to --persist with a bounded copy; resumable.

    python examples/head_cache.py --backbone a --weights s13A.pt --drunet DRUNET --crops 6000 \
        --out DIR [--persist DRIVE_DIR]
"""

import argparse
import hashlib
import subprocess
import sys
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


def crops(root, n):
    ids = train_ids(root)
    order = torch.randperm(len(ids), generator=torch.Generator().manual_seed(TAG)).tolist()
    starts, st = stream(root)
    data = FairSamples(root, ids, starts, st, 0, CROP, TAG, "unshift", "y")
    return torch.utils.data.Subset(data, order), [ids[i] for i in order]


def persist(path, target, seconds=600):
    if target is None:
        return
    target.mkdir(parents=True, exist_ok=True)
    if not (target / path.name).exists():
        try:  # bounded: a hung Drive copy must not stall the cache (the shard stays local)
            subprocess.run(["cp", str(path), str(target / path.name)], timeout=seconds, check=False)
        except subprocess.TimeoutExpired:
            print("PERSIST_TIMEOUT", path.name, flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--backbone", choices=("a", "p"), required=True)
    parser.add_argument("--weights")
    parser.add_argument("--drunet", required=True)
    parser.add_argument("--root", type=Path, default=Path("data/GyroBlur-Synth"))
    parser.add_argument("--crops", type=int, default=6000)
    parser.add_argument("--shard", type=int, default=250)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--persist", type=Path)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--workers", type=int, default=10)
    args = parser.parse_args()
    device = torch.device(args.device)
    args.out.mkdir(parents=True, exist_ok=True)
    model = backbone(args.backbone, args.weights, args.drunet, device)
    data, cases = crops(args.root, args.crops)
    loader = torch.utils.data.DataLoader(
        data, batch_size=1, num_workers=args.workers, collate_fn=u.collate,
        worker_init_fn=u._one_thread if args.workers else None,
    )  # fmt: skip
    common, xk, index, shard = [], [], 0, 0

    def done(name):
        return (args.out / name).exists() or (args.persist and (args.persist / name).exists())

    for position, (item,) in enumerate(loader):
        if index >= args.crops:
            break
        if item is None:  # the motion left every crop position: skipped, as in training
            continue
        name = f"xk_{args.backbone}_{shard:04d}.pt"
        if not done(name):  # resumable: finished shards are skipped (data stays in step)
            common.append({
                "case": cases[position], "y": item["y"].half(),
                "x": (item["x"] * 255).round().to(torch.uint8), "support": item["support"],
                "h": item["h"], "w": item["w"], "sigma": item["sigma"], "context": item["context"],
            })  # fmt: skip
            xk.append(restore(model, item, device).cpu().half())
        index += 1
        if index % args.shard == 0 or index == args.crops:
            for stem, rows in ((f"common_{shard:04d}.pt", common), (name, xk)):
                if rows and not done(stem):
                    torch.save(rows, args.out / stem)
                if (args.out / stem).exists():
                    persist(args.out / stem, args.persist)
            print("SHARD", shard, index, flush=True)
            common, xk, shard = [], [], shard + 1
    print("CACHE_DONE", index, flush=True)


if __name__ == "__main__":
    main()
