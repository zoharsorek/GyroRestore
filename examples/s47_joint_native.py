#!/usr/bin/env python3
"""§47 fixed-schedule RecipeNet + bounded image-conditioned PMA local pilot."""

import argparse
import json
import random
import signal
import time
from pathlib import Path

import numpy as np
import torch
from s36_mps_feasibility import CHAIN, GDN, ROOT, digest, native_prediction
from s37_recipe_isolation import initialized_head, order, save_json, sidecar
from s41_component_ablation import load_samples

from gyrorestore import gyrodeblur, kernel_set
from gyrorestore.native_adapter import NativePMA

CONFIG = {"field_steps": 384, "image_steps": 192, "bound": 1.0, "seed": 0}


def verified(path):
    assert digest(path) == path.with_name(path.name + ".sha256").read_text().split()[0]
    return torch.load(path, map_location="cpu", weights_only=False)


def field(item, pred):
    return kernel_set.native_field(
        item["geometry"], int(item["case"]), *map(int, item["box"]), 384, pred
    )[None]


def coarse_sets(h, size=384, cells=12):
    points = torch.arange(cells, dtype=h.dtype) * (size / cells) + (size / cells - 1) / 2
    yy, xx = torch.meshgrid(points, points, indexing="ij")
    p = torch.stack([xx.flatten(), yy.flatten(), torch.ones(cells * cells, dtype=h.dtype)])
    q = h @ p
    return (q[:, :2] / q[:, 2:] - p[:2]).permute(2, 0, 1)


def predict(head, pma, item):
    pred, _ = head.with_scale(*(item[k][None].to("mps") for k in ("inputs_h", "sigma_n", "gyro")))
    pred = native_prediction(pred)[0]
    f = field(item, pred).to("mps")
    h, t, m = kernel_set.trajectory(item["geometry"], pred, pred.new_tensor(1.0))
    delta = pma(
        coarse_sets(h)[None].float().to("mps"),
        t[None].float().to("mps"),
        m[None].float().to("mps"),
        item["y"][None].to("mps"),
        f,
        (12, 12),
    )
    return f, delta


def image_loss(backbone, item, f):
    f = f.cpu()
    x = backbone(item["y"][None], f, f, 100)
    mask = (item["valid"].bool() & item["tile_ok"][None])[None]
    assert mask.any()
    loss = ((x - item["sharp"][None]).abs() * mask).sum() / (3 * mask.sum())
    return loss, x, mask


@torch.no_grad()
def evaluate(head, pma, backbone, items, split, stage):
    rows = []
    for it in items:
        base = field(it, torch.zeros(10))
        oracle = field(it, native_prediction(it["recipe"]))
        recipe, delta = predict(head, pma, it)
        candidates = {
            "single_image": torch.zeros_like(base),
            "gyro": base,
            "oracle": oracle,
            "recipe": recipe.cpu(),
            "combined": (recipe + delta).cpu(),
        }
        for name, f in candidates.items():
            _, x, mask = image_loss(backbone, it, f)
            mse = (((x.clamp(0, 1) - it["sharp"][None]) ** 2) * mask).sum() / (3 * mask.sum())
            rows.append(
                {
                    "stage": stage,
                    "split": split,
                    "case": int(it["case"]),
                    "arm": name,
                    "psnr": float(-10 * mse.log10()),
                    "field_mae": float((f - oracle).abs().mean()),
                    "delta_abs_mean": float(delta.abs().mean()),
                    "delta_abs_max": float(delta.abs().max()),
                }
            )
    return rows


def summarize(rows):
    results = {}
    for stage in sorted({r["stage"] for r in rows}):
        for split in ("fit", "development"):
            group = [r for r in rows if r["stage"] == stage and r["split"] == split]
            base = {r["case"]: r["psnr"] for r in group if r["arm"] == "gyro"}
            single = {r["case"]: r["psnr"] for r in group if r["arm"] == "single_image"}
            for arm in sorted({r["arm"] for r in group}):
                armrows = [r for r in group if r["arm"] == arm]
                gains = [r["psnr"] - base[r["case"]] for r in armrows]
                results[f"{stage}/{split}/{arm}"] = {
                    "psnr": float(np.mean([r["psnr"] for r in armrows])),
                    "gain_vs_gyro": float(np.mean(gains)),
                    "median_gain": float(np.median(gains)),
                    "improved": sum(g > 0 for g in gains),
                    "gain_vs_zero_field": float(
                        np.mean([r["psnr"] - single[r["case"]] for r in armrows])
                    ),
                    "field_mae": float(np.mean([r["field_mae"] for r in armrows])),
                }
    return results


def balanced_order(items, steps, seed=48):
    """Visit every content once per pass, choosing a cached draw independently."""
    groups = {}
    for i, item in enumerate(items):
        groups.setdefault(int(item["case"]), []).append(i)
    rng = random.Random(seed)
    result = []
    while len(result) < steps:
        cases = list(groups)
        rng.shuffle(cases)
        result.extend(rng.choice(groups[c]) for c in cases)
    return result[:steps]


def expand_training(train, selection):
    from gyrorestore.training.datasets.frames import FramePatches

    ds = FramePatches(
        str(ROOT / "benchmarks/s32-fast/frames"), "train", str(ROOT / "repo-data/GyroBlur-Synth")
    )
    scenes = json.loads(Path("reports/s33/scenes.json").read_text())["scene"]
    excluded = selection["old_dev"] + selection["new_dev"]
    excluded_groups = {scenes[str(c)] for c in excluded}
    excluded_starts = {int(ds.stream[0][c - 1]) for c in excluded}
    manifest = []
    for i in range(len(ds)):
        row = ds.record(i)
        case = int(row["case"])
        if row["perturbation"]["ois"] != 1 or scenes[str(case)] in excluded_groups:
            continue
        if int(ds.stream[0][case - 1]) in excluded_starts:
            continue
        item = ds[i]
        assert not (item["box"] % 2).any()
        train.append(item)
        manifest.append({"case": case, "path": str(ds.paths[i]), "sha256": digest(ds.paths[i])})
        if len(manifest) % 40 == 0:
            print(f"Loaded {len(manifest)} original training records", flush=True)
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--expanded", action="store_true", help="§48: all eligible original records"
    )
    parser.add_argument(
        "--detail", action="store_true", help="§49: encode image detail before pooling"
    )
    args = parser.parse_args()
    config = CONFIG | ({"field_steps": 10000, "image_steps": 458} if args.expanded else {})
    config["detail"] = args.detail
    args.out.mkdir(parents=True, exist_ok=False)

    def timeout(*_):
        raise TimeoutError("Local joint run 60-minute cap")

    signal.signal(signal.SIGALRM, timeout)
    signal.alarm(3600)
    tick = time.perf_counter()
    torch.set_num_threads(4)
    torch.manual_seed(config["seed"])
    assert torch.backends.mps.is_available()
    base = ROOT / "benchmarks"
    source = base / "s45-broader-pilot-canonical"
    selection = json.loads((source / "selection.json").read_text())
    old = load_samples(base / "s40-multi-corruption")
    train = old["multi"]
    dev = []
    for case in selection["added"]:
        train.extend(verified(source / f"case-{case}.pt"))
    for case in selection["new_dev"]:
        dev.extend(verified(source / f"case-{case}.pt"))
    assert len(train) == 192 and len(dev) == 8
    assert not ({int(it["case"]) for it in train} & {int(it["case"]) for it in dev})
    manifest = expand_training(train, selection) if args.expanded else []
    save_json(args.out / "additional_training.json", manifest)
    save_json(
        args.out / "config.json",
        config
        | {
            "gdn_sha256": digest(GDN),
            "recipe_initialization_sha256": digest(CHAIN),
            "torch": torch.__version__,
            "source_hashes": {
                str(p): digest(p)
                for p in [
                    Path("src/gyrorestore/kernel_set.py"),
                    Path("src/gyrorestore/recipe_head.py"),
                    Path("examples/s36_mps_feasibility.py"),
                    Path("examples/s37_recipe_isolation.py"),
                    Path("examples/s41_component_ablation.py"),
                    Path("reports/s33/scenes.json"),
                ]
            },
            "train_cases": sorted({int(it["case"]) for it in train}),
            "dev_cases": [int(it["case"]) for it in dev],
            "selection_sha256": digest(source / "selection.json"),
            "expanded": args.expanded,
            "train_examples": len(train),
        },
    )
    for path in (
        Path(__file__),
        Path("src/gyrorestore/native_adapter.py"),
        Path("docs/019-hypernet-draft.md"),
    ):
        target = args.out / path.name
        target.write_bytes(path.read_bytes())
        sidecar(target)
    head = initialized_head()
    torch.nn.init.zeros_(head.out.weight)
    torch.nn.init.zeros_(head.out.bias)
    head.to("mps")
    pma = NativePMA(detail=args.detail).to("mps")
    backbone = gyrodeblur.load_network(GDN).eval().requires_grad_(False)
    frozen = {k: v.clone() for k, v in backbone.state_dict().items()}
    print(f"Preparing {len(train)} oracle field targets", flush=True)
    with torch.no_grad():
        targets = [field(it, native_prediction(it["recipe"])).to("mps") for it in train]
    fit = train[:192:24]
    rows = evaluate(head, pma, backbone, fit, "fit", "initial")
    rows += evaluate(head, pma, backbone, dev, "development", "initial")
    for stage, steps, lr in (
        ("field", config["field_steps"], 1e-4),
        ("image", config["image_steps"], 2e-5),
    ):
        opt = torch.optim.Adam(
            [{"params": head.parameters(), "lr": lr}, {"params": pma.parameters(), "lr": 3 * lr}]
        )
        with (args.out / f"{stage}_steps.jsonl").open("w") as fh:
            stream = balanced_order(train, steps) if args.expanded else order(len(train), steps)
            for step, idx in enumerate(stream):
                opt.zero_grad(set_to_none=True)
                f, delta = predict(head, pma, train[idx])
                corrected = f + delta
                field_loss = (corrected - targets[idx]).abs().mean()
                loss = field_loss
                iloss = None
                if stage == "image":
                    iloss, _, _ = image_loss(backbone, train[idx], corrected)
                    loss = iloss.to("mps") + 0.05 * field_loss
                loss.backward()
                norm = torch.nn.utils.clip_grad_norm_(
                    list(head.parameters()) + list(pma.parameters()), 1.0
                )
                if not torch.isfinite(loss) or not torch.isfinite(norm):
                    raise ValueError("Nonfinite loss/gradient")
                assert all(p.grad is None for p in backbone.parameters())
                opt.step()
                fh.write(
                    json.dumps(
                        {
                            "step": step,
                            "loss": float(loss.detach()),
                            "field_l1": float(field_loss.detach()),
                            "image_l1": None if iloss is None else float(iloss.detach()),
                            "gradient_norm": float(norm),
                        }
                    )
                    + "\n"
                )
                if (step + 1) % (240 if stage == "field" and args.expanded else 24) == 0:
                    fh.flush()
                    print(
                        f"TRAIN {stage} {step + 1}/{steps} "
                        f"elapsed={time.perf_counter() - tick:.1f}s",
                        flush=True,
                    )
        sidecar(args.out / f"{stage}_steps.jsonl")
        ckpt = args.out / f"{stage}_last.pt"
        torch.save(
            {
                "recipe": {k: v.cpu() for k, v in head.state_dict().items()},
                "pma": {k: v.cpu() for k, v in pma.state_dict().items()},
                "config": config,
            },
            ckpt,
        )
        sidecar(ckpt)
        rows += evaluate(head, pma, backbone, fit, "fit", stage)
        rows += evaluate(head, pma, backbone, dev, "development", stage)
        save_json(args.out / "rows.json", rows)
        save_json(args.out / "summary.json", summarize(rows))
    unchanged = all(torch.equal(v, frozen[k]) for k, v in backbone.state_dict().items())
    assert (
        unchanged
        and digest(GDN) == json.loads((args.out / "config.json").read_text())["gdn_sha256"]
    )
    save_json(
        args.out / "status.json",
        {"complete": True, "backbone_unchanged": unchanged, "seconds": time.perf_counter() - tick},
    )
    print(json.dumps(summarize(rows), indent=2), flush=True)


if __name__ == "__main__":
    main()
