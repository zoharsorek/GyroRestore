#!/usr/bin/env python3
"""§40 matched preprocessing and corruption diversity, local development only."""

from __future__ import annotations

import argparse
import copy
import json
import random
import signal
import time
from dataclasses import replace
from pathlib import Path

import torch
from s36_mps_feasibility import ACTIVE, CHAIN, GDN, ROOT, digest, forward
from s37_recipe_isolation import evaluate, fresh_item, initialized_head, save_json, sidecar
from s39_matched_exposure import responsiveness, summarize, train

from gyrorestore import gyrodeblur, hprime, perturb
from gyrorestore.recipe_head import SD
from gyrorestore.training.datasets.frames import FramePatches

CONFIG = {
    "frames": 16,
    "train_draws": 4,
    "steps": 32000,
    "lr": 5e-4,
    "clip": 1.0,
    "threads": 4,
    "order_seed": 3702,
    "timeout_seconds": 5400,
}


def draw_parameters(original, case, split, index):
    rng = random.Random(f"s40-{case}-{split}-{index}")
    values = []
    for i in ACTIVE:
        z = rng.gauss(0, 1)
        while abs(z) > 2.5:
            z = rng.gauss(0, 1)
        values.append(z * SD[i])
    return replace(original, t_d=values[0], bias=tuple(values[1:4]), dr=tuple(values[4:]))


def development_gate(summary):
    fresh = summary["fresh"]
    return all(
        fresh["multi"]["parameter_mse"] <= 0.9 * fresh[ref]["parameter_mse"]
        and fresh["multi"]["field_mae_px"] < fresh[ref]["field_mae_px"]
        and fresh["multi"]["psnr"] > fresh[ref]["psnr"]
        for ref in ("initial", "single")
    )


@torch.no_grad()
def parameter_metrics(head, items):
    errors = torch.cat(
        [
            forward(head, None, it, "cpu", "cpu")["pred"][:, ACTIVE]
            - it["recipe"][None, list(ACTIVE)]
            for it in items
        ]
    )
    return {"mse": float(errors.square().mean()), "per_field_mse": errors.square().mean(0).tolist()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    started = time.perf_counter()

    def timeout(_sig, _frame):
        raise TimeoutError("§40 90-minute cap")

    signal.signal(signal.SIGALRM, timeout)
    signal.alarm(CONFIG["timeout_seconds"])
    status = {"complete": False, "stage": "preprocessing"}
    try:
        torch.set_num_threads(CONFIG["threads"])
        previous = ROOT / "benchmarks/s37-recipe-isolation"
        source = previous / "samples.pt"
        sha = digest(source)
        assert sha == source.with_name(source.name + ".sha256").read_text().split()[0]
        original = torch.load(source, map_location="cpu", weights_only=False)["fit"]
        manifest = json.loads((previous / "manifest.json").read_text())
        assert len(original) == len(manifest) == CONFIG["frames"]
        save_json(
            args.out / "config.json",
            CONFIG
            | {
                "samples_sha256": sha,
                "gdn_sha256": digest(GDN),
                "chain_sha256": digest(CHAIN),
                "torch": torch.__version__,
            },
        )
        for name in (
            "s40_multi_corruption.py",
            "s39_matched_exposure.py",
            "s37_recipe_isolation.py",
            "s36_mps_feasibility.py",
        ):
            source = Path(__file__).with_name(name)
            dest = args.out / name
            dest.write_bytes(source.read_bytes())
            sidecar(dest)
        source = Path(__file__).parents[1] / "docs/019-hypernet-draft.md"
        dest = args.out / source.name
        dest.write_bytes(source.read_bytes())
        sidecar(dest)
        stream = hprime.stream(str(ROOT / "repo-data/GyroBlur-Synth"))
        samples = {"single": [], "multi": [], "fresh": []}
        records = []
        for item, entry in zip(original, manifest, strict=True):
            path = Path(entry["path"])
            assert digest(path) == entry["sha256"]
            row = FramePatches.record_at(path)
            case = int(item["case"])
            assert case == int(row["case"]) == entry["case"]
            p = perturb.Perturbation(**row["perturbation"])
            assert p.ois == 1
            rebuilt = []
            for split, index in [("train", i) for i in range(4)] + [("fresh", 0)]:
                tick = time.perf_counter()
                new, detail = fresh_item(item, row, stream, draw_parameters(p, case, split, index))
                new = new | {"corruption_split": split, "corruption_index": index}
                rebuilt.append(new)
                if split == "train":
                    samples["multi"].append(new)
                    if index == 0:
                        samples["single"].append(new)
                else:
                    samples["fresh"].append(new)
                records.append(
                    detail | {"split": split, "index": index, "seconds": time.perf_counter() - tick}
                )
                save_json(args.out / "manifest.json", records)
                print(f"PREP {len(records)}/80 case={case} {split}/{index}", flush=True)
            shard = args.out / f"case-{case}.pt"
            torch.save(rebuilt, shard)
            sidecar(shard)
        status.update(stage="training", preparation_seconds=time.perf_counter() - started)
        save_json(args.out / "status.json", status)
        initial = initialized_head().eval()
        heads = {"initial": initial}
        for arm in ("single", "multi"):
            heads[arm] = train(copy.deepcopy(initial), samples[arm], arm, args.out, CONFIG)
        status["stage"] = "evaluation"
        save_json(args.out / "status.json", status)
        fitting = {}
        for arm in ("single", "multi"):
            fitting[arm] = {
                name: parameter_metrics(head, samples[arm]) for name, head in heads.items()
            }
            ratio = fitting[arm][arm]["mse"] / fitting[arm]["initial"]["mse"]
            fitting[arm].update(ratio=ratio, passes=ratio <= 0.10)
        save_json(args.out / "training_metrics.json", fitting)
        backbone = gyrodeblur.load_network(GDN).eval().requires_grad_(False)
        frozen = {k: v.clone() for k, v in backbone.state_dict().items()}
        evaluation = {"fit": samples["single"], "fresh": samples["fresh"]}
        rows = []
        for split, items in evaluation.items():
            rows += evaluate(backbone, heads, items, split, args.out)
        summary = summarize(rows, learned=("single", "multi"))
        summary["development_gate"] = development_gate(summary)
        save_json(args.out / "summary.json", summary)
        save_json(args.out / "responsiveness.json", responsiveness(heads, evaluation))
        assert all(torch.equal(v, frozen[k]) for k, v in backbone.state_dict().items())
        assert all(p.grad is None for p in backbone.parameters())
        status.update(complete=True, stage="done", backbone_unchanged=True)
    except Exception as exc:
        status["error"] = repr(exc)
        raise
    finally:
        signal.alarm(0)
        status["seconds"] = time.perf_counter() - started
        save_json(args.out / "status.json", status)


if __name__ == "__main__":
    main()
