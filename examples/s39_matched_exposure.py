#!/usr/bin/env python3
"""§39 matched 500 visits/frame calibration comparison on cached §37 development data."""

from __future__ import annotations

import argparse
import copy
import json
import signal
import time
from pathlib import Path

import numpy as np
import torch
from s36_mps_feasibility import ACTIVE, CHAIN, GDN, ROOT, digest, forward
from s37_recipe_isolation import evaluate, initialized_head, order, save_json, sidecar

from gyrorestore import gyrodeblur
from gyrorestore.recipe_head import FIELDS

CONFIG = {
    "frames": 16,
    "visits": 500,
    "steps": 8000,
    "lr": 5e-4,
    "clip": 1.0,
    "threads": 4,
    "order_seed": 3702,
    "timeout_seconds": 1800,
}


def summarize(rows, learned=("calibration", "mse")):
    summary = {}
    for split in ("fit", "fresh"):
        arms = {}
        for name in ("zero", "oracle", "initial", *learned):
            subset = [r for r in rows if r["split"] == split and r["arm"] == name]
            if not subset:
                raise ValueError(f"Missing {split}/{name}")
            arms[name] = {
                key: float(np.mean([r[key] for r in subset]))
                for key in ("parameter_mse", "field_mae_px", "image_l1", "psnr")
            }
            errors = np.array([r["parameter_error_sd"] for r in subset])
            arms[name]["per_field_mse_sd"] = dict(
                zip([FIELDS[i] for i in ACTIVE], (errors**2).mean(0).tolist(), strict=True)
            )
        for name in learned:
            ratio = arms[name]["parameter_mse"] / max(arms["initial"]["parameter_mse"], 1e-12)
            arms[name]["mse_ratio_to_initial"] = ratio
            arms[name]["passes_90pct_reduction"] = ratio <= 0.10
        summary[split] = arms
    return summary


def train(head, items, arm, out, config=None):
    config = CONFIG if config is None else config
    optimizer = torch.optim.Adam(head.parameters(), lr=config["lr"])
    head.train()
    path = out / f"{arm}_steps.jsonl"
    with path.open("w") as fh:
        for step, i in enumerate(order(len(items), config["steps"])):
            optimizer.zero_grad(set_to_none=True)
            result = forward(head, None, items[i], "cpu", "cpu")
            loss = result["cal" if arm == "calibration" else "mse"]
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(head.parameters(), config["clip"])
            if not torch.isfinite(loss) or not torch.isfinite(norm):
                raise ValueError("Nonfinite loss/gradient")
            optimizer.step()
            fh.write(
                json.dumps(
                    {
                        "step": step,
                        "case": int(items[i]["case"]),
                        "loss": float(loss.detach()),
                        "mse": float(result["mse"].detach()),
                        "gradient_norm": float(norm),
                    }
                )
                + "\n"
            )
            if (step + 1) % 1000 == 0:
                fh.flush()
                print(f"TRAIN {arm} {step + 1}/{config['steps']}", flush=True)
    sidecar(path)
    path = out / f"{arm}_last.pt"
    torch.save(
        {"state_dict": head.state_dict(), "optimizer": optimizer.state_dict(), "config": config},
        path,
    )
    sidecar(path)
    return head.eval()


@torch.no_grad()
def responsiveness(heads, samples):
    labels = [
        torch.stack([item["recipe"][list(ACTIVE)] for item in samples[s]]) for s in ("fit", "fresh")
    ]
    report = {"label_rms_change_sd": float((labels[1] - labels[0]).square().mean().sqrt())}
    for name, head in heads.items():
        predictions = [
            torch.cat(
                [forward(head, None, item, "cpu", "cpu")["pred"][:, ACTIVE] for item in samples[s]]
            )
            for s in ("fit", "fresh")
        ]
        report[name] = float((predictions[1] - predictions[0]).square().mean().sqrt())
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    started = time.perf_counter()

    def timeout(_sig, _frame):
        raise TimeoutError("§39 30-minute limit")

    signal.signal(signal.SIGALRM, timeout)
    signal.alarm(CONFIG["timeout_seconds"])
    status = {"complete": False}
    try:
        torch.set_num_threads(CONFIG["threads"])
        path = ROOT / "benchmarks/s37-recipe-isolation/samples.pt"
        sha = digest(path)
        assert sha == path.with_name(path.name + ".sha256").read_text().split()[0]
        samples = torch.load(path, map_location="cpu", weights_only=False)
        assert len(samples["fit"]) == len(samples["fresh"]) == CONFIG["frames"]
        assert [int(x["case"]) for x in samples["fit"]] == [
            int(x["case"]) for x in samples["fresh"]
        ]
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
        for source in (
            Path(__file__),
            Path(__file__).with_name("s37_recipe_isolation.py"),
            Path(__file__).with_name("s36_mps_feasibility.py"),
            Path(__file__).parents[1] / "docs/019-hypernet-draft.md",
        ):
            dest = args.out / source.name
            dest.write_bytes(source.read_bytes())
            sidecar(dest)
        initial = initialized_head().eval()
        heads = {"initial": initial}
        for arm in ("calibration", "mse"):
            heads[arm] = train(copy.deepcopy(initial), samples["fit"], arm, args.out)
        backbone = gyrodeblur.load_network(GDN).eval().requires_grad_(False)
        frozen = {k: v.clone() for k, v in backbone.state_dict().items()}
        rows = []
        for split in ("fit", "fresh"):
            rows += evaluate(backbone, heads, samples[split], split, args.out)
        save_json(args.out / "summary.json", summarize(rows))
        save_json(args.out / "responsiveness.json", responsiveness(heads, samples))
        assert all(torch.equal(v, frozen[k]) for k, v in backbone.state_dict().items())
        assert all(p.grad is None for p in backbone.parameters())
        status.update(complete=True, backbone_unchanged=True)
    except Exception as exc:
        status["error"] = repr(exc)
        raise
    finally:
        signal.alarm(0)
        status["seconds"] = time.perf_counter() - started
        save_json(args.out / "status.json", status)


if __name__ == "__main__":
    main()
