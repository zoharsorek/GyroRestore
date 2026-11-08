#!/usr/bin/env python3
"""§45 locally expand training content, preserving final-checkpoint development probes."""

import argparse
import copy
import json
import random
import signal
import time
from pathlib import Path

import numpy as np
import torch
from s36_mps_feasibility import ACTIVE, GDN, ROOT, digest
from s37_recipe_isolation import evaluate, fresh_item, initialized_head, order, save_json, sidecar
from s40_multi_corruption import draw_parameters
from s41_component_ablation import SelectedOutputs, load_samples
from s44_compute_smoke import preprocessing_metrics, preprocessing_passes

from gyrorestore import gyrodeblur, perturb
from gyrorestore.training.datasets.frames import FramePatches

CONFIG = {
    "steps": 20000,
    "batch": 16,
    "lr": 5e-4,
    "clip": 1.0,
    "threads": 4,
    "added_contents": 32,
    "new_dev": 8,
    "draws": 4,
    "timeout_seconds": 5400,
}


def select(candidates, excluded, scenes, starts, count, seed):
    used_scenes = {scenes[str(c)] for c in excluded}
    used_starts = {int(starts[c - 1]) for c in excluded}
    candidates = list(candidates)
    random.Random(seed).shuffle(candidates)
    result = []
    for case in candidates:
        scene, start = scenes[str(case)], int(starts[case - 1])
        if scene in used_scenes or start in used_starts:
            continue
        result.append(case)
        used_scenes.add(scene)
        used_starts.add(start)
        if len(result) == count:
            return result
    raise ValueError(f"Only {len(result)}/{count} eligible; no relaxed fallback")


def transfer_screen(gains, field, baseline_field):
    return (
        float(np.mean(gains)) >= 0.1
        and float(np.median(gains)) > 0
        and sum(g > 0 for g in gains) >= 6
        and field < baseline_field
    )


def tensors(items, device):
    return {
        k: torch.stack([it[k] for it in items]).to(device)
        for k in ("inputs_h", "sigma_n", "gyro", "recipe")
    }


def loss_for(head, data, indices, timing):
    pred, _ = head.with_scale(*(data[k][indices] for k in ("inputs_h", "sigma_n", "gyro")))
    active = (0,) if timing else ACTIVE
    return (pred[:, active] - data["recipe"][indices][:, active]).square().mean()


def train(head, items, timing, arm, out):
    head = head.to("mps").train()
    data = tensors(items, "mps")
    with torch.no_grad():
        initial = sum(
            float(loss_for(head, data, slice(i, i + 16), timing)) * min(16, len(items) - i)
            for i in range(0, len(items), 16)
        ) / len(items)
    optimizer = torch.optim.Adam(head.parameters(), lr=CONFIG["lr"])
    stream = order(len(items), CONFIG["steps"] * CONFIG["batch"])
    path = out / f"{arm}_steps.jsonl"
    with path.open("w") as fh:
        for step in range(CONFIG["steps"]):
            indices = stream[step * 16 : (step + 1) * 16]
            optimizer.zero_grad(set_to_none=True)
            loss = loss_for(head, data, indices, timing)
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(head.parameters(), CONFIG["clip"])
            if not torch.isfinite(loss) or not torch.isfinite(norm):
                raise ValueError("Nonfinite loss/gradient")
            optimizer.step()
            fh.write(
                json.dumps(
                    {"step": step, "loss": float(loss.detach()), "gradient_norm": float(norm)}
                )
                + "\n"
            )
            if (step + 1) % 2000 == 0:
                fh.flush()
                print(f"TRAIN {arm} {step + 1}/20000", flush=True)
    sidecar(path)
    with torch.no_grad():
        final = sum(
            float(loss_for(head, data, slice(i, i + 16), timing)) * min(16, len(items) - i)
            for i in range(0, len(items), 16)
        ) / len(items)
    head = head.cpu().eval()
    path = out / f"{arm}_last.pt"
    torch.save(
        {
            "state_dict": head.state_dict(),
            "optimizer": optimizer.state_dict(),
            "config": CONFIG,
            "timing_only": timing,
        },
        path,
    )
    sidecar(path)
    metrics = {
        "initial": initial,
        "final": final,
        "ratio": final / initial,
        "passes": final <= 0.1 * initial,
    }
    save_json(out / f"{arm}_training.json", metrics)
    return head


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--selection-file", type=Path)
    parser.add_argument("--canonical-support", action="store_true")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    started = time.perf_counter()

    def timeout(_sig, _frame):
        raise TimeoutError("§45 90-minute cap")

    signal.signal(signal.SIGALRM, timeout)
    signal.alarm(CONFIG["timeout_seconds"])
    status = {"complete": False, "stage": "selection"}
    try:
        if not torch.backends.mps.is_available():
            raise RuntimeError("Native MPS required")
        torch.set_num_threads(4)
        base = ROOT / "benchmarks"
        samples = load_samples(base / "s40-multi-corruption")
        old_cases = [int(it["case"]) for it in samples["fit"]]
        extra = base / "s42-record-transfer"
        old_dev = [r["case"] for r in json.loads((extra / "selection.json").read_text())["records"]]
        ds = FramePatches(
            str(base / "s32-fast/frames"), "train", str(ROOT / "repo-data/GyroBlur-Synth")
        )
        scene_path = Path(__file__).parents[1] / "reports/s33/scenes.json"
        scenes = json.loads(scene_path.read_text())["scene"]
        if args.selection_file:
            assert (
                digest(args.selection_file)
                == args.selection_file.with_name(args.selection_file.name + ".sha256")
                .read_text()
                .split()[0]
            )
            selected = json.loads(args.selection_file.read_text())
            assert selected["old_train"] == old_cases and selected["old_dev"] == old_dev
            assert selected["scene_sha256"] == digest(scene_path)
            added, new_dev = selected["added"], selected["new_dev"]
            lookup = {}
            for entry in selected["records"]:
                path = Path(entry["path"])
                assert digest(path) == entry["sha256"]
                lookup[entry["case"]] = ds.paths.index(path)
        else:
            eligible, lookup = [], {}
            for i in range(len(ds)):
                row = ds.record(i)
                case = int(row["case"])
                if row["perturbation"]["ois"] == 1:
                    eligible.append(case)
                    lookup[case] = i
            added = select(eligible, old_cases + old_dev, scenes, ds.stream[0], 32, 4501)
            new_dev = select(eligible, old_cases + old_dev + added, scenes, ds.stream[0], 8, 4502)
        save_json(
            args.out / "selection.json",
            {
                "old_train": old_cases,
                "old_dev": old_dev,
                "added": added,
                "new_dev": new_dev,
                "scene_sha256": digest(scene_path),
                "records": [
                    {
                        "case": c,
                        "path": str(ds.paths[lookup[c]]),
                        "sha256": digest(ds.paths[lookup[c]]),
                    }
                    for c in added + new_dev
                ],
            },
        )
        save_json(
            args.out / "config.json",
            CONFIG
            | {
                "torch": torch.__version__,
                "gdn_sha256": digest(GDN),
                "canonical_support": args.canonical_support,
            },
        )
        for name in (
            "s45_broader_pilot.py",
            "s44_compute_smoke.py",
            "s41_component_ablation.py",
            "s40_multi_corruption.py",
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
        broad = list(samples["multi"])
        development = []
        records, parity_checks = [], []
        status["stage"] = "preprocessing"
        save_json(args.out / "status.json", status)
        for case in added + new_dev:
            i = lookup[case]
            item, row = ds[i], ds.record(i)
            assert int(item["case"]) == case and row["perturbation"]["ois"] == 1
            split = "s45train" if case in added else "s45dev"
            count = 4 if case in added else 1
            shard = []
            for draw in range(count):
                p = draw_parameters(perturb.Perturbation(**row["perturbation"]), case, split, draw)
                rebuilt, detail = fresh_item(
                    item, row, ds.stream, p, device="mps", canonical_support=args.canonical_support
                )
                if case in added[:3] and draw == 0:
                    cpu, _ = fresh_item(item, row, ds.stream, p, device="cpu")
                    parity = preprocessing_metrics(rebuilt, cpu)
                    parity_checks.append(
                        {"case": case, "metrics": parity, "passes": preprocessing_passes(parity)}
                    )
                    save_json(args.out / "parity.json", parity_checks)
                    if not preprocessing_passes(parity):
                        raise RuntimeError(f"MPS preprocessing parity failed on case {case}")
                shard.append(rebuilt)
                (broad if case in added else development).append(rebuilt)
                records.append(detail | {"split": split, "draw_index": draw})
                save_json(args.out / "manifest.json", records)
                print(f"PREP {len(records)}/136 case={case} {split}/{draw}", flush=True)
            path = args.out / f"case-{case}.pt"
            torch.save(shard, path)
            sidecar(path)
        status.update(stage="training", preparation_seconds=time.perf_counter() - started)
        save_json(args.out / "status.json", status)
        initial = initialized_head().eval()
        heads = {"initial": initial}
        for arm, data, timing in (
            ("control", samples["multi"], False),
            ("broad", broad, False),
            ("timing", broad, True),
        ):
            head = train(copy.deepcopy(initial), data, timing, arm, args.out)
            heads[arm] = SelectedOutputs(head, (0,)) if timing else head
            torch.mps.empty_cache()
        prior = []
        for case in old_dev:
            path = extra / f"case-{case}.pt"
            assert digest(path) == path.with_name(path.name + ".sha256").read_text().split()[0]
            prior.append(torch.load(path, weights_only=False, map_location="cpu"))
        backbone = gyrodeblur.load_network(GDN).eval().requires_grad_(False)
        frozen = {k: v.clone() for k, v in backbone.state_dict().items()}
        summary = {}
        for split, items in (
            ("fresh", samples["fresh"]),
            ("additional", prior),
            ("new", development),
        ):
            rows = evaluate(backbone, heads, items, split, args.out)
            zero = {r["case"]: r for r in rows if r["arm"] == "zero"}
            summary[split] = {}
            for arm in ("initial", "zero", "oracle", "control", "broad", "timing"):
                sub = [r for r in rows if r["arm"] == arm]
                gains = [r["psnr"] - zero[r["case"]]["psnr"] for r in sub]
                result = {
                    k: float(np.mean([r[k] for r in sub]))
                    for k in ("parameter_mse", "field_mae_px", "psnr", "image_l1")
                }
                result.update(
                    timing_mse=float(np.mean([r["parameter_error_sd"][0] ** 2 for r in sub])),
                    mean_gain=float(np.mean(gains)),
                    median_gain=float(np.median(gains)),
                    improved=sum(g > 0 for g in gains),
                    count=len(gains),
                )
                summary[split][arm] = result
                if split == "new" and arm in ("broad", "timing"):
                    result["screen_passes"] = transfer_screen(
                        gains, result["field_mae_px"], summary[split]["zero"]["field_mae_px"]
                    )
            save_json(args.out / "summary.json", summary)
        assert all(torch.equal(v, frozen[k]) for k, v in backbone.state_dict().items())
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
