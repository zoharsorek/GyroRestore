#!/usr/bin/env python3
"""Reload every §56 endpoint; verify source hashes, changed components and paired rows."""

import argparse
import gc
import json
from pathlib import Path

import torch
from s36_mps_feasibility import ROOT, digest
from s37_recipe_isolation import save_json
from s47_joint_native import verified
from s56_dual_pma import evaluate, initialized

from gyrorestore.pma_chain import ARMS


@torch.no_grad()
def verify(out):
    rows = verified_json(out / "rows.json")
    logs = verified_json(out / "training.json")
    plan = verified_json(out / "pilot_plan.json")
    schedule = verified_json(out / "schedule.json")
    for arm in ARMS:
        arm_logs = [r for r in logs if r["arm"] == arm]
        assert len(arm_logs) == plan["steps"]
        assert [r["draw_index"] for r in arm_logs] == schedule
        assert all(
            all(v for k, v in r["stats"].items() if k.endswith("_converged")) for r in arm_logs
        )
    # Eval pairs must score exactly the same development/fit cases and pixel counts.
    for split in ("fit", "dev"):
        expected = {
            (r["case"], r["mask_pixels"])
            for r in rows
            if r["arm"] == "baseline" and r["split"] == split
        }
        for arm in ARMS:
            actual = [
                (r["case"], r["mask_pixels"])
                for r in rows
                if r["arm"] == arm and r["split"] == split
            ]
            assert len(actual) == len(expected) and set(actual) == expected
    case = plan["development_cases"][0]
    item = verified(ROOT / "benchmarks/s45-broader-pilot-canonical" / f"case-{case}.pt")[0]
    result = {}
    for arm in ARMS:
        model = initialized(arm)
        initial = {
            k: v.detach().cpu().clone()
            for k, v in model.state_dict().items()
            if not k.startswith("chain.drunet.")
        }
        ckpt = verified(out / f"{arm}.pt")
        missing, unexpected = model.load_state_dict(ckpt["state_dict"], strict=False)
        assert not unexpected and missing and all(k.startswith("chain.drunet.") for k in missing)
        changed = {}
        for prefix in (
            "chain.recipe.",
            "chain.predictor.",
            "chain.refiner.",
            "descriptor.pool.",
            "description_stem.",
            "reweighter.encoder.pool.",
            "reweighter.score.",
        ):
            changed[prefix] = sum(
                float((v - initial[k]).abs().sum())
                for k, v in ckpt["state_dict"].items()
                if k.startswith(prefix)
            )
        for prefix in ("chain.recipe.", "chain.predictor.", "chain.refiner."):
            assert changed[prefix] > 0
        for prefix, active in [
            ("descriptor.pool.", arm in ("describe", "both")),
            ("description_stem.", arm in ("describe", "both")),
            ("reweighter.encoder.pool.", arm in ("reweight", "both")),
            ("reweighter.score.", arm in ("reweight", "both")),
        ]:
            assert (changed[prefix] > 0) == active
        fresh = evaluate(model, [item], arm, "dev")[0]
        old = next(r for r in rows if r["arm"] == arm and r["split"] == "dev" and r["case"] == case)
        error = abs(fresh["psnr"] - old["psnr"])
        assert error < 2e-5, (arm, error)
        result[arm] = dict(
            reload_psnr_error=error,
            parameter_l1_change=changed,
            checkpoint_sha256=digest(out / f"{arm}.pt"),
        )
        del model, initial, ckpt
        gc.collect()
        torch.mps.empty_cache()
    save_json(out / "verification.json", result)
    print(result)


def verified_json(path):
    assert digest(path) == path.with_name(path.name + ".sha256").read_text().split()[0]
    return json.loads(path.read_text())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(4)
    verify(args.out)


if __name__ == "__main__":
    main()
