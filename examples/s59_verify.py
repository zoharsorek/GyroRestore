"""Verify penalty-only gradients on actual trained assets and retain pilot provenance."""

import hashlib
import json
import shutil
from pathlib import Path

import torch
from s36_mps_feasibility import ROOT
from s37_recipe_isolation import save_json
from s41_component_ablation import load_samples
from s56_dual_pma import initialized

from gyrorestore import hprime
from gyrorestore.operator_constraints import displacement_penalty


def main():
    torch.set_num_threads(4)
    out = Path("../artifacts/displacement-penalty")
    report = json.loads((out / "summary.json").read_text())
    logs = json.loads((out / "training.json").read_text())
    schedules = {
        arm: [r["draw"] for r in logs if r["arm"] == arm] for arm in ["control", "pixel_penalty"]
    }
    assert schedules["control"] == schedules["pixel_penalty"] and len(logs) == 64
    assert all(
        all(r["stats"][f"{key}_converged"] for key in ["forward", "refine", "adjoint"])
        for r in logs
    )
    assert len(report["rows"]) == 72 and all(
        r["stats"]["forward_converged"] for r in report["rows"]
    )
    model = initialized("reweight")
    saved = torch.load(out / "pixel_penalty.pt", map_location="cpu", weights_only=False)[
        "state_dict"
    ]
    model.load_state_dict(saved, strict=False)
    item = load_samples(ROOT / "benchmarks/s40-multi-corruption")["fit"][0]
    pred = model.chain.predict_recipe(
        *(item[k][None].to("mps") for k in ["inputs_h", "sigma_n", "gyro"])
    )
    poses, mass = hprime.poses(item["geometry"], pred[0])
    ref, nominal = hprime.poses(item["geometry"])
    shape = item["y"].shape[-2:]
    grid = tuple((v + 31) // 32 for v in shape)
    alpha, _ = model.reweighter(poses.float(), mass.float(), item["y"], grid)
    terms = displacement_penalty(poses, ref, alpha, nominal, shape)
    (terms["geometry_px2"] + terms["exposure_px2"]).backward()
    gradients = {}
    for name, module in [("recipe", model.chain.recipe), ("operator_pma", model.reweighter)]:
        gs = [p.grad for p in module.parameters() if p.grad is not None]
        assert gs and all(g.isfinite().all() for g in gs)
        gradients[name] = sum(float(g.abs().sum()) for g in gs)
        assert gradients[name] > 0
    verification = dict(
        penalty_only_gradient_l1=gradients,
        training_updates=64,
        logged_converged_solves=264,
        matched_schedule=True,
        checkpoint_checks={
            a: json.loads((out / f"{a}-verification.json").read_text()) for a in schedules
        },
    )
    (out / "verification.json").write_text(json.dumps(verification, indent=2))
    report["verification"] = verification
    save_json(out / "summary.json", report)
    Path("reports/s59-displacement-results.json").write_text(json.dumps(report, indent=2))
    for source in [
        "examples/s59_displacement.py",
        "examples/s59_verify.py",
        "src/gyrorestore/operator_constraints.py",
        "tests/test_operator_constraints.py",
    ]:
        shutil.copy2(source, out / Path(source).name)
    hashes = {
        p.name: hashlib.sha256(p.read_bytes()).hexdigest()
        for p in out.iterdir()
        if p.is_file() and p.name != "hashes.json"
    }
    (out / "hashes.json").write_text(json.dumps(hashes, indent=2))
    print(verification, flush=True)


if __name__ == "__main__":
    main()
