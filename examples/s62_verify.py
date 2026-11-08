"""Verify spectral operator pilots, isolated gradients, and checkpoint reloads."""

import hashlib
import json
import math
from pathlib import Path

import torch
from s36_mps_feasibility import ROOT
from s37_recipe_isolation import save_json
from s47_joint_native import verified
from s62_operator_spectrum import evaluate, fresh, predict


def main():
    torch.set_num_threads(4)
    item = verified(ROOT / "benchmarks/s45-broader-pilot-canonical/case-3582.pt")[0]
    model = fresh()
    result = predict(model, item)
    result["spectral"].backward()
    gradients = {}
    for name, module in [("recipe", model.chain.recipe), ("operator_pma", model.reweighter)]:
        grads = [p.grad for p in module.parameters() if p.grad is not None]
        assert grads and all(g.isfinite().all() for g in grads)
        gradients[name] = sum(float(g.abs().sum()) for g in grads)
        assert gradients[name] > 0
    del result
    all_results = []
    for folder, tag in [
        ("operator-spectral", "s62"),
        ("operator-spectral-extended", "s62-extended"),
        ("operator-spectral-matched", "s63"),
    ]:
        root = Path("../artifacts") / folder
        report_path = Path(f"reports/{tag}-operator-spectrum.json")
        report = json.loads(report_path.read_text())
        plan = report["plan"]
        logs = json.loads((root / "training.json").read_text())
        assert len(logs) == 3 * plan["steps"]
        assert len(report["rows"]) == 96 and len(report["restoration"]) == 32
        assert all(math.isfinite(r[k]) for r in logs for k in ["pixel", "spectral", "calibration"])
        assert all(r["stats"]["forward_converged"] for r in report["restoration"])
        for r in logs:
            assert r["gradient_norms"][0] > 0
            assert (r["gradient_norms"][1] == 0) == (r["arm"] == "calibration")
        provenance = json.loads((root / "provenance.json").read_text())
        assert (
            hashlib.sha256((root / "s62_operator_spectrum.py").read_bytes()).hexdigest()
            == provenance["sources"]["examples/s62_operator_spectrum.py"]
        )
        reloads = {}
        for arm in plan["arms"]:
            path = root / f"{arm}.pt"
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            assert digest == path.with_name(path.name + ".sha256").read_text().split()[0]
            saved = torch.load(path, weights_only=False, map_location="cpu")["state_dict"]
            missing, unexpected = model.load_state_dict(saved, strict=False)
            assert not unexpected and all(k.startswith("chain.drunet.") for k in missing)
            assert all(
                torch.equal(v.detach().cpu(), saved[k])
                for k, v in model.state_dict().items()
                if k in saved
            )
            actual = evaluate(model, [item], arm, "dev")[0]
            expected = next(
                r
                for r in report["rows"]
                if r["arm"] == arm and r["split"] == "dev" and r["case"] == 3582
            )
            error = max(
                abs(actual[k] - expected[k])
                for k in [
                    "pixel",
                    "spectral",
                    "calibration",
                    "trajectory_rmse_px",
                    "oracle_render_mse",
                ]
            )
            assert error < 1e-6, error
            reloads[arm] = error
        report["verification"] = dict(
            spectral_only_gradient_l1=gradients,
            reload_max_metric_error=reloads,
            training_updates=len(logs),
            restoration_solves=32,
            all_restoration_solves_converged=True,
        )
        save_json(report_path, report)
        save_json(root / "summary.json", report)
        for p in [
            "src/gyrorestore/spectral_operator.py",
            "tests/test_spectral_operator.py",
            "examples/s62_verify.py",
        ]:
            (root / Path(p).name).write_bytes(Path(p).read_bytes())
        hashes = {
            str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in root.rglob("*")
            if p.is_file() and p.name != "hashes.json"
        }
        (root / "hashes.json").write_text(json.dumps(hashes, indent=2))
        all_results.append(dict(tag=tag, verification=report["verification"]))
    print(json.dumps(all_results, indent=2))


if __name__ == "__main__":
    main()
