"""Paired random-probe estimate of operator error, independent of scene texture."""

import gc
import json
import statistics
from pathlib import Path

import torch
from s36_mps_feasibility import ROOT, digest
from s37_recipe_isolation import save_json
from s47_joint_native import verified
from s62_operator_spectrum import BOX, fresh, predict

from gyrorestore import hprime
from gyrorestore.spectral_operator import render_region


@torch.no_grad()
def main():
    torch.set_num_threads(4)
    plan = dict(
        probes=24,
        seed_offset=63000,
        distribution="independent Rademacher ±1 pixels",
        metric="mean squared operator difference per valid output pixel; unbiased estimate of masked Frobenius norm squared divided by valid pixel count",  # noqa: E501
        pairing="same probe images across every arm and run for a given development case",
        reference="label-corrected R1 with nominal exposure masses",
        limitation="Monte Carlo operator metric, not restoration quality; not a real-data oracle",
    )
    save_json(Path("reports/s63-probe-plan.json"), plan)
    rows = []
    model = fresh()
    initial = {
        k: v.detach().cpu().clone()
        for k, v in model.state_dict().items()
        if not k.startswith("chain.drunet.")
    }
    for tag, folder in [
        ("s62-extended", "operator-spectral-extended"),
        ("s63", "operator-spectral-matched"),
    ]:
        root = Path("../artifacts") / folder
        report = json.loads((root / "summary.json").read_text())
        items = [
            verified(ROOT / "benchmarks/s45-broader-pilot-canonical" / f"case-{case}.pt")[0]
            for case in report["plan"]["development_cases"]
        ]
        for arm in ["initial", *report["plan"]["arms"]]:
            state = (
                initial
                if arm == "initial"
                else torch.load(root / f"{arm}.pt", map_location="cpu", weights_only=False)[
                    "state_dict"
                ]
            )
            model.load_state_dict(state, strict=False)
            for item in items:
                result = predict(model, item)
                shape = item["y"].shape[-2:]
                generator = torch.Generator().manual_seed(plan["seed_offset"] + int(item["case"]))
                probes = (
                    torch.randint(0, 2, (plan["probes"], *shape), generator=generator).float() * 2
                    - 1
                )
                estimated, valid = render_region(
                    probes, result["poses"].float(), result["alpha"], BOX
                )
                truth, mass = hprime.poses(item["geometry"], item["recipe"])
                alpha = mass.float()[:, None, None].expand(-1, *shape)
                reference, true_valid = render_region(probes, truth.float(), alpha, BOX)
                mask = result["mask"]
                assert (valid & true_valid)[mask].all()
                per_probe = (estimated - reference).square()[:, mask].mean(1)
                rows.append(
                    dict(
                        run=tag,
                        arm=arm,
                        case=int(item["case"]),
                        operator_mse=float(per_probe.mean()),
                        probe_standard_error=float(per_probe.std() / len(per_probe) ** 0.5),
                        valid_pixels=int(mask.sum()),
                    )
                )
            print("PROBED", tag, arm, flush=True)
            save_json(Path("reports/s63-operator-probes.json"), dict(plan=plan, rows=rows))
        del items, state
        gc.collect()
        torch.mps.empty_cache()
    summary = {}
    for tag in ["s62-extended", "s63"]:
        summary[tag] = {}
        base = {
            r["case"]: r["operator_mse"] for r in rows if r["run"] == tag and r["arm"] == "initial"
        }
        for arm in ["initial", "calibration", "forward_pixel", "forward_psd"]:
            selected = [r for r in rows if r["run"] == tag and r["arm"] == arm]
            summary[tag][arm] = dict(
                mean_operator_mse=statistics.mean(r["operator_mse"] for r in selected),
                improved_vs_initial=sum(r["operator_mse"] < base[r["case"]] for r in selected),
                n=len(selected),
            )
    save_json(
        Path("reports/s63-operator-probes.json"),
        dict(plan=plan, rows=rows, summary=summary, source_sha256=digest(__file__)),
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
