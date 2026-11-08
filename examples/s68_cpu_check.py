"""Post-primary numerical check of two affected first data steps in CPU float64."""

import json
from pathlib import Path

import torch
from s37_recipe_isolation import save_json
from s67_bundle import sha256
from s68_controls import measures
from s68_fixed_h import ROOT

from gyrorestore.operator import MotionBlur
from gyrorestore.solver import conjugate_gradient


@torch.no_grad()
def main():
    torch.set_num_threads(4)
    plan = dict(
        purpose="Post-primary precision diagnostic, prompted by visible structured artifacts. "
        "Does not alter the primary stage comparison or its gates.",
        cases=[[3568, "matched_clean"], [3873, "matched_noise"]],
        step="first CG step of eight_continuation; same saved Y, prior=Y, mask and rho",
        reference="CPU float64 evaluation of saved float32 homography values; "
        "interpolation roundoff differs from MPS float32",
        cap=1500,
        rtol=1e-10,
        gate="Both converge and score-region correction RMS<=0.001. "
        "This checks sampled data steps, not complete CPU/MPS PnP parity.",
        source_sha256=sha256(__file__),
    )
    save_json(ROOT / "cpu-check-plan.json", plan)
    rows = []
    for case, kind in plan["cases"]:
        folder = ROOT / str(case)
        inputs = torch.load(folder / "inputs.pt", weights_only=True)
        data = torch.load(folder / f"{kind}_eight_continuation.pt", weights_only=True)
        y = inputs["observations"][kind].double()
        record = inputs["operator"]
        op = MotionBlur(
            record["poses"].double(),
            record["masses"].double(),
            record["shape"],
            mask=record["support"],
            cache_entries=50_000_000,
        )
        # Float32 weights sum to one within adapter tolerance, just as in the primary run.
        rho = json.loads((ROOT / "plan.json").read_text())["schedules"]["eight_continuation"][
            "rhos"
        ][0]
        rhs = op.adjoint(y * op.mask) + rho * y

        def normal(x, op=op, rho=rho):
            return op.adjoint(op.forward(x) * op.mask) + rho * x

        gpu = data["stages"][0]["solved"].double()
        before = float((rhs - normal(gpu)).norm() / rhs.norm())
        result = conjugate_gradient(normal, rhs, initial=gpu, steps=plan["cap"], rtol=plan["rtol"])
        delta = result.image - gpu
        score = inputs["scopes"]["score"]
        rms = float(delta[:, score].square().mean().sqrt())
        row = dict(
            case=case,
            kind=kind,
            rho=rho,
            converged=result.converged,
            iterations=result.iterations,
            cpu_relative_residual_at_mps_solution=before,
            cpu_relative_residual_after=float((rhs - normal(result.image)).norm() / rhs.norm()),
            score_correction_rms=rms,
            score_correction_max=float(delta[:, score].abs().max()),
            mps_raw_metrics=measures(gpu, inputs["X"], inputs["scopes"]),
            cpu_raw_metrics=measures(result.image, inputs["X"], inputs["scopes"]),
            numerical_screen=result.converged and rms <= 0.001,
            inputs_sha256=sha256(folder / "inputs.pt"),
            arm_sha256=sha256(folder / f"{kind}_eight_continuation.pt"),
        )
        torch.save(
            dict(corrected_first_solve=result.image, correction=delta),
            folder / f"{kind}_cpu-double-first-step.pt",
        )
        rows.append(row)
        print(json.dumps(row), flush=True)
        save_json(ROOT / "cpu-check.json", dict(plan=plan, rows=rows))
    save_json(Path("reports/s68-cpu-precision-check.json"), dict(plan=plan, rows=rows))


if __name__ == "__main__":
    main()
