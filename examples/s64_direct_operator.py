"""Direct per-record calibration fitting, bypassing RecipeNet and PMA encoders."""

import argparse
import json
import math
import statistics
import time
from pathlib import Path

import torch
from s36_mps_feasibility import CHAIN, ROOT, digest
from s37_recipe_isolation import save_json, sidecar
from s47_joint_native import verified
from s56_dual_pma import loss_mask
from s62_operator_spectrum import BOX
from torch import nn

from gyrorestore import hprime
from gyrorestore.spectral_operator import patch_psd_loss, render_region

CASES = [3582, 2515, 3873, 3699, 3514, 3974, 3568, 3917]
ARMS = ["recipe_pixel", "recipe_psd", "wide_pivot_pixel", "recipe_exposure_psd"]


class DirectCorrection(nn.Module):
    """Nine physical corrections; OIS remains zero, optional bounded temporal mass."""

    def __init__(self, count, wide=False, exposure=False):
        super().__init__()
        self.raw = nn.Parameter(torch.zeros(10, dtype=torch.double))
        bounds = torch.full((10,), 3.0, dtype=torch.double)
        if wide:
            bounds[5:7] = 6
        self.register_buffer("bounds", bounds)
        self.register_buffer(
            "keep", torch.tensor([1, 1, 1, 1, 0, 1, 1, 1, 1, 1], dtype=torch.double)
        )
        self.logits = nn.Parameter(torch.zeros(count), requires_grad=exposure)

    def forward(self):
        return self.bounds * torch.tanh(self.raw / self.bounds) * self.keep

    def weights(self, masses, shape):
        scores = math.log(2) * self.logits.tanh()
        alpha = masses.float() * scores.exp()
        alpha = alpha / alpha.sum()
        return alpha[:, None, None].expand(-1, *shape)


def masked_mse(a, b, mask):
    return ((a - b).square() * mask).sum() / (a.shape[0] * mask.sum())


def fit(model, objective, steps):
    """Fixed Adam budget, retain lowest training objective including initial state."""
    optimizer = torch.optim.Adam(
        [dict(params=[model.raw], lr=0.05), dict(params=[model.logits], lr=0.03)]
    )
    best, state, history = float("inf"), None, []
    for step in range(steps + 1):
        optimizer.zero_grad(set_to_none=True)
        loss, terms = objective(model)
        value = float(loss.detach())
        if not math.isfinite(value):
            raise RuntimeError("nonfinite direct-fit objective")
        if value < best:
            best, state = value, {k: v.detach().clone() for k, v in model.state_dict().items()}
        history.append(
            dict(step=step, objective=value, **{k: float(v.detach()) for k, v in terms.items()})
        )
        if step == steps:
            break
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        history[-1]["gradient_norm"] = float(norm)
        optimizer.step()
    model.load_state_dict(state)
    return history


@torch.no_grad()
def metrics(model, item, target, oracle, mask, probes, reference):
    poses, mass = hprime.poses(item["geometry"], model())
    alpha = model.weights(mass, item["y"].shape[-2:])
    rendered, valid = render_region(item["sharp"], poses.float(), alpha, BOX)
    assert valid[mask].all()
    tested, valid = render_region(probes, poses.float(), alpha, BOX)
    assert valid[mask].all()
    truth, _ = hprime.poses(item["geometry"], item["recipe"])
    return dict(
        target_mse=float(masked_mse(rendered, target, mask)),
        observed_mse=float(masked_mse(rendered, item["y"][:, 96:288, 96:288], mask)),
        oracle_render_mse=float(masked_mse(rendered, oracle, mask)),
        operator_mse=float(masked_mse(tested, reference, mask)),
        trajectory_rmse_px=float(
            (hprime.sampled(poses) - hprime.sampled(truth)).square().sum(1).mean().sqrt()
        ),
        prediction=model().tolist(),
        exposure_l1=float((alpha[:, 0, 0] - mass.float()).abs().sum()),
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--case", type=int, choices=CASES)
    parser.add_argument("--steps", type=int, default=128)
    parser.add_argument("--out", type=Path, default=Path("../artifacts/direct-operator-fit"))
    args = parser.parse_args()
    torch.set_num_threads(4)
    torch.manual_seed(64)
    args.out.mkdir(parents=True, exist_ok=True)
    plan = dict(
        cases=CASES,
        steps=args.steps,
        arms=ARMS,
        targets=["matched", "observed"],
        objective="linear RGB forward MSE; PSD coefficient = 0.25 initial MSE / initial patch log-PSD error",  # noqa: E501
        bounds="3 SD except wide-pivot arm has pivot bounds 6 SD; OIS correction always zero",
        exposure="free global temporal weights, same factor-two bounded logits as exposure PMA; no image encoder",  # noqa: E501
        selection="best training objective within fixed Adam budget; zero correction/nominal exposure initialization",  # noqa: E501
        reference="label-corrected R1, nominal exposure; matched target exactly representable with 6-SD pivot range",  # noqa: E501
        probes="24 independent Rademacher channels seeded 63000+case, paired across arms",
        box=BOX,
        learning_rates=dict(correction=0.05, exposure=0.03),
        acceptance="matched forward target MSE and independent operator error must decrease; reference-render metrics cannot select observed fits",  # noqa: E501
        limitations="paired-image diagnostic using sharp GT, not a deployable real-image calibration method; one local optimization start cannot establish global non-identifiability",  # noqa: E501
        checkpoint_sha256=digest(CHAIN),
        source_sha256=digest(__file__),
    )
    plan_path = args.out / "plan.json"
    if plan_path.exists():
        assert json.loads(plan_path.read_text()) == json.loads(json.dumps(plan))
    else:
        save_json(plan_path, plan)
        save_json(Path("reports/s64-direct-plan.json"), plan)
        (args.out / Path(__file__).name).write_bytes(Path(__file__).read_bytes())
    cases = [args.case] if args.case else CASES
    for case in cases:
        folder = args.out / str(case)
        folder.mkdir(exist_ok=False)
        path = ROOT / "benchmarks/s45-broader-pilot-canonical" / f"case-{case}.pt"
        item = verified(path)[0]
        shape = item["y"].shape[-2:]
        mask = loss_mask(item)[96:288, 96:288] & ~item["light"][0, 96:288, 96:288].bool()
        sizes = tuple(
            n
            for n in (16, 32, 64)
            if mask.unfold(0, n, n // 2).unfold(1, n, n // 2).flatten(-2).all(-1).any()
        )
        truth, mass = hprime.poses(item["geometry"], item["recipe"])
        nominal = mass.float()[:, None, None].expand(-1, *shape)
        oracle, valid = render_region(item["sharp"], truth.float(), nominal, BOX)
        assert valid[mask].all()
        generator = torch.Generator().manual_seed(63000 + case)
        probes = torch.randint(0, 2, (24, *shape), generator=generator).float() * 2 - 1
        reference, valid = render_region(probes, truth.float(), nominal, BOX)
        assert valid[mask].all()
        initial = DirectCorrection(len(mass))
        rows = []
        save_json(
            folder / "input.json",
            dict(
                case=case,
                source_sha256=digest(path),
                true_recipe=item["recipe"].tolist(),
                outside_current_bounds=(item["recipe"].abs() > 3).tolist(),
                valid_pixels=int(mask.sum()),
                spectral_sizes=sizes,
            ),
        )
        for target_kind in ["matched", "observed"]:
            target = oracle if target_kind == "matched" else item["y"][:, 96:288, 96:288]
            base = metrics(initial, item, target, oracle, mask, probes, reference)
            rows.append(dict(case=case, target=target_kind, arm="initial", **base))
            for arm in ARMS:
                model = DirectCorrection(
                    len(mass), wide=arm == "wide_pivot_pixel", exposure=arm == "recipe_exposure_psd"
                )
                with torch.no_grad():
                    h, w = hprime.poses(item["geometry"], model())
                    rendered, _ = render_region(
                        item["sharp"], h.float(), model.weights(w, shape), BOX
                    )
                    coefficient = (
                        0.25
                        * float(masked_mse(rendered, target, mask))
                        / max(float(patch_psd_loss(rendered, target, mask, sizes=sizes)), 1e-12)
                    )
                use_psd = arm.endswith("psd")

                def objective(
                    model,
                    target=target,
                    coefficient=coefficient,
                    use_psd=use_psd,
                    item=item,
                    shape=shape,
                    mask=mask,
                    sizes=sizes,
                ):
                    h, w = hprime.poses(item["geometry"], model())
                    rendered, valid = render_region(
                        item["sharp"], h.float(), model.weights(w, shape), BOX
                    )
                    assert valid[mask].all(), "live support left fixed fit support"
                    pixel = masked_mse(rendered, target, mask)
                    spectral = (
                        patch_psd_loss(rendered, target, mask, sizes=sizes)
                        if use_psd
                        else pixel.new_zeros(())
                    )
                    return pixel + coefficient * spectral, dict(pixel_mse=pixel, spectral=spectral)

                started = time.monotonic()
                history = fit(model, objective, args.steps)
                label = f"{target_kind}_{arm}"
                result = metrics(model, item, target, oracle, mask, probes, reference)
                row = dict(
                    case=case,
                    target=target_kind,
                    arm=arm,
                    seconds=time.monotonic() - started,
                    coefficient=coefficient,
                    **result,
                )
                rows.append(row)
                save_json(folder / f"{label}-history.json", history)
                torch.save(dict(state_dict=model.state_dict(), row=row), folder / f"{label}.pt")
                sidecar(folder / f"{label}.pt")
                save_json(folder / "rows.json", rows)
                print("FIT", row, flush=True)
        save_json(folder / "rows.json", rows)
    if not args.case:
        rows = [
            r
            for case in CASES
            for r in json.loads((args.out / str(case) / "rows.json").read_text())
        ]
        summary = {}
        for target in ["matched", "observed"]:
            summary[target] = {}
            for arm in ["initial", *ARMS]:
                selected = [r for r in rows if r["target"] == target and r["arm"] == arm]
                summary[target][arm] = {
                    k: statistics.mean(r[k] for r in selected)
                    for k in [
                        "target_mse",
                        "oracle_render_mse",
                        "operator_mse",
                        "trajectory_rmse_px",
                    ]
                }
        save_json(
            Path("reports/s64-direct-operator.json"), dict(plan=plan, rows=rows, summary=summary)
        )
        save_json(args.out / "summary.json", dict(plan=plan, rows=rows, summary=summary))
        print("SUMMARY", summary, flush=True)


if __name__ == "__main__":
    main()
