"""§62 matched operator-only pixel/PSD supervision; no inverse-solver training."""

import argparse
import gc
import math
import random
import statistics
import time
from pathlib import Path

import torch
from s36_mps_feasibility import CHAIN, ROOT, digest
from s37_recipe_isolation import save_json, sidecar
from s41_component_ablation import load_samples
from s47_joint_native import verified
from s56_dual_pma import initialized, loss_mask
from s59_displacement import evaluate as restoration_evaluate

from gyrorestore import hprime
from gyrorestore.spectral_operator import patch_psd_loss, render_region

BOX = (96, 96, 192, 192)


class NoOIS(torch.nn.Module):
    """Keep OIS correction identically zero in training and downstream evaluation."""

    def __init__(self, head):
        super().__init__()
        self.head = head
        self.register_buffer("keep", torch.tensor([1, 1, 1, 1, 0, 1, 1, 1, 1, 1.0]))

    def forward(self, *args):
        return self.head(*args) * self.keep


def fresh():
    model = initialized("reweight")
    model.chain.recipe = NoOIS(model.chain.recipe).to("mps")
    model.requires_grad_(False)
    model.chain.recipe.requires_grad_(True)
    model.reweighter.requires_grad_(True)
    return model


def predict(model, item, target_kind="observed"):
    pred = model.chain.predict_recipe(
        *(item[k][None].to("mps") for k in ("inputs_h", "sigma_n", "gyro"))
    )[0]
    poses, mass = hprime.poses(item["geometry"], pred)
    shape = item["y"].shape[-2:]
    grid = tuple(math.ceil(v / model.cell) for v in shape)
    alpha, _ = model.reweighter(poses.float(), mass.float(), item["y"], grid)
    blurred, valid = render_region(item["sharp"], poses.float(), alpha, BOX)
    mask = loss_mask(item)[96:288, 96:288] & ~item["light"][0, 96:288, 96:288].bool()
    assert valid[mask].all(), "live support left fixed scoring support"
    target = item["y"][:, 96:288, 96:288]
    if target_kind == "matched":
        with torch.no_grad():
            truth, true_mass = hprime.poses(item["geometry"], item["recipe"])
            true_alpha = true_mass.float()[:, None, None].expand(-1, *shape)
            target, true_valid = render_region(item["sharp"], truth.float(), true_alpha, BOX)
            assert true_valid[mask].all()
    pixel = ((blurred - target).abs() * mask).sum() / (3 * mask.sum())
    sizes = tuple(
        n
        for n in (16, 32, 64)
        if mask.unfold(0, n, n // 2).unfold(1, n, n // 2).flatten(-2).all(-1).any()
    )
    assert sizes, "no valid spectral patch at any registered scale"
    spectral = patch_psd_loss(blurred, target, mask, sizes=sizes)
    calibration = (pred.cpu() - item["recipe"]).square().mean()
    return dict(
        pred=pred,
        poses=poses,
        alpha=alpha,
        blurred=blurred,
        mask=mask,
        pixel=pixel,
        spectral=spectral,
        calibration=calibration,
    )


@torch.no_grad()
def evaluate(model, items, arm, split):
    rows = []
    model.eval()
    for item in items:
        r = predict(model, item)
        truth, mass = hprime.poses(item["geometry"], item["recipe"])
        alpha = mass.float()[:, None, None].expand(-1, *item["y"].shape[-2:])
        oracle, valid = render_region(item["sharp"], truth.float(), alpha, BOX)
        assert valid[r["mask"]].all()
        pose_mse = (hprime.sampled(r["poses"]) - hprime.sampled(truth)).square().sum(1).mean()
        clean_mse = ((r["blurred"] - oracle).square() * r["mask"]).sum() / (3 * r["mask"].sum())
        oracle_pixel = ((oracle - item["y"][:, 96:288, 96:288]).abs() * r["mask"]).sum() / (
            3 * r["mask"].sum()
        )
        rows.append(
            dict(
                arm=arm,
                split=split,
                case=int(item["case"]),
                **{k: float(r[k]) for k in ("pixel", "spectral", "calibration")},
                trajectory_rmse_px=float(pose_mse.sqrt()),
                oracle_render_mse=float(clean_mse),
                oracle_observed_l1=float(oracle_pixel),
            )
        )
    model.train()
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--target", choices=["observed", "matched"], default="observed")
    parser.add_argument("--steps", type=int, default=32)
    parser.add_argument("--tag", default="s62")
    parser.add_argument("--out", type=Path, default=Path("../artifacts/operator-spectral"))
    args = parser.parse_args()
    if args.steps < 1:
        raise ValueError("steps must be positive")
    torch.set_num_threads(4)
    torch.manual_seed(62)
    out = args.out
    out.mkdir(parents=True, exist_ok=False)
    plan = dict(
        seed=62,
        training_target=args.target,
        target_contract="matched changes supervision target only; all network inputs and evaluation observations stay fixed",  # noqa: E501
        steps=args.steps,
        arms=["calibration", "forward_pixel", "forward_psd"],
        trainable=["RecipeNet non-OIS outputs", "operator exposure PMA"],
        frozen=["predictor", "DRUNet", "refiner", "descriptor PMA"],
        objective="calibration; + forward linear RGB L1; + directional patch log PSD",
        spectral_sizes=[16, 32, 64],
        scale_policy="all available fully valid scales; fixed data masks shared across arms",
        spectral_floor=1e-4,
        spectral_initial_share=0.25,
        calibration_initial_share=0.1,
        box=BOX,
        lr=dict(recipe=1e-5, reweighter=1e-3),
        development_cases=[3582, 2515, 3873, 3699, 3514, 3974, 3568, 3917],
        acceptance="PSD must reduce dev oracle-render MSE and trajectory RMSE vs forward-pixel to support improved operator accuracy; no real claim from synthetic evidence",  # noqa: E501
        oracle="label-corrected hprime R1 with nominal exposure, retains irreducible gyro noise; not exact dataset renderer",  # noqa: E501
        limits="development pilot, same initial weights/draws; no sealed or CBSD68 data; no inverse backprop",  # noqa: E501
    )
    save_json(out / "plan.json", plan)
    save_json(Path(f"reports/{args.tag}-operator-plan.json"), plan)
    samples = load_samples(ROOT / "benchmarks/s40-multi-corruption")
    dev = [
        verified(ROOT / "benchmarks/s45-broader-pilot-canonical" / f"case-{case}.pt")[0]
        for case in plan["development_cases"]
    ]
    assert not {int(x["case"]) for x in samples["fit"]} & {int(x["case"]) for x in dev}
    indices = list(range(len(samples["multi"])))
    random.Random(62).shuffle(indices)
    schedule = [indices[i % len(indices)] for i in range(plan["steps"])]
    save_json(out / "schedule.json", schedule)
    model = fresh()
    rows = evaluate(model, samples["fit"], "initial", "fit") + evaluate(
        model, dev, "initial", "dev"
    )
    fitrows = [r for r in rows if r["split"] == "fit"]

    if args.target == "matched":
        fitrows = []
        with torch.no_grad():
            for item in samples["fit"]:
                terms = predict(model, item, target_kind="matched")
                fitrows.append({k: float(terms[k]) for k in ("pixel", "spectral", "calibration")})
        save_json(out / "initial_matched_losses.json", fitrows)

    def avg(key):
        return statistics.mean(r[key] for r in fitrows)

    weights = dict(
        calibration=0.1 * avg("pixel") / max(avg("calibration"), 1e-12),
        spectral=0.25 * avg("pixel") / max(avg("spectral"), 1e-12),
    )
    save_json(out / "weights.json", weights)
    save_json(
        out / "provenance.json",
        dict(
            checkpoint_sha256=digest(CHAIN),
            sources={
                p: digest(p)
                for p in [
                    "examples/s62_operator_spectrum.py",
                    "src/gyrorestore/spectral_operator.py",
                    "src/gyrorestore/pma_chain.py",
                ]
            },
        ),
    )
    (out / Path(__file__).name).write_bytes(Path(__file__).read_bytes())
    restoration = restoration_evaluate(model, dev, "initial", "dev")
    save_json(out / "rows.json", rows)
    del model
    gc.collect()
    torch.mps.empty_cache()
    logs = []
    for arm in plan["arms"]:
        model = fresh()
        frozen = {
            k: v.detach().cpu().clone()
            for k, v in model.state_dict().items()
            if not (k.startswith("chain.recipe.") or k.startswith("reweighter."))
        }
        optimizer = torch.optim.Adam(
            [
                dict(params=model.chain.recipe.parameters(), lr=1e-5),
                dict(params=model.reweighter.parameters(), lr=1e-3),
            ]
        )
        started = time.monotonic()
        for step, index in enumerate(schedule, 1):
            optimizer.zero_grad(set_to_none=True)
            r = predict(model, samples["multi"][index], target_kind=args.target)
            loss = weights["calibration"] * r["calibration"]
            if arm != "calibration":
                loss = loss + r["pixel"]
            if arm == "forward_psd":
                loss = loss + weights["spectral"] * r["spectral"]
            loss.backward()
            norms = [
                float(torch.nn.utils.clip_grad_norm_(g["params"], 1.0, error_if_nonfinite=True))
                for g in optimizer.param_groups
            ]
            optimizer.step()
            logs.append(
                dict(
                    arm=arm,
                    step=step,
                    draw=index,
                    **{k: float(r[k].detach()) for k in ("pixel", "spectral", "calibration")},
                    gradient_norms=norms,
                    seconds=time.monotonic() - started,
                )
            )
            save_json(out / "training.json", logs)
            if step % 8 == 0:
                print("TRAIN", logs[-1], flush=True)
            del r, loss
        assert all(
            torch.equal(v.detach().cpu(), frozen[k])
            for k, v in model.state_dict().items()
            if k in frozen
        )
        rows += evaluate(model, samples["fit"], arm, "fit") + evaluate(model, dev, arm, "dev")
        save_json(out / "rows.json", rows)
        restoration += restoration_evaluate(model, dev, arm, "dev")
        save_json(out / "restoration.json", restoration)
        state = {
            k: v.detach().cpu()
            for k, v in model.state_dict().items()
            if not k.startswith("chain.drunet.")
        }
        torch.save(dict(state_dict=state, plan=plan, arm=arm), out / f"{arm}.pt")
        sidecar(out / f"{arm}.pt")
        saved = torch.load(out / f"{arm}.pt", weights_only=False)["state_dict"]
        assert all(torch.equal(v, saved[k]) for k, v in state.items())
        print("DONE", arm, flush=True)
        del model, optimizer, state, saved, frozen
        gc.collect()
        torch.mps.empty_cache()
    summary = {}
    for split in ["fit", "dev"]:
        summary[split] = {}
        for arm in ["initial", *plan["arms"]]:
            selected = [r for r in rows if r["split"] == split and r["arm"] == arm]
            summary[split][arm] = {
                k: statistics.mean(r[k] for r in selected)
                for k in [
                    "pixel",
                    "spectral",
                    "calibration",
                    "trajectory_rmse_px",
                    "oracle_render_mse",
                    "oracle_observed_l1",
                ]
            }
    psnr = {
        arm: statistics.mean(r["psnr"] for r in restoration if r["arm"] == arm)
        for arm in ["initial", *plan["arms"]]
    }
    control, candidate = summary["dev"]["forward_pixel"], summary["dev"]["forward_psd"]
    accepted = all(candidate[k] < control[k] for k in ["oracle_render_mse", "trajectory_rmse_px"])
    report = dict(
        plan=plan,
        weights=weights,
        summary=summary,
        restoration_dev_psnr=psnr,
        accuracy_gate_passed=accepted,
        rows=rows,
        restoration=restoration,
        frozen_verified=True,
        checkpoint_serialization_exact=True,
    )
    save_json(out / "summary.json", report)
    save_json(Path(f"reports/{args.tag}-operator-spectrum.json"), report)
    print("SUMMARY", summary, "PSNR", psnr, "GATE", accepted, flush=True)


if __name__ == "__main__":
    main()
