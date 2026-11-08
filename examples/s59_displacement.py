"""Matched RecipeNet/operator-PMA pilot with an actual pixel-displacement trust cost."""

import argparse
import gc
import json
import random
import statistics
from pathlib import Path

import torch
from s36_mps_feasibility import CHAIN, ROOT, digest
from s37_recipe_isolation import save_json, sidecar
from s41_component_ablation import load_samples
from s47_joint_native import verified
from s56_dual_pma import check_stats, image_loss, initialized, loss_mask

from gyrorestore import hprime
from gyrorestore.operator_constraints import displacement_penalty


def costs(result, item):
    ref, mass = hprime.poses(item["geometry"])
    return displacement_penalty(
        result["poses"].cpu().to(ref), ref, result["alpha"], mass, item["y"].shape[-2:]
    )


@torch.no_grad()
def evaluate(model, items, arm, split):
    model.eval()
    rows = []
    for item in items:
        result = model(item)
        check_stats(result["stats"])
        mask = loss_mask(item)
        assert result["valid"].cpu()[mask].all()
        mse = ((result["final"][0].clamp(0, 1) - item["sharp"]).square() * mask).sum() / (
            3 * mask.sum()
        )
        row = dict(
            arm=arm,
            split=split,
            case=int(item["case"]),
            psnr=float(-10 * mse.log10()),
            image_l1=float(image_loss(result, item)),
            **{k: float(v) for k, v in costs(result, item).items()},
            stats=result["stats"],
        )
        rows.append(row)
    model.train()
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(4)
    torch.manual_seed(59)
    out = Path("../artifacts/displacement-penalty")
    out.mkdir(parents=True, exist_ok=args.resume)
    plan = dict(
        seed=59,
        steps=32,
        arms={"control": 0.0, "pixel_penalty": 0.001},
        grid=17,
        trainable=["RecipeNet", "operator PMA"],
        frozen=["predictor", "DRUNet", "refiner"],
        descriptor="disabled because §56 regressed; this isolates operator changes",
        anchor="detached uncorrected gyro operator, not true synthetic geometry",
        penalty="mean nominal-mass-weighted squared position correction + mean squared arc-length exposure transport, units px²",  # noqa: E501
        schedule="same 32 shuffled draws from existing64 draws/16 training frames",
        lr=dict(recipe=1e-5, reweighter=1e-3),
        development_cases=[3582, 2515, 3873, 3699, 3514, 3974, 3568, 3917],
        limits="short synthetic development pilot; no real-performance or superiority claim, no held-out use",  # noqa: E501
    )
    save_json(out / "plan.json", plan)
    Path("reports/s59-displacement-plan.json").write_text(json.dumps(plan, indent=2))
    samples = load_samples(ROOT / "benchmarks/s40-multi-corruption")
    fit = samples["multi"]
    indices = list(range(len(fit)))
    random.Random(59).shuffle(indices)
    schedule = indices[:32]
    save_json(out / "schedule.json", schedule)
    dev = [
        verified(ROOT / "benchmarks/s45-broader-pilot-canonical" / f"case-{case}.pt")[0]
        for case in plan["development_cases"]
    ]
    assert not {int(x["case"]) for x in fit} & {int(x["case"]) for x in dev}
    aux = json.loads((ROOT / "benchmarks/s56-dual-pma-pilot/calibration_weight.json").read_text())[
        "weight"
    ]
    save_json(
        out / "provenance.json", dict(checkpoint_sha256=digest(CHAIN), calibration_weight=aux)
    )
    rows = json.loads((out / "rows.json").read_text()) if args.resume else []
    logs = json.loads((out / "training.json").read_text()) if args.resume else []
    for arm, coefficient in plan["arms"].items():
        if args.resume and (out / f"{arm}.pt").exists():
            verification = json.loads((out / f"{arm}-verification.json").read_text())
            assert verification["state_exact"] and verification["reload_max"] < 1e-6
            assert digest(out / f"{arm}.pt") == (out / f"{arm}.pt.sha256").read_text().split()[0]
            assert sum(r["arm"] == arm for r in rows) == 24
            assert sum(r["arm"] == arm for r in logs) == 32
            continue
        model = initialized("reweight")
        model.requires_grad_(False)
        model.chain.recipe.requires_grad_(True)
        model.reweighter.requires_grad_(True)
        frozen = {
            k: v.detach().cpu().clone()
            for k, v in model.state_dict().items()
            if not (k.startswith("chain.recipe.") or k.startswith("reweighter."))
        }
        if arm == "control":
            rows += evaluate(model, samples["fit"], "initial", "fit")
            rows += evaluate(model, dev, "initial", "dev")
            save_json(out / "rows.json", rows)
        optimizer = torch.optim.Adam(
            [
                dict(params=model.chain.recipe.parameters(), lr=1e-5),
                dict(params=model.reweighter.parameters(), lr=1e-3),
            ]
        )
        for step, index in enumerate(schedule, 1):
            item = fit[index]
            optimizer.zero_grad(set_to_none=True)
            result = model(item)
            assert result["valid"].cpu()[loss_mask(item)].all()
            image = image_loss(result, item)
            cal = (result["recipe"][0] - item["recipe"].to("mps")).square().mean().cpu()
            terms = costs(result, item)
            loss = image + aux * cal + coefficient * (terms["geometry_px2"] + terms["exposure_px2"])
            loss.backward()
            check_stats(result["stats"], backward=True)
            norms = [
                float(torch.nn.utils.clip_grad_norm_(g["params"], 1.0, error_if_nonfinite=True))
                for g in optimizer.param_groups
            ]
            optimizer.step()
            logs.append(
                dict(
                    arm=arm,
                    step=step,
                    case=int(item["case"]),
                    draw=index,
                    image_l1=float(image.detach()),
                    calibration_mse=float(cal.detach()),
                    **{k: float(v.detach()) for k, v in terms.items()},
                    gradient_norms=norms,
                    stats=result["stats"],
                )
            )
            save_json(out / "training.json", logs)
            if step % 8 == 0:
                print("TRAIN", logs[-1], flush=True)
            del result, loss, image, cal, terms
        assert all(
            torch.equal(v.detach().cpu(), frozen[k])
            for k, v in model.state_dict().items()
            if k in frozen
        )
        rows += evaluate(model, samples["fit"], arm, "fit")
        rows += evaluate(model, dev, arm, "dev")
        save_json(out / "rows.json", rows)
        state = {
            k: v.detach().cpu()
            for k, v in model.state_dict().items()
            if not k.startswith("chain.drunet.")
        }
        torch.save(dict(state_dict=state, plan=plan, arm=arm), out / f"{arm}.pt")
        sidecar(out / f"{arm}.pt")
        # Reload into the same architecture and compare an actual prediction.
        model.eval()
        with torch.no_grad():
            expected = model(dev[0])["final"].clone()
        saved = torch.load(out / f"{arm}.pt", weights_only=False, map_location="cpu")["state_dict"]
        before = {k: v.detach().cpu().clone() for k, v in model.state_dict().items() if k in saved}
        missing, unexpected = model.load_state_dict(saved, strict=False)
        assert all(
            torch.equal(v.detach().cpu(), before[k])
            for k, v in model.state_dict().items()
            if k in before
        )
        assert not unexpected and all(k.startswith("chain.drunet.") for k in missing)
        with torch.no_grad():
            actual = model(dev[0])["final"]
        error = float((expected - actual).abs().max())
        # An independent check found unchanged-weight MPS variation of 1.79e-7,
        # and reload variation 2.09e-7 with every saved tensor bitwise identical.
        torch.testing.assert_close(expected, actual, atol=1e-6, rtol=0)
        save_json(
            out / f"{arm}-verification.json",
            dict(state_exact=True, reload_max=error, frozen_verified=True),
        )
        del model, optimizer, state, saved, frozen, expected, actual
        gc.collect()
        torch.mps.empty_cache()
    summary = {}
    for split in ["fit", "dev"]:
        base = {r["case"]: r["psnr"] for r in rows if r["split"] == split and r["arm"] == "control"}
        summary[split] = {}
        for arm in ["initial", "control", "pixel_penalty"]:
            rr = [r for r in rows if r["split"] == split and r["arm"] == arm]
            summary[split][arm] = {
                k: statistics.mean(r[k] for r in rr)
                for k in ["psnr", "geometry_px2", "exposure_px2", "image_l1"]
            }
            summary[split][arm]["delta_vs_control"] = statistics.mean(
                r["psnr"] - base[r["case"]] for r in rr
            )
    report = dict(
        plan=plan,
        summary=summary,
        rows=rows,
        frozen_verified=True,
        reload_state_exact=True,
        reload_output_atol=1e-6,
    )
    save_json(out / "summary.json", report)
    Path("reports/s59-displacement-results.json").write_text(json.dumps(report, indent=2))
    print("SUMMARY", summary, flush=True)


if __name__ == "__main__":
    main()
