#!/usr/bin/env python3
"""§56 original one-stage chain: independent descriptor/operator PMA ablations."""

import argparse
import gc
import json
import random
import statistics
import time
from pathlib import Path

import torch
from s36_mps_feasibility import CHAIN, ROOT, digest
from s37_recipe_isolation import save_json, sidecar
from s41_component_ablation import load_samples
from s47_joint_native import verified

from gyrorestore.chain import ChainModel
from gyrorestore.pma_chain import ARMS, DualPMAChain
from gyrorestore.training.config import load_config


def initialized(arm):
    cfg = load_config("gyrorestore.training.configs.s32.e2e:fast")
    chain = ChainModel.from_config(cfg.model)
    saved = torch.load(CHAIN, weights_only=False, map_location="cpu")["state_dict"]
    state = {k.removeprefix("model."): v for k, v in saved.items() if k.startswith("model.")}
    missing, unexpected = chain.load_state_dict(state, strict=False)
    assert not unexpected and all(k.startswith("drunet.") for k in missing)
    chain.recipe.to("mps")
    chain.predictor.to("mps")
    chain.drunet.to("mps")
    return DualPMAChain(chain, arm).train()


def loss_mask(item):
    mask = item["valid"][0].bool() & item["tile_ok"].bool()
    inner = torch.zeros_like(mask)
    inner[64:-64, 64:-64] = True
    return mask & inner


def image_loss(result, item):
    mask = loss_mask(item)
    assert mask.any()
    return ((result["final"][0] - item["sharp"]).abs() * mask).sum() / (3 * mask.sum())


def check_stats(stats, backward=False):
    keys = ("forward", "refine", "adjoint") if backward else ("forward",)
    if not all(stats[f"{k}_converged"] for k in keys):
        raise RuntimeError(f"Unconverged solve; no optimizer update: {stats}")


def smoke(items, out):
    rows, first = [], None
    for arm in ARMS:
        model = initialized(arm)
        start = time.monotonic()
        result = model(items[0])
        loss = image_loss(result, items[0])
        loss.backward()
        torch.mps.synchronize()
        check_stats(result["stats"], backward=True)
        x = result["final"].detach()
        if first is None:
            first = x.clone()
        error = float((x - first).abs().max())
        assert error < 1e-5, (arm, error)
        gradients = {}
        for name in ("descriptor", "description_stem", "reweighter"):
            module = getattr(model, name)
            grads = [p.grad for p in module.parameters() if p.grad is not None]
            assert all(g.isfinite().all() for g in grads)
            gradients[name] = sum(float(g.abs().sum()) for g in grads)
        assert all(p.grad is None for p in model.chain.drunet.parameters())
        row = dict(
            arm=arm,
            seconds=time.monotonic() - start,
            loss=float(loss.detach()),
            case=int(items[0]["case"]),
            parity_max_error=error,
            gradients=gradients,
            stats=result["stats"],
        )
        rows.append(row)
        save_json(out / "smoke.json", rows)
        print(row, flush=True)
        del model, result, loss
        gc.collect()
        torch.mps.empty_cache()
    return rows


@torch.no_grad()
def evaluate(model, items, arm, split):
    rows = []
    model.eval()
    for item in items:
        result = model(item)
        check_stats(result["stats"])
        mask = loss_mask(item)
        if not result["valid"].cpu()[mask].all():
            raise RuntimeError("Live support left the fixed scoring mask")
        err = (result["final"][0].clamp(0, 1) - item["sharp"]).square()
        mse = (err * mask).sum() / (3 * mask.sum())
        rows.append(
            dict(
                arm=arm,
                split=split,
                case=int(item["case"]),
                psnr=float(-10 * mse.log10()),
                image_l1=float(image_loss(result, item)),
                calibration_mse=float((result["recipe"].cpu()[0] - item["recipe"]).square().mean()),
                score_abs_max=float(result["scores"].abs().max()),
                mask_pixels=int(mask.sum()),
                stats=result["stats"],
            )
        )
    model.train()
    return rows


def pilot(samples, out, plan):
    fit = samples["multi"]
    devsource = ROOT / "benchmarks/s45-broader-pilot-canonical"
    dev = [verified(devsource / f"case-{case}.pt")[0] for case in plan["development_cases"]]
    assert not {int(it["case"]) for it in fit} & {int(it["case"]) for it in dev}
    indices = list(range(len(fit)))
    random.Random(plan["seed"]).shuffle(indices)
    schedule = [indices[i % len(indices)] for i in range(plan["steps"])]
    save_json(out / "schedule.json", schedule)
    rows, logs = [], []
    model = initialized("baseline")
    # Same training-only auxiliary calibration weight for every arm.
    initial = evaluate(model, samples["fit"], "initial", "fit")
    rows.extend(initial)
    rows.extend(evaluate(model, dev, "initial", "dev"))
    aux = (
        plan["calibration_share"]
        * statistics.mean(r["image_l1"] for r in initial)
        / max(statistics.mean(r["calibration_mse"] for r in initial), 1e-12)
    )
    save_json(out / "calibration_weight.json", dict(weight=aux, fit_rows=initial))
    del model
    gc.collect()
    torch.mps.empty_cache()
    for arm in ARMS:
        model = initialized(arm)
        modules = dict(
            recipe=model.chain.recipe,
            predictor=model.chain.predictor,
            refiner=model.chain.refiner,
            descriptor=model.descriptor,
            description_stem=model.description_stem,
            reweighter=model.reweighter,
        )
        groups = [
            dict(
                params=[p for p in module.parameters() if p.requires_grad],
                lr=plan["lr"][name],
                name=name,
            )
            for name, module in modules.items()
            if any(p.requires_grad for p in module.parameters())
        ]
        optimizer = torch.optim.Adam(groups)
        started = time.monotonic()
        frozen = {k: v.cpu().clone() for k, v in model.chain.drunet.state_dict().items()}
        for step, idx in enumerate(schedule, 1):
            item = fit[idx]
            optimizer.zero_grad(set_to_none=True)
            result = model(item)
            if not result["valid"].cpu()[loss_mask(item)].all():
                raise RuntimeError("Live support left the fixed training mask")
            image = image_loss(result, item)
            cal = (result["recipe"][0] - item["recipe"].to("mps")).square().mean()
            loss = image + aux * cal.cpu()
            loss.backward()
            check_stats(result["stats"], backward=True)
            norms = {
                g["name"]: float(
                    torch.nn.utils.clip_grad_norm_(g["params"], 1.0, error_if_nonfinite=True)
                )
                for g in optimizer.param_groups
            }
            optimizer.step()
            row = dict(
                arm=arm,
                step=step,
                case=int(item["case"]),
                draw_index=idx,
                image_l1=float(image.detach()),
                calibration_mse=float(cal.detach()),
                grad_norm=norms,
                stats=result["stats"],
                seconds=time.monotonic() - started,
            )
            logs.append(row)
            save_json(out / "training.json", logs)
            if step % 8 == 0:
                print("TRAIN", row, flush=True)
            del result, image, cal, loss
        assert all(
            torch.equal(v.cpu(), frozen[k]) for k, v in model.chain.drunet.state_dict().items()
        )
        path = out / f"{arm}.pt"
        state = {
            k: v.detach().cpu()
            for k, v in model.state_dict().items()
            if not k.startswith("chain.drunet.")
        }
        torch.save(
            dict(
                state_dict=state,
                arm=arm,
                plan=plan,
                aux_weight=aux,
                optimizer=optimizer.state_dict(),
                drunet_external=True,
            ),
            path,
        )
        sidecar(path)
        rows.extend(evaluate(model, samples["fit"], arm, "fit"))
        rows.extend(evaluate(model, dev, arm, "dev"))
        # At the endpoint, switch off each contribution without retraining.
        if arm == "both":
            for role in ("baseline", "describe", "reweight"):
                model.arm = role
                rows.extend(evaluate(model, dev, f"both_as_{role}", "dev"))
        save_json(out / "rows.json", rows)
        print("EVALUATED", arm, flush=True)
        del model, optimizer, groups, modules, state, frozen
        gc.collect()
        torch.mps.empty_cache()
    summary = {}
    for split in ("fit", "dev"):
        base = {
            r["case"]: r["psnr"] for r in rows if r["arm"] == "baseline" and r["split"] == split
        }
        summary[split] = {}
        for arm in dict.fromkeys(r["arm"] for r in rows if r["split"] == split):
            selected = [r for r in rows if r["arm"] == arm and r["split"] == split]
            ds = [r["psnr"] - base[r["case"]] for r in selected]
            summary[split][arm] = dict(
                mean_psnr=statistics.mean(r["psnr"] for r in selected),
                mean_delta=statistics.mean(ds),
                median_delta=statistics.median(ds),
                improved=sum(d > 0 for d in ds),
                n=len(ds),
            )
    save_json(out / "summary.json", summary)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--plan", type=Path)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(4)
    torch.manual_seed(56)
    source = ROOT / "benchmarks/s40-multi-corruption"
    samples = load_samples(source)
    save_json(
        args.out / "provenance.json",
        dict(
            checkpoint_sha256=digest(CHAIN),
            source=str(source),
            arms=ARMS,
            device="MPS CG/DRUNet, CPU PMA/refiner",
            purpose="matched pilot" if args.plan else "real-asset mechanics and cost",
        ),
    )
    for path in (
        Path(__file__),
        Path("src/gyrorestore/pma_chain.py"),
        Path("src/gyrorestore/spatial_blur.py"),
        Path("reports/s56-preregistration.json"),
    ):
        target = args.out / path.name
        target.write_bytes(path.read_bytes())
        sidecar(target)
    if args.plan:
        plan = json.loads(args.plan.read_text())
        save_json(args.out / "pilot_plan.json", plan)
        pilot(samples, args.out, plan)
    else:
        smoke(samples["fit"], args.out)
    save_json(args.out / "status.json", dict(complete=True, frozen_drunet=True))


if __name__ == "__main__":
    main()
