#!/usr/bin/env python3
"""Bounded no-training evaluation of Astra's §51 edits on existing development data."""

import argparse
import json
import statistics
from contextlib import nullcontext
from pathlib import Path

import torch
from PIL import Image
from r_gyroblur_real import encode
from s36_mps_feasibility import CHAIN, GDN, ROOT, digest
from s37_recipe_isolation import save_json, sidecar
from s47_joint_native import image_loss, verified
from s50_joint_finetune import adapted, init_modules
from s50_real_development import metrics

from gyrorestore import gyrodeblur, hprime
from gyrorestore.chain import ChainModel
from gyrorestore.operator import MotionBlur
from gyrorestore.training.config import load_config


def score(x, item, mask):
    mask = mask.cpu()
    err = (x.cpu().clamp(0, 1) - item["sharp"]).square()
    return float(-10 * (err * mask).sum().div(3 * mask.sum()).log10())


def summary(rows):
    base = {r["case"]: r["psnr"] for r in rows if r["arm"] == "baseline"}
    result = {}
    for arm in sorted({r["arm"] for r in rows}):
        ds = [r["psnr"] - base[r["case"]] for r in rows if r["arm"] == arm]
        result[arm] = dict(
            mean_delta=statistics.mean(ds),
            median_delta=statistics.median(ds),
            improved=sum(d > 0 for d in ds),
            n=len(ds),
        )
    return result


@torch.no_grad()
def native_run(items, spec, out):
    from s51_astra_edits import mass_aware_encoder

    source = ROOT / "benchmarks/s50-partial-joint-anchored"
    ckpt = verified(source / "joint_last.pt")
    backbone = gyrodeblur.load_network(GDN).eval().requires_grad_(False)
    backbone.load_state_dict(ckpt["backbone"])
    head, pma = init_modules()
    head.eval().requires_grad_(False)
    pma.cpu().eval().requires_grad_(False)
    rows, real_rows = [], []
    save_json(
        out / "native_provenance.json", {"checkpoint_sha256": digest(source / "joint_last.pt")}
    )
    for arm in spec["native_candidates"]:
        head.load_state_dict(ckpt["recipe"])
        pma.load_state_dict(ckpt["pma"])
        if arm == "recipe_output_weights_half":
            head.out.weight.mul_(0.5)
            head.out.bias.mul_(0.5)
            path = out / "recipe_half.pt"
            torch.save(head.state_dict(), path)
            sidecar(path)
        ctx = mass_aware_encoder(pma.encoder) if arm == "mass_aware_sab" else nullcontext()
        with ctx:
            for it in items:
                f, pred, delta = adapted(head, pma, it)
                _, x, mask = image_loss(backbone, it, f)
                row = dict(
                    arm=arm,
                    case=int(it["case"]),
                    psnr=score(x[0], it, mask[0]),
                    recipe=pred.tolist(),
                    delta_mae=float(delta.abs().mean()),
                )
                rows.append(row)
                save_json(out / "native_rows.json", rows)
                print("NATIVE", row, flush=True)
            for scene in spec["real_calibration"]:
                it = verified(source / f"real-{scene}.pt")
                f, pred, delta = adapted(head, pma, it)
                x = backbone(it["y"][None], f, f, 100)[0]
                pix = encode(x)
                path = out / f"{scene}_{arm}.png"
                Image.fromarray(pix).save(path)
                sidecar(path)
                tt = torch.from_numpy(pix).permute(2, 0, 1)[None].float() / 255
                row = dict(arm=arm, scene=scene, **{k: float(m(tt)) for k, m in metrics().items()})
                real_rows.append(row)
                save_json(out / "native_real_rows.json", real_rows)
                print("REAL", row, flush=True)
    save_json(out / "native_summary.json", summary(rows))


@torch.no_grad()
def chain_run(items, out):
    cfg = load_config("gyrorestore.training.configs.s32.e2e:fast")
    model = ChainModel.from_config(cfg.model).eval().requires_grad_(False).to("mps")
    # Geometry and FFT refiner remain on CPU; CG and DRUNet use MPS.
    model.refiner.cpu()
    saved = torch.load(CHAIN, weights_only=False, map_location="cpu")["state_dict"]
    state = {k.removeprefix("model."): v for k, v in saved.items() if k.startswith("model.")}
    missing, unexpected = model.load_state_dict(state, strict=False)
    assert not unexpected and all(k.startswith("drunet.") for k in missing)
    original = {k: v.clone() for k, v in model.recipe.out.state_dict().items()}
    rows = []
    save_json(
        out / "chain_provenance.json", {"checkpoint_sha256": digest(CHAIN), "noise_map": True}
    )
    for it in items:
        results = {}
        masks = []
        for arm in ("baseline", "recipe_output_weights_half"):
            model.recipe.out.load_state_dict(original)
            if arm != "baseline":
                model.recipe.out.weight.mul_(0.5)
                model.recipe.out.bias.mul_(0.5)
            maps, sigma, gyro = [it[k][None].to("mps") for k in ("inputs_h", "sigma_n", "gyro")]
            pred = model.predict_recipe(maps, sigma, gyro)
            ls, lc = model.predict_params(maps, sigma, pred)
            h, w = hprime.poses(it["geometry"], pred[0])
            op = MotionBlur(
                h.float().to("mps"),
                w.float().to("mps"),
                tuple(it["y"].shape[-2:]),
                cache_entries=250_000_000,
                gather_adjoint=True,
            )
            support = op.mask & ~it["light"][0].bool().to("mps")
            assert support.any()
            y = it["y"].to("mps")
            z, s = model.restore(
                y,
                op,
                support,
                sigma[0],
                ls[0].exp(),
                lc[0].exp().clamp(max=1),
                it["sigma_u_q"].to("mps"),
                300,
            )
            assert model.cg_stats[-1]["forward_converged"], model.cg_stats[-1]
            r = op.adjoint(op.forward(s) - y)
            x = model.refine(
                s[None].cpu(),
                z[None].cpu(),
                r[None].cpu(),
                it["light"][None],
                op.mask[None, None].float().cpu(),
            )[0]
            results[arm] = (
                x,
                dict(
                    recipe=pred[0].cpu().tolist(),
                    sigma255=float(ls.exp()),
                    c_raw=float(lc.exp()),
                    c=float(lc.exp().clamp(max=1)),
                    cg=dict(model.cg_stats[-1]),
                ),
            )
            if arm == "baseline":
                original_out = {k: v.clone() for k, v in model.refiner.outro.state_dict().items()}
                model.refiner.outro.weight.mul_(0.5)
                model.refiner.outro.bias.mul_(0.5)
                half = model.refine(
                    s[None].cpu(),
                    z[None].cpu(),
                    r[None].cpu(),
                    it["light"][None],
                    op.mask[None, None].float().cpu(),
                )[0]
                error = float((half - (z.cpu() + 0.5 * (x - z.cpu()))).abs().max())
                assert error < 2e-7, error
                path = out / "chain_refiner_half_outro.pt"
                torch.save(model.refiner.outro.state_dict(), path)
                sidecar(path)
                model.refiner.outro.load_state_dict(original_out)
                results["refiner_output_weights_half"] = (half, {"algebra_max_error": error})
            masks.append(op.mask.cpu())
            print("CHAIN SOLVE", int(it["case"]), arm, model.cg_stats[-1], flush=True)
            op.drop_cache()
        mask = masks[0] & masks[1] & it["valid"][0].bool() & it["tile_ok"].bool()
        inner = torch.zeros_like(mask)
        inner[64:-64, 64:-64] = True
        mask &= inner
        assert mask.any()
        for arm, (x, extra) in results.items():
            row = dict(
                arm=arm,
                case=int(it["case"]),
                psnr=score(x, it, mask),
                mask_pixels=int(mask.sum()),
                **extra,
            )
            rows.append(row)
            print("CHAIN", row, flush=True)
        save_json(out / "chain_rows.json", rows)
    save_json(out / "chain_summary.json", summary(rows))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--branch", choices=("native", "chain"), required=True)
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)
    torch.manual_seed(0)
    spec = json.loads(Path("reports/s51-preregistration.json").read_text())
    save_json(args.out / "preregistration.json", spec)
    source = ROOT / "benchmarks/s45-broader-pilot-canonical"
    items = [verified(source / f"case-{c}.pt")[0] for c in spec["synthetic_cases"]]
    if args.branch == "native":
        native_run(items, spec, args.out)
    else:
        chain_run(items, args.out)


if __name__ == "__main__":
    main()
