#!/usr/bin/env python3
"""§52 train and evaluate a single native gyro/denoiser/refiner chain locally."""

import argparse
import json
import signal
import time
from pathlib import Path

import torch
from PIL import Image
from r_gyroblur_real import encode
from s36_mps_feasibility import GDN, ROOT, digest, native_prediction
from s37_recipe_isolation import initialized_head, save_json, sidecar
from s41_component_ablation import load_samples
from s47_joint_native import balanced_order, expand_training, verified
from s50_joint_finetune import configure_backbone
from s50_real_development import metrics

from gyrorestore import gyrodeblur
from gyrorestore.drunet import COLOR_CHECKPOINT_SHA256, load_drunet
from gyrorestore.native_adapter import NativePMA
from gyrorestore.refine import Refiner
from gyrorestore.unified import DenoiseRefine, UnifiedNativeChain, native_field

DRUNET = Path.home() / "thesis/weights/drunet_color.pth"


def build():
    torch.manual_seed(52)
    recipe = initialized_head()
    torch.nn.init.zeros_(recipe.out.weight)
    torch.nn.init.zeros_(recipe.out.bias)
    torch.manual_seed(52)  # initialized_head restores its historical seed internally
    pma = NativePMA(detail=True)
    backbone = gyrodeblur.load_network(GDN)
    denoiser = load_drunet(DRUNET, expected_sha256=COLOR_CHECKPOINT_SHA256, channels=3)
    refiner = Refiner(width=16, encoder=(1, 1, 2), decoder=(1, 1, 1), middle=2)
    post = DenoiseRefine(denoiser, refiner)
    return UnifiedNativeChain(recipe.to("mps"), pma.to("mps"), backbone, post.to("mps"))


def mask_of(item, device):
    mask = (item["valid"].bool() & item["tile_ok"][None])[None].to(device)
    assert mask.any()
    return mask


def image_l1(x, item):
    mask = mask_of(item, x.device)
    return ((x - item["sharp"][None].to(x.device)).abs() * mask).sum() / (3 * mask.sum())


def norm(parameters):
    return float(
        sum(p.grad.detach().square().sum().cpu() for p in parameters if p.grad is not None).sqrt()
    )


@torch.no_grad()
def evaluate(model, items, arm, split, use_gyro=True, identity=False):
    model.eval()
    rows = []
    for item in items:
        result = model(item, use_gyro)
        if identity:
            assert torch.equal(result["final"].cpu(), result["restored"].cpu())
            assert torch.equal(result["field"], native_field(item, torch.zeros(10)))
        for stage in ("restored", "blended", "final"):
            x = result[stage]
            mask = mask_of(item, x.device)
            mse = ((x.clamp(0, 1) - item["sharp"][None].to(x.device)).square() * mask).sum()
            mse /= 3 * mask.sum()
            rows.append(
                dict(
                    arm=arm,
                    split=split,
                    case=int(item["case"]),
                    stage=stage,
                    psnr=float(-10 * mse.log10()),
                )
            )
    print("EVAL", arm, split, rows, flush=True)
    return rows


@torch.no_grad()
def real_eval(model, spec, arm, out, use_gyro=True):
    model.eval()
    model.pma.cpu()  # nondivisible adaptive pooling is unsupported on MPS
    rows = []
    for scene in spec["real_calibration"]:
        item = verified(ROOT / f"benchmarks/s50-partial-joint-anchored/real-{scene}.pt")
        result = model(item, use_gyro)
        for stage in ("restored", "blended", "final"):
            pix = encode(result[stage][0].cpu())
            path = out / f"{scene}_{arm}_{stage}.png"
            Image.fromarray(pix).save(path)
            sidecar(path)
            if stage == "final":
                tt = torch.from_numpy(pix).permute(2, 0, 1)[None].float() / 255
                row = dict(
                    arm=arm,
                    scene=scene,
                    **{k: float(metric(tt)) for k, metric in metrics().items()},
                )
                rows.append(row)
                save_json(out / f"{arm}_real_rows.json", rows)
                print("REAL", row, flush=True)
    model.pma.to("mps")
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(4)
    start = time.perf_counter()

    def timeout(*_):
        raise TimeoutError("§52 two-hour local cap")

    signal.signal(signal.SIGALRM, timeout)
    signal.alarm(7200)
    spec = json.loads(Path("reports/s52-preregistration.json").read_text())
    save_json(args.out / "protocol.json", spec)
    source = ROOT / "benchmarks/s45-broader-pilot-canonical"
    selection = json.loads((source / "selection.json").read_text())
    dev = [verified(source / f"case-{c}.pt")[0] for c in spec["development"]]
    train = load_samples(ROOT / "benchmarks/s40-multi-corruption")["multi"]
    for c in selection["added"]:
        train.extend(verified(source / f"case-{c}.pt"))
    if not args.smoke:
        manifest = expand_training(train, selection)
        save_json(args.out / "additional_training.json", manifest)
        assert len(train) == 421 and len({int(i["case"]) for i in train}) == 229
    assert not {int(i["case"]) for i in train} & set(spec["development"])
    stream = balanced_order(train, 2 if args.smoke else spec["training"]["steps_per_arm"], seed=52)
    save_json(args.out / "order.json", [dict(index=i, case=int(train[i]["case"])) for i in stream])
    fit = [train[i] for i in stream[:: max(1, len(stream) // 8)]][:8]
    synthetic, real = [], []
    for arm in spec["arms"]:
        use_gyro = arm == "unified_gyro"
        model = build()
        allowed = configure_backbone(model.restorer, True)
        frozen = {k: v.clone() for k, v in model.restorer.state_dict().items() if k not in allowed}
        # Record immutable frozen-denoiser tensors without duplicating them on the accelerator.
        denoiser_before = {
            k: v.detach().cpu().clone() for k, v in model.post.denoiser.state_dict().items()
        }
        if not use_gyro:
            model.recipe.requires_grad_(False)
            model.pma.requires_grad_(False)
        if arm == spec["arms"][0]:
            synthetic += evaluate(
                model, dev[:1] if args.smoke else dev, "published", "development", identity=True
            )
            if not args.smoke:
                synthetic += evaluate(model, fit, "published", "fit", identity=True)
                real += real_eval(model, spec, "published", args.out)
        groups = {
            "backbone": [p for p in model.restorer.parameters() if p.requires_grad],
            "post": [p for p in model.post.parameters() if p.requires_grad],
        }
        if use_gyro:
            groups |= {
                "recipe": list(model.recipe.parameters()),
                "pma": list(model.pma.parameters()),
            }
        optimizers = [
            torch.optim.Adam(
                ps, lr=spec["training"]["backbone_lr" if name == "backbone" else "module_lr"]
            )
            for name, ps in groups.items()
        ]
        model.train()
        model.restorer.eval()
        step_path = args.out / f"{arm}_steps.jsonl"
        with step_path.open("w") as fh:
            for step, i in enumerate(stream):
                for opt in optimizers:
                    opt.zero_grad(set_to_none=True)
                item = train[i]
                result = model(item, use_gyro)
                image = image_l1(result["final"], item)
                loss = image + 0.1 * image_l1(result["restored"], item).to(image.device)
                field_loss = image.new_zeros(())
                if use_gyro:
                    target = native_field(item, native_prediction(item["recipe"]))
                    field_loss = (result["field"] - target).abs().mean().to(image.device)
                    loss = loss + 0.05 * field_loss
                if step == 1 and use_gyro:
                    measured = {}
                    for name in ("recipe", "pma"):
                        grads = torch.autograd.grad(
                            image, groups[name], retain_graph=True, allow_unused=True
                        )
                        measured[name] = float(
                            sum(g.square().sum().cpu() for g in grads if g is not None).sqrt()
                        )
                        assert measured[name] > 0
                    save_json(args.out / "image_gradient_gate.json", measured)
                assert torch.isfinite(loss)
                loss.backward()
                norms = {name: norm(ps) for name, ps in groups.items()}
                for ps in groups.values():
                    assert torch.isfinite(torch.nn.utils.clip_grad_norm_(ps, 1.0))
                for opt in optimizers:
                    opt.step()
                with torch.no_grad():
                    model.post.trust.clamp_(0, 1)
                row = dict(
                    step=step,
                    case=int(item["case"]),
                    loss=float(loss.detach()),
                    image=float(image.detach()),
                    field=float(field_loss.detach()),
                    trust=float(model.post.trust.detach()),
                    norms=norms,
                    seconds=time.perf_counter() - start,
                )
                fh.write(json.dumps(row) + "\n")
                fh.flush()
                if step % 10 == 0 or step == len(stream) - 1:
                    print("TRAIN", arm, row, flush=True)
        sidecar(step_path)
        assert all(torch.equal(v, model.restorer.state_dict()[k]) for k, v in frozen.items())
        assert all(
            torch.equal(v, model.post.denoiser.state_dict()[k].cpu())
            for k, v in denoiser_before.items()
        )
        assert all(p.grad is None for p in model.post.denoiser.parameters())
        path = args.out / f"{arm}_last.pt"
        state = {k: v.detach().cpu() for k, v in model.state_dict().items()}
        torch.save(
            dict(
                state_dict=state,
                protocol=spec,
                gdn_sha256=digest(GDN),
                drunet_sha256=digest(DRUNET),
            ),
            path,
        )
        sidecar(path)
        # Reload the actual complete artifact before evaluating it.
        model.load_state_dict(verified(path)["state_dict"])
        synthetic += evaluate(model, dev[:1] if args.smoke else dev, arm, "development", use_gyro)
        synthetic += evaluate(model, fit[:1] if args.smoke else fit, arm, "fit", use_gyro)
        if not args.smoke:
            real += real_eval(model, spec, arm, args.out, use_gyro)
        save_json(args.out / "synthetic_rows.json", synthetic)
        save_json(args.out / "real_rows.json", real)
        save_json(
            args.out / f"{arm}_integrity.json",
            dict(
                frozen_backbone_unchanged=True,
                frozen_denoiser_unchanged=True,
                allowed_backbone=allowed,
                denoiser_trust=float(model.post.trust.detach()),
            ),
        )
        del model, optimizers, groups, state, frozen, denoiser_before, result, loss, image
        torch.mps.empty_cache()
    save_json(
        args.out / "status.json",
        dict(complete=True, smoke=args.smoke, seconds=time.perf_counter() - start),
    )
    print("COMPLETE", flush=True)


if __name__ == "__main__":
    main()
