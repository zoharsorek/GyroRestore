#!/usr/bin/env python3
"""§50 matched limited gyro-backbone tuning and real-development comparison."""

import argparse
import copy
import json
import math
import signal
import time
from pathlib import Path

import torch
from s36_mps_feasibility import CHAIN, GDN, ROOT, digest, native_prediction
from s37_recipe_isolation import initialized_head, save_json, sidecar
from s41_component_ablation import load_samples
from s47_joint_native import balanced_order, expand_training, field, image_loss, verified

from gyrorestore import gyrodeblur, kernel_set
from gyrorestore.native_adapter import NativePMA

CONFIG = {
    "steps": 458,
    "module_lr": 1e-4,
    "backbone_lr": 1e-5,
    "field_weight": 0.05,
    "clip": 1.0,
    "detail": True,
    "seed": 0,
}


def tunable(name):
    return name.startswith(("intro_gyro.", "gyro_refine_blks.")) or (
        name.startswith("gyro_deblurring_blks.")
        and (".conv_deform.offset_conv." in name or ".conv_deform.modulator_conv." in name)
    )


def configure_backbone(model, enabled):
    model.eval().requires_grad_(False)
    names = []
    for name, p in model.named_parameters():
        if enabled and tunable(name):
            p.requires_grad_(True)
            names.append(name)
    return names


def grid_sets(h, shape, grid):
    yy, xx = torch.meshgrid(
        *[
            torch.arange(c, dtype=h.dtype) * (n / c) + (n / c - 1) / 2
            for n, c in zip(shape, grid, strict=True)
        ],
        indexing="ij",
    )
    p = torch.stack([xx.flatten(), yy.flatten(), torch.ones(xx.numel(), dtype=h.dtype)])
    q = h @ p
    return (q[:, :2] / q[:, 2:] - p[:2]).permute(2, 0, 1)


def native(item, pred):
    case = None if item.get("case") is None else int(item["case"])
    result = kernel_set.native_field(
        item["geometry"], case, *map(int, item["box"]), tuple(item["y"].shape[-2:]), pred
    )[None]
    if "native_anchor" in item:
        result = result - item["native_zero"] + item["native_anchor"]
    return result


def adapted(head, pma, item):
    pred, _ = head.with_scale(*(item[k][None].to("mps") for k in ("inputs_h", "sigma_n", "gyro")))
    pred = native_prediction(pred)[0]
    pma_device = next(pma.parameters()).device
    f = native(item, pred).to(pma_device)
    h, t, mass = kernel_set.trajectory(item["geometry"], pred, pred.new_tensor(1.0))
    shape = tuple(item["y"].shape[-2:])
    grid = tuple(math.ceil(n / 32) for n in shape)
    delta = pma(
        grid_sets(h, shape, grid)[None].float().to(pma_device),
        t[None].float().to(pma_device),
        mass[None].float().to(pma_device),
        item["y"][None].to(pma_device),
        f,
        grid,
    )
    return (f + delta).cpu(), pred.cpu(), delta.cpu()


def init_modules():
    head = initialized_head()
    torch.nn.init.zeros_(head.out.weight)
    torch.nn.init.zeros_(head.out.bias)
    return head.to("mps"), NativePMA(detail=True).to("mps")


@torch.no_grad()
def synthetic(backbone, head, pma, items, arm, split):
    rows = []
    for item in items:
        f = native(item, torch.zeros(10)) if head is None else adapted(head, pma, item)[0]
        _, x, mask = image_loss(backbone, item, f)
        mse = ((x.clamp(0, 1) - item["sharp"][None]).square() * mask).sum() / (3 * mask.sum())
        oracle = native(item, native_prediction(item["recipe"]))
        rows.append(
            {
                "arm": arm,
                "split": split,
                "case": int(item["case"]),
                "psnr": float(-10 * mse.log10()),
                "field_mae": float((f - oracle).abs().mean()),
            }
        )
    return rows


def main():
    from s50_real_development import evaluate_real, prepare_real

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--resume-preparation", action="store_true")
    args = parser.parse_args()
    if args.resume_preparation:
        assert not list(args.out.glob("*_steps.jsonl")), "cannot resume training with this option"
    args.out.mkdir(parents=True, exist_ok=args.resume_preparation)
    started = time.perf_counter()

    def timeout(*_):
        raise TimeoutError("§50 two-hour cap")

    signal.signal(signal.SIGALRM, timeout)
    signal.alarm(7200)
    torch.set_num_threads(4)
    assert torch.backends.mps.is_available()
    save_json(
        args.out / "config.json",
        CONFIG | {"gdn_sha256": digest(GDN), "recipe_sha256": digest(CHAIN)},
    )
    for source in [
        Path(__file__),
        Path("examples/s50_real_development.py"),
        Path("src/gyrorestore/native_adapter.py"),
        Path("docs/019-hypernet-draft.md"),
    ]:
        target = args.out / source.name
        target.write_bytes(source.read_bytes())
        sidecar(target)
    real = prepare_real(args.out)
    published = gyrodeblur.load_network(GDN)
    original = {k: v.clone() for k, v in published.state_dict().items()}
    # Measure current frozen model on real development BEFORE any new training.
    prior = verified(ROOT / "benchmarks/s49-detail-joint-native/image_last.pt")
    old_head, old_pma = init_modules()
    old_head.load_state_dict(prior["recipe"])
    old_pma.load_state_dict(prior["pma"])
    real_rows = evaluate_real(published, None, None, real, "published", args.out)
    real_rows += evaluate_real(published, old_head, old_pma, real, "prior_s49", args.out)
    save_json(args.out / "real_rows.json", real_rows)
    del old_head, old_pma
    source = ROOT / "benchmarks/s45-broader-pilot-canonical"
    selection = json.loads((source / "selection.json").read_text())
    train = load_samples(ROOT / "benchmarks/s40-multi-corruption")["multi"]
    for c in selection["added"]:
        train.extend(verified(source / f"case-{c}.pt"))
    fit = train[::24]
    manifest = expand_training(train, selection)
    expected = json.loads(
        (ROOT / "benchmarks/s49-detail-joint-native/additional_training.json").read_text()
    )
    assert manifest == expected and len(train) == 421
    save_json(args.out / "additional_training.json", manifest)
    dev = [it for c in selection["new_dev"] for it in verified(source / f"case-{c}.pt")]
    assert not ({int(it["case"]) for it in train} & {int(it["case"]) for it in dev})
    with torch.no_grad():
        bases = [field(it, torch.zeros(10)) for it in train]
        targets = [field(it, native_prediction(it["recipe"])) for it in train]
    rows = synthetic(published, None, None, fit, "published", "fit")
    rows += synthetic(published, None, None, dev, "published", "development")
    stream = balanced_order(train, CONFIG["steps"])
    save_json(args.out / "order.json", stream)
    changes = {}
    for arm in ("backbone", "joint", "frozen"):
        backbone = copy.deepcopy(published)
        names = configure_backbone(backbone, arm != "frozen")
        selected = [p for p in backbone.parameters() if p.requires_grad]
        head, pma = (None, None) if arm == "backbone" else init_modules()
        module_params = [] if head is None else list(head.parameters()) + list(pma.parameters())
        opts = []
        if selected:
            opts.append((torch.optim.Adam(selected, lr=CONFIG["backbone_lr"]), selected))
        if module_params:
            opts.append((torch.optim.Adam(module_params, lr=CONFIG["module_lr"]), module_params))
        save_json(
            args.out / f"{arm}_trainable.json",
            {
                "names": names,
                "backbone_parameters": sum(p.numel() for p in selected),
                "module_parameters": sum(p.numel() for p in module_params),
            },
        )
        with (args.out / f"{arm}_steps.jsonl").open("w") as fh:
            for step, i in enumerate(stream):
                for opt, _ in opts:
                    opt.zero_grad(set_to_none=True)
                f = bases[i] if head is None else adapted(head, pma, train[i])[0]
                img, _, _ = image_loss(backbone, train[i], f)
                fld = (f - targets[i]).abs().mean()
                loss = img if head is None else img + CONFIG["field_weight"] * fld
                loss.backward()
                norms = []
                for opt, params in opts:
                    norm = torch.nn.utils.clip_grad_norm_(params, CONFIG["clip"])
                    assert torch.isfinite(norm) and torch.isfinite(loss)
                    norms.append(float(norm))
                    opt.step()
                assert all(p.grad is None for p in backbone.parameters() if not p.requires_grad)
                fh.write(
                    json.dumps(
                        {
                            "step": step,
                            "image_l1": float(img.detach()),
                            "field_l1": float(fld.detach()),
                            "norms": norms,
                        }
                    )
                    + "\n"
                )
                if (step + 1) % 24 == 0:
                    fh.flush()
                    print(
                        f"TRAIN {arm} {step + 1}/458 elapsed={time.perf_counter() - started:.1f}s",
                        flush=True,
                    )
        sidecar(args.out / f"{arm}_steps.jsonl")
        changed = [k for k, v in backbone.state_dict().items() if not torch.equal(v, original[k])]
        assert set(changed) <= set(names)
        assert bool(changed) == bool(names)
        changes[arm] = {"changed": changed, "frozen_tensors_unchanged": True}
        path = args.out / f"{arm}_last.pt"
        torch.save(
            {
                "backbone": backbone.state_dict(),
                "recipe": None
                if head is None
                else {k: v.cpu() for k, v in head.state_dict().items()},
                "pma": None if pma is None else {k: v.cpu() for k, v in pma.state_dict().items()},
                "config": CONFIG,
            },
            path,
        )
        sidecar(path)
        rows += synthetic(backbone, head, pma, fit, arm, "fit")
        rows += synthetic(backbone, head, pma, dev, arm, "development")
        real_rows += evaluate_real(backbone, head, pma, real, arm, args.out)
        save_json(args.out / "synthetic_rows.json", rows)
        save_json(args.out / "real_rows.json", real_rows)
        save_json(args.out / "state_changes.json", changes)
        del backbone, head, pma, opts, module_params, selected
    assert digest(GDN) == gyrodeblur.CHECKPOINT_SHA256
    save_json(
        args.out / "status.json",
        {
            "complete": True,
            "seconds": time.perf_counter() - started,
            "published_checkpoint_unchanged": True,
            "only_allowlisted_backbone_tensors_changed": True,
        },
    )
    print("COMPLETE", flush=True)


if __name__ == "__main__":
    main()
