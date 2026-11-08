#!/usr/bin/env python3
"""Fixed diagnostic ablations plus raw-log and tensor audit of the unified pilot."""

import json
import statistics
from contextlib import contextmanager
from pathlib import Path

import torch
from s36_mps_feasibility import GDN, ROOT, digest, native_prediction
from s37_recipe_isolation import save_json
from s47_joint_native import verified
from s52_unified_train import build, mask_of

from gyrorestore import gyrodeblur
from gyrorestore.unified import load_unified, native_field


@contextmanager
def zero_output(layer):
    """Scope an inference removal without changing the saved model or caller state."""
    old = {k: v.detach().clone() for k, v in layer.state_dict().items()}
    try:
        with torch.no_grad():
            for p in layer.parameters():
                p.zero_()
        yield
    finally:
        layer.load_state_dict(old)


def measure(x, item):
    x = x.cpu()
    mask = mask_of(item, "cpu")
    target = item["sharp"][None]
    den = 3 * mask.sum()
    mse = ((x.clamp(0, 1) - target).square() * mask).sum() / den
    return dict(psnr=float(-10 * mse.log10()), l1=float(((x - target).abs() * mask).sum() / den))


def paired_summary(rows):
    base = {r["case"]: r for r in rows if r["arm"] == "full"}
    out = {}
    for arm in sorted({r["arm"] for r in rows}):
        group = [r for r in rows if r["arm"] == arm]
        ds = [r["psnr"] - base[r["case"]]["psnr"] for r in group]
        out[arm] = dict(
            mean_delta=statistics.mean(ds),
            median_delta=statistics.median(ds),
            improved=sum(v > 0 for v in ds),
            n=len(ds),
            mean_l1_delta=statistics.mean(r["l1"] - base[r["case"]]["l1"] for r in group),
        )
    return out


def audit_logs(source):
    rows = [
        json.loads(line) for line in (source / "unified_gyro_steps.jsonl").read_text().splitlines()
    ]
    order = json.loads((source / "order.json").read_text())
    assert [r["case"] for r in rows] == [r["case"] for r in order]
    return dict(
        steps=len(rows),
        unique_contents=len({r["case"] for r in rows}),
        pool_examples=421,
        sampled_examples=len({r["index"] for r in order}),
        trust_first=rows[0]["trust"],
        trust_last=rows[-1]["trust"],
        trust_increasing_steps=sum(
            b["trust"] > a["trust"] for a, b in zip(rows[:-1], rows[1:], strict=True)
        ),
        gradient_groups={
            k: dict(
                median_norm=statistics.median(r["norms"][k] for r in rows),
                clipped_steps=sum(r["norms"][k] > 1 for r in rows),
            )
            for k in rows[0]["norms"]
        },
        field_to_final_image_loss_median=statistics.median(
            0.05 * r["field"] / r["image"] for r in rows
        ),
        loss_rows_are_different_examples=True,
        source_sha256=digest(source / "unified_gyro_steps.jsonl"),
    )


@torch.no_grad()
def main():
    torch.set_num_threads(4)
    spec = json.loads(Path("reports/s53-component-audit-plan.json").read_text())
    source = ROOT / "benchmarks/s52-unified-native"
    out = ROOT / "benchmarks/s53-component-audit"
    out.mkdir(exist_ok=False)
    save_json(out / "plan.json", spec)
    path = source / "unified_gyro_last.pt"
    model = load_unified(path, expected_sha256=digest(path), module_device="mps")
    assert digest(path) == path.with_name(path.name + ".sha256").read_text().split()[0]
    original = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    initial = build()
    changes = {}
    for name in ("recipe", "pma", "restorer", "post.denoiser", "post.refiner", "post.trust"):
        keys = [k for k in original if k == name or k.startswith(name + ".")]
        state = initial.state_dict()
        changed = [k for k in keys if not torch.equal(original[k], state[k].cpu())]
        changes[name] = dict(
            tensors=len(keys),
            changed_tensors=len(changed),
            changed_names=changed,
            delta_l2=float(sum((original[k] - state[k].cpu()).square().sum() for k in keys).sqrt()),
        )
    del initial
    torch.mps.empty_cache()
    published = gyrodeblur.load_network(GDN).state_dict()
    backbone_original = {k: v.clone() for k, v in model.restorer.state_dict().items()}
    items = [
        verified(ROOT / f"benchmarks/s45-broader-pilot-canonical/case-{c}.pt")[0]
        for c in spec["cases"]
    ]
    rows = []
    for item in items:
        case = int(item["case"])
        oracle = native_field(item, native_prediction(item["recipe"]))
        for arm in spec["fixed_ablations"]:
            if arm == "recipe_off":
                with zero_output(model.recipe.out):
                    r = model(item)
            elif arm == "pma_off":
                with zero_output(model.pma.residual[-1]):
                    r = model(item)
            elif arm == "both_off":
                with zero_output(model.recipe.out), zero_output(model.pma.residual[-1]):
                    r = model(item)
            elif arm == "published_backbone":
                model.restorer.load_state_dict(published)
                try:
                    r = model(item)
                finally:
                    model.restorer.load_state_dict(backbone_original)
            else:
                r = model(item)
            row = dict(
                case=case,
                arm=arm,
                **measure(r["final"], item),
                field_mae=float((r["field"] - oracle).abs().mean()),
                pma_abs_mean=float(r["delta"].abs().mean()),
                pma_abs_max=float(r["delta"].abs().max()),
            )
            rows.append(row)
            if arm == "full":
                for stage in ("restored", "blended"):
                    rows.append(dict(case=case, arm=stage, **measure(r[stage], item)))
                restored = r["restored"].to("mps")
                for alpha in spec["denoiser_trust_profile"]:
                    z = restored + alpha * (r["denoised"] - restored)
                    rows.append(
                        dict(
                            case=case, arm=f"trust_{alpha}", **measure(model.post.refiner(z), item)
                        )
                    )
            save_json(out / "rows.json", rows)
            print(case, arm, row["psnr"], flush=True)
    assert all(torch.equal(original[k], v.cpu()) for k, v in model.state_dict().items())
    report = dict(
        plan=spec,
        training_log=audit_logs(source),
        tensor_changes=changes,
        summary=paired_summary(rows),
        checkpoint_sha256=digest(path),
        model_unchanged=True,
        artifacts=str(out),
    )
    save_json(out / "summary.json", report)
    save_json(Path("reports/s53-component-audit.json"), report)
    print("COMPLETE", flush=True)


if __name__ == "__main__":
    main()
