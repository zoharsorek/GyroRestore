#!/usr/bin/env python3
"""Training-only fitting of the diagnosed slow scalar, with all network weights frozen."""

import json
import random
from pathlib import Path

import torch
from s36_mps_feasibility import ROOT, digest
from s37_recipe_isolation import save_json, sidecar
from s41_component_ablation import load_samples
from s47_joint_native import verified
from s52_unified_train import evaluate, image_l1, real_eval

from gyrorestore.unified import load_unified


def fit_trust(post, cache, steps=128):
    """Only the bounded scalar is optimized; cached stage tensors have no graph."""
    post.requires_grad_(False)
    post.trust.requires_grad_(True)
    opt = torch.optim.Adam([post.trust], lr=0.01)
    rng = random.Random(53)
    order, rows = [], []
    while len(order) < steps:
        ids = list(range(len(cache)))
        rng.shuffle(ids)
        order.extend(ids)
    for step, i in enumerate(order[:steps]):
        x, denoised, item = cache[i]
        opt.zero_grad(set_to_none=True)
        final = post.refiner(x + post.trust * (denoised - x))
        loss = image_l1(final, item)
        assert torch.isfinite(loss)
        loss.backward()
        grad = float(post.trust.grad)
        assert torch.isfinite(post.trust.grad)
        opt.step()
        with torch.no_grad():
            post.trust.clamp_(0, 1)
        rows.append(
            dict(
                step=step,
                case=int(item["case"]),
                loss=float(loss.detach()),
                trust=float(post.trust.detach()),
                gradient=grad,
            )
        )
    post.requires_grad_(False)
    return rows


def main():
    torch.set_num_threads(4)
    source = ROOT / "benchmarks/s52-unified-native"
    out = ROOT / "benchmarks/s53-trust-fit"
    out.mkdir(exist_ok=False)
    plan = json.loads(Path("reports/s53-trust-fit-plan.json").read_text())
    save_json(out / "plan.json", plan)
    path = source / "unified_gyro_last.pt"
    payload = verified(path)
    model = load_unified(path, expected_sha256=digest(path), module_device="mps")
    items = load_samples(ROOT / "benchmarks/s40-multi-corruption")["fit"]
    assert len(items) == 16
    spec = json.loads((source / "protocol.json").read_text())
    assert not {int(i["case"]) for i in items} & set(spec["development"])
    cache = []
    with torch.no_grad():
        for it in items:
            result = model(it)
            cache.append((result["restored"].to("mps"), result["denoised"], it))
    rows = fit_trust(model.post, cache)
    save_json(out / "fit_rows.json", rows)
    del cache
    current = {k: v.cpu() for k, v in model.state_dict().items()}
    changed = [k for k in current if not torch.equal(current[k], payload["state_dict"][k])]
    assert changed == ["post.trust"], changed
    payload["state_dict"] = current
    payload["postfit"] = plan
    dest = out / "trust_fitted.pt"
    torch.save(payload, dest)
    sidecar(dest)
    model.load_state_dict(verified(dest)["state_dict"])
    dev = [
        verified(ROOT / f"benchmarks/s45-broader-pilot-canonical/case-{c}.pt")[0]
        for c in spec["development"]
    ]
    synthetic = evaluate(model, dev, "trust_fitted", "development")
    save_json(out / "synthetic_rows.json", synthetic)
    real = real_eval(model, spec, "trust_fitted", out)
    save_json(out / "real_rows.json", real)
    save_json(
        out / "status.json",
        dict(
            complete=True,
            changed=changed,
            final_trust=float(model.post.trust),
            source_sha256=digest(path),
            checkpoint_sha256=digest(dest),
        ),
    )
    print("COMPLETE", float(model.post.trust), flush=True)


if __name__ == "__main__":
    main()
