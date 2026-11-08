#!/usr/bin/env python3
"""§38 one-frame positive controls; no generalization or image-quality selection."""

from __future__ import annotations

import argparse
import copy
import time
from pathlib import Path

import torch
from s36_mps_feasibility import ACTIVE, CHAIN, GDN, ROOT, digest, forward
from s37_recipe_isolation import initialized_head, save_json, sidecar

from gyrorestore import gyrodeblur


def agrees(ad, fd):
    return abs(ad - fd) <= 1e-5 + 0.05 * max(abs(ad), abs(fd))


def exact_bias(target):
    if not bool((target.abs() < 3).all()):
        raise ValueError("Target outside open output range")
    return 3 * torch.atanh(target / 3)


def branch_norms(loss, head):
    named = tuple(head.named_parameters())
    grads = torch.autograd.grad(loss, [p for _, p in named], retain_graph=True, allow_unused=True)
    result = {}
    for (name, _), grad in zip(named, grads, strict=True):
        branch = name.split(".")[0]
        row = result.setdefault(branch, {"squared_norm": 0.0, "disconnected_tensors": 0})
        if grad is None:
            row["disconnected_tensors"] += 1
        else:
            if not torch.isfinite(grad).all():
                raise ValueError("Nonfinite gradient")
            row["squared_norm"] += float(grad.square().sum())
    for row in result.values():
        row["norm"] = row.pop("squared_norm") ** 0.5
    return result


def metrics(head, item):
    with torch.no_grad():
        result = forward(head, None, item, "cpu", "cpu")
    return {
        "mse": float(result["mse"]),
        "cal": float(result["cal"]),
        "active_errors": (result["pred"][0] - item["recipe"])[list(ACTIVE)].tolist(),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(4)
    tick = time.perf_counter()
    source = ROOT / "benchmarks/s37-recipe-isolation/samples.pt"
    checksum = digest(source)
    assert checksum == source.with_name(source.name + ".sha256").read_text().split()[0]
    item = torch.load(source, map_location="cpu", weights_only=False)["fit"][0]
    assert int(item["case"]) == 4541
    config = {"case": 4541, "steps": 500, "lr": 5e-4, "clip": 1, "threads": 4}
    save_json(args.out / "config.json", config)
    for path in (
        Path(__file__),
        Path(__file__).with_name("s36_mps_feasibility.py"),
        Path(__file__).with_name("s37_recipe_isolation.py"),
        Path(__file__).parents[1] / "docs/019-hypernet-draft.md",
    ):
        dest = args.out / path.name
        dest.write_bytes(path.read_bytes())
        sidecar(dest)
    head = initialized_head().eval()
    backbone = gyrodeblur.load_network(GDN).eval().requires_grad_(False)
    original = {k: v.clone() for k, v in backbone.state_dict().items()}
    report = {
        "samples_sha256": checksum,
        "gdn_sha256": digest(GDN),
        "chain_sha256": digest(CHAIN),
        "torch": torch.__version__,
        "initial": metrics(head, item),
    }
    result = forward(head, backbone, item, "cpu", "cpu")
    audit = {}
    derivatives = {}
    for key in ("cal", "image"):
        derivatives[key] = torch.autograd.grad(result[key], head.out.bias, retain_graph=True)[
            0
        ].detach()
        audit[key] = {"branches": branch_norms(result[key], head), "differences": []}
    del result
    for key in ("cal", "image"):
        ad = derivatives[key]
        for eps in (0.01, 0.005):
            for i in ACTIVE:
                bias = head.out.bias.detach().clone()
                values = []
                for sign in (1, -1):
                    with torch.no_grad():
                        head.out.bias.copy_(bias)
                        head.out.bias[i] += sign * eps
                        value = forward(
                            head, backbone if key == "image" else None, item, "cpu", "cpu"
                        )[key]
                        values.append(float(value))
                with torch.no_grad():
                    head.out.bias.copy_(bias)
                fd = (values[0] - values[1]) / (2 * eps)
                audit[key]["differences"].append(
                    {
                        "index": i,
                        "eps": eps,
                        "ad": float(ad[i]),
                        "fd": fd,
                        "agrees": agrees(float(ad[i]), fd),
                    }
                )
        print(f"gradient audit {key} complete", flush=True)
    report["audit"] = audit
    analytic = copy.deepcopy(head)
    with torch.no_grad():
        analytic.out.weight.zero_()
        analytic.out.bias.copy_(exact_bias(item["recipe"]))
    report["analytical_bias"] = metrics(analytic, item)
    for arm in ("cal", "mse"):
        candidate = copy.deepcopy(head).train()
        optimizer = torch.optim.Adam(candidate.parameters(), lr=config["lr"])
        trace = []
        for step in range(config["steps"]):
            optimizer.zero_grad(set_to_none=True)
            result = forward(candidate, None, item, "cpu", "cpu")
            result[arm].backward()
            norm = torch.nn.utils.clip_grad_norm_(candidate.parameters(), config["clip"])
            if not torch.isfinite(result[arm]) or not torch.isfinite(norm):
                raise ValueError("Nonfinite optimization")
            optimizer.step()
            trace.append(
                {
                    "step": step,
                    "loss": float(result[arm].detach()),
                    "mse": float(result["mse"].detach()),
                    "gradient_norm": float(norm),
                }
            )
        final = metrics(candidate.eval(), item)
        final["ratio"] = final["mse"] / report["initial"]["mse"]
        final["passed"] = final["ratio"] <= 0.10
        report[arm] = final
        save_json(args.out / f"{arm}_trace.json", trace)
        dest = args.out / f"{arm}_last.pt"
        torch.save(
            {
                "state_dict": candidate.state_dict(),
                "optimizer": optimizer.state_dict(),
                "config": config,
            },
            dest,
        )
        sidecar(dest)
        print(f"{arm}: {final}", flush=True)
    assert all(torch.equal(v, original[k]) for k, v in backbone.state_dict().items())
    assert all(p.grad is None for p in backbone.parameters())
    report["backbone_unchanged"] = True
    report["seconds"] = time.perf_counter() - tick
    save_json(args.out / "summary.json", report)
    print(f"Completed in {report['seconds']:.1f}s", flush=True)


if __name__ == "__main__":
    main()
