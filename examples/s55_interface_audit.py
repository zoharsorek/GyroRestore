#!/usr/bin/env python3
"""Read-only DRUNet input/output instrumentation on the fixed real calibration10."""

import json
from pathlib import Path

import numpy as np
import torch
from s36_mps_feasibility import ROOT, digest
from s37_recipe_isolation import save_json
from s47_joint_native import verified

from gyrorestore.unified import load_unified


def main():
    torch.set_num_threads(4)
    checkpoint = ROOT / "benchmarks/s54-staged-chain/full_842.pt"
    expected = json.loads(Path("reports/s54-staged-chain.json").read_text())["status"]["endpoints"][
        "full"
    ]["sha256"]
    model = load_unified(checkpoint, expected_sha256=expected, module_device="mps")
    captured = {}

    def hook(_, inputs, output):
        captured["input"] = inputs[0].detach().cpu().numpy()
        captured["output"] = output.detach().cpu().numpy()

    handle = model.post.denoiser.register_forward_hook(hook)
    rows = []
    spec = json.loads(Path("reports/s54-preregistration.json").read_text())
    with torch.no_grad():
        for scene in spec["real_calibration"]:
            item = verified(ROOT / f"benchmarks/s50-partial-joint-anchored/real-{scene}.pt")
            result = model(item)
            x = result["restored"].cpu().numpy()
            y = item["y"][None].numpy()
            h, w = x.shape[-2:]
            actual = captured["input"]
            expected_rgb = np.maximum(x, 0.001) ** (1 / 2.2)
            # torch.median uses the lower middle order statistic for even counts.
            jac = (np.maximum(y, 0.01) ** (1 / 2.2 - 1) / 2.2).ravel()
            middle = (jac.size - 1) // 2
            expected_sigma = np.clip(
                float(item["sigma_n"]) * np.partition(jac, middle)[middle], 1 / 255, 25 / 255
            )
            expected_linear = np.maximum(captured["output"][..., :h, :w], 0) ** 2.2
            rgb_error = float(np.abs(actual[:, :3, :h, :w] - expected_rgb).max())
            sigma_error = float(np.abs(actual[:, 3:] - expected_sigma).max())
            inverse_error = float(np.abs(result["denoised"].cpu().numpy() - expected_linear).max())
            assert rgb_error < 2e-6 and sigma_error < 2e-6 and inverse_error < 2e-6
            assert actual.shape[1] == 4 and actual.shape[-1] % 8 == actual.shape[-2] % 8 == 0
            rows.append(
                dict(
                    scene=scene,
                    rgb_conversion_max_error=rgb_error,
                    sigma_conversion_max_error=sigma_error,
                    inverse_max_error=inverse_error,
                    input_rgb_min=float(actual[:, :3].min()),
                    input_rgb_max=float(actual[:, :3].max()),
                    restored_negative_fraction=float((x < 0).mean()),
                    restored_below_floor_fraction=float((x < 0.001).mean()),
                    restored_above_one_fraction=float((x > 1).mean()),
                    sigma_linear=float(item["sigma_n"]),
                    sigma_gamma_255=float(actual[0, 3, 0, 0] * 255),
                )
            )
            print(rows[-1], flush=True)
    handle.remove()
    assert digest(checkpoint) == expected
    report = dict(
        checkpoint_sha256=expected,
        checkpoint_unchanged=True,
        rows=rows,
        scope="Only existing real calibration10; instrumentation, no tuning or training.",
        findings={
            "gamma": (
                "Power gamma2.2 forward/inverse verified; approximate display encoding, not "
                "exact piecewise sRGB."
            ),
            "colour": (
                "Real prep uses rawpy ColorSpace.raw with camera white balance; no explicit "
                "camera-RGB-to-sRGB matrix surrounds DRUNet. Gamma alone does not certify "
                "colour-space matching."
            ),
            "noise": (
                "Blind input sigma, not DNG NoiseProfile or estimated post-GDN residual "
                "noise. Median observed-image Jacobian, floor0.01, clamp1..25/255 differ from "
                "historical gB restored-image channel-mean Jacobian, floor0.001, mean after "
                "cap50/255."
            ),
            "range": (
                "Negative/small restored values floor to0.001 before gamma; no upper clamp or "
                "historical out-of-range pass-through in the denoised branch. That historical "
                "alternative was not established as an adopted fix."
            ),
            "constant_map": (
                "One normalized scalar is broadcast as channel4; no spatially varying map fed "
                "to the frozen prior."
            ),
        },
    )
    save_json(Path("reports/s55-interface-audit.json"), report)


if __name__ == "__main__":
    main()
