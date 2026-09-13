"""Matched-mask post-selection controls for the frozen Protocol 007 pilot."""

import json
from pathlib import Path

import torch

from gyrorestore.drunet import GRAY_CHECKPOINT_SHA256, denoise, load_drunet
from gyrorestore.intake import sha256
from gyrorestore.ircnn import CHECKPOINT_SHA256, load_stages
from gyrorestore.operator import MotionBlur
from gyrorestore.penalty import PenaltyHQS
from gyrorestore.penalty_study import CONFIG, evaluate, pairs
from gyrorestore.pnp import restore_pnp, schedule


def run(selected, ircnn_checkpoint, dpir_checkpoint, output, *, shared_multiplier, device="mps"):
    """No selection here: supply the previously validation-selected scalar checkpoint."""
    state = torch.load(selected, weights_only=True, map_location="cpu")
    if state["config"] != CONFIG or state["checkpoint_sha256"] != CHECKPOINT_SHA256:
        raise ValueError("selected scalar checkpoint does not match the frozen pilot")
    model = PenaltyHQS(
        load_stages(
            ircnn_checkpoint, schedule(CONFIG["noise_sigma"], CONFIG["stages"])[1], device=device
        ),
        noise_sigma=CONFIG["noise_sigma"],
        cg_steps=CONFIG["cg_steps"],
    ).to(device)
    with torch.no_grad():
        model.theta.copy_(state["theta"].to(device))
    denoiser = load_drunet(dpir_checkpoint, expected_sha256=GRAY_CHECKPOINT_SHA256, device=device)
    data = pairs(CONFIG["evaluation_seeds"], device)
    normal, zero, shuffled = [], [], []
    for index, (seed, observed, sharp, op) in enumerate(data):
        wrong = data[(index + 1) % len(data)][-1]
        common = op.mask & wrong.mask
        for collection, poses, weights in [
            (normal, op.homographies, op.weights),
            (zero, torch.eye(3, device=device)[None], torch.ones(1, device=device)),
            (shuffled, wrong.homographies, wrong.weights),
        ]:
            collection.append(
                (seed, observed, sharp, MotionBlur(poses, weights, op.shape, mask=common))
            )

    def dpir(observed, op, **kwargs):
        result = restore_pnp(
            observed,
            op.forward,
            op.adjoint,
            lambda x, sigma: denoise(denoiser, x, sigma),
            noise_sigma=CONFIG["noise_sigma"],
            stages=CONFIG["stages"],
            cg_steps=CONFIG["cg_steps"],
            mask=op.mask[None],
        )
        if not all(s.converged for s in result.solves):
            raise RuntimeError("DPIR control solve did not converge")
        return result.image, [
            {k: v for k, v in vars(s).items() if k != "image"} for s in result.solves
        ]

    results = {
        "ircnn_fixed": evaluate(model, normal, multiplier=1),
        "ircnn_shared": evaluate(model, normal, multiplier=shared_multiplier),
        "ircnn_learned": evaluate(model, normal),
        "ircnn_no_gyro": evaluate(model, zero),
        "ircnn_shuffled_gyro": evaluate(model, shuffled),
        "dpir": evaluate(dpir, normal),
    }
    report = {
        "scope": "four procedural evaluation draws; common mask across every control",
        "device": device,
        "selected_sha256": sha256(selected),
        "shared_multiplier": shared_multiplier,
        "results": results,
        "mask_fraction": {str(row[0]): float(row[-1].mask.float().mean()) for row in normal},
    }
    with Path(output).open("x") as stream:
        stream.write(json.dumps(report, indent=2, allow_nan=False) + "\n")
    return report
