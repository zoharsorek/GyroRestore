"""Full-frame real monitor comparison: tighter frozen eight-stage vs first/old/GDN."""

import argparse
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from r_factorial import AXES
from r_gyroblur_real import FLOOR, encode, load
from s37_recipe_isolation import save_json
from s50_real_development import metrics
from s58_sampling import geometry
from s67_bundle import sha256
from s70_controls import monitor_ids, stage_one_matches
from s_fair_eval import light_y

from gyrorestore.drunet import COLOR_CHECKPOINT_SHA256, gamma_denoise, load_drunet
from gyrorestore.operator import MotionBlur
from gyrorestore.pnp import blind_sigma, restore_pnp

ROOT = Path("../artifacts/real-development-stages-v1")
DATA = Path("data/GyroBlur-Real-prep")
OLD = Path("/Volumes/PortableSSD/Zohar Research/benchmarks/r20-gallery")
WEIGHTS = Path("../weights/drunet_color.pth")


def prepare():
    assert np.array_equal(AXES, np.diag([1.0, -1.0, -1.0]))
    ROOT.mkdir(exist_ok=False, parents=True)
    splits = json.loads(Path("reports/gbr-splits.json").read_text())
    scenes = monitor_ids(splits)
    sources = [
        Path(__file__),
        Path("examples/s70_controls.py"),
        Path("tests/test_s70.py"),
        Path("examples/s58_sampling.py"),
        Path("examples/r_gyroblur_real.py"),
        Path("examples/r_factorial.py"),
        Path("examples/s_fair_eval.py"),
        *[Path("src/gyrorestore") / n for n in ["operator.py", "solver.py", "drunet.py", "pnp.py"]],
    ]
    plan = dict(
        scenes=scenes,
        scope="All20 previously used real monitor scenes only; "
        "69 sealed and10 calibration scenes untouched. No sharp real GT; no PSNR.",
        arms=["input", "gdn_cached", "old_eight", "one_tight", "eight_tight"],
        comparison="Full1000x760 frames. New1 is exactly the first stage of new8 "
        "(same starting sigma/rho and initialization). Old gallery already used8 "
        "stages; this is not a newly introduced iteration method.",
        operator="Existing analytic gyro homographies, fixed AXES diag[1,-1,-1], "
        "K_S22/4, existing pose_count/exposure integration; no RecipeNet/PMA/refiner/GDN training.",
        likelihood="Fixed geometric support intersect input-derived light_y exclusion "
        "(>=0.98 any RGB channel, dilation3px). H geometric support stays unchanged.",
        noise="Same max(blind wavelet estimate on support,7.65/255) as previous gallery.",
        restorer="8-stage DPIR49/255->noise, CG cap1500, rtol1e-6, unwhitened equations; "
        "frozen released colour DRUNet, same gamma2.2/Jacobian wrapper, sigma_map=False.",
        selection="No S69 regularization arm passed all gates; no failed floor is promoted. "
        "Preserve tight baseline only; no tuning by real outputs or NR metrics.",
        evaluation="Same B6 gamma/uint8 truncation encoding for all. Recompute TopIQ-NR "
        "KonIQ(higher) and NIQE-MATLAB(lower) using local pinned weights; descriptive, "
        "not ground-truth quality or proof of superiority. Inspect all20 and fixed prior crops.",
        crops=json.loads(Path("reports/s24-t1/r20_crops.json").read_text()),
        ringing_regions={"002": [150, 120], "053": [120, 240], "089": [180, 104]},
        source_sha256={str(p): sha256(p) for p in sources},
        split_sha256=sha256("reports/gbr-splits.json"),
        weights_sha256=sha256(WEIGHTS),
        cached_gdn_note="Byte-for-byte existing published-weight GDN gallery outputs; "
        "generation path documented by examples/r_gallery.py. Baseline not regenerated.",
        sources={},
    )
    assert plan["weights_sha256"] == COLOR_CHECKPOINT_SHA256
    (ROOT / "source").mkdir()
    for p in sources + [Path("examples/r_gallery.py")]:
        shutil.copy2(p, ROOT / "source" / p.name)
    cache = Path.home() / ".cache/torch/hub/checkpoints"
    plan["metric_weight_sha256"] = {
        str(cache / n): sha256(cache / n)
        for n in ["niqe_modelparameters.mat", "cfanet_nr_koniq_res50-9a73138b.pth"]
    }
    for scene in scenes:
        folder = ROOT / scene
        folder.mkdir()
        _, y = load(DATA, scene, "cpu")
        reference = np.array(Image.open(OLD / f"{scene}_blurry.png").convert("RGB"))
        assert np.array_equal(encode(y), reference), f"input mismatch:{scene}"
        for suffix, name in [("blurry", "input"), ("ours", "old_eight"), ("b6", "gdn_cached")]:
            src = OLD / f"{scene}_{suffix}.png"
            shutil.copy2(src, folder / f"{name}.png")
            plan["sources"][str(src)] = sha256(src)
        for ext in ["png", "json"]:
            p = DATA / f"{scene}.{ext}"
            plan["sources"][str(p)] = sha256(p)
    save_json(ROOT / "plan.json", plan)
    save_json(Path("reports/s70-real-development-plan.json"), plan)
    print("PREPARED20 monitor scenes", flush=True)


@torch.no_grad()
def run(scene):
    torch.set_num_threads(4)
    plan = json.loads((ROOT / "plan.json").read_text())
    assert scene in plan["scenes"] and scene in monitor_ids(
        json.loads(Path("reports/gbr-splits.json").read_text())
    )
    assert all(sha256(p) == h for p, h in plan["source_sha256"].items())
    assert sha256("reports/gbr-splits.json") == plan["split_sha256"]
    assert torch.backends.mps.is_available()
    folder = ROOT / scene
    if (folder / "restoration.json").exists():
        row = json.loads((folder / "restoration.json").read_text())
        assert sha256(folder / "outputs.pt") == row["outputs_sha256"]
        print("SKIP", scene, flush=True)
        return
    meta, y = load(DATA, scene, "cpu")
    assert all(
        sha256(DATA / f"{scene}.{ext}") == plan["sources"][str(DATA / f"{scene}.{ext}")]
        for ext in ["png", "json"]
    )
    h, w, n = geometry(meta)
    op = MotionBlur(
        h.float().to("mps"), w.float().to("mps"), (1000, 760), cache_entries=160_000_000
    )
    support = op.mask.cpu() & ~torch.from_numpy(light_y(y.permute(1, 2, 0)))
    sigma = max(blind_sigma(y.permute(1, 2, 0).numpy(), support.numpy()), FLOOR)
    assert stage_one_matches(sigma)
    torch.save(
        dict(
            y=y,
            poses=h.float(),
            masses=w.float(),
            geometric_support=op.mask.cpu(),
            data_support=support,
            sigma=sigma,
            meta=meta,
        ),
        folder / "inputs.pt",
    )
    dru = load_drunet(WEIGHTS, expected_sha256=COLOR_CHECKPOINT_SHA256, channels=3, device="mps")
    stages = []

    def denoise(x, s):
        z = gamma_denoise(dru, x, s, sigma_map=False)
        stages.append(dict(solved=x.cpu(), denoised=z.cpu(), linear_sigma=s))
        print("STAGE", scene, len(stages), flush=True)
        return z

    tick = time.perf_counter()
    observed = y.to("mps")
    result = restore_pnp(
        observed,
        op.forward,
        op.adjoint,
        denoise,
        noise_sigma=sigma,
        mask=support.to("mps")[None].expand_as(observed),
        stages=8,
        cg_steps=1500,
        rtol=1e-6,
    )
    torch.mps.synchronize()
    seconds = time.perf_counter() - tick
    solves = [
        dict(iterations=s.iterations, converged=s.converged, true_residual_norm=s.residual_norm)
        for s in result.solves
    ]
    for stage, stats in zip(stages, solves, strict=True):
        stage["solve"] = stats
    torch.save(
        dict(one_tight=stages[0]["denoised"], eight_tight=result.image.cpu(), stages=stages),
        folder / "outputs.pt",
    )
    for arm, image in [("one_tight", stages[0]["denoised"]), ("eight_tight", result.image.cpu())]:
        Image.fromarray(encode(image)).save(folder / f"{arm}.png")
    save_json(
        folder / "restoration.json",
        dict(
            scene=scene,
            sigma=sigma,
            poses=n,
            seconds=seconds,
            support_pixels=int(support.sum()),
            solves=solves,
            inputs_sha256=sha256(folder / "inputs.pt"),
            outputs_sha256=sha256(folder / "outputs.pt"),
            all_converged=all(s["converged"] for s in solves),
        ),
    )
    print("COMPLETE", scene, seconds, "converged", all(s["converged"] for s in solves), flush=True)


@torch.no_grad()
def score():
    torch.set_num_threads(4)
    plan = json.loads((ROOT / "plan.json").read_text())
    assert all(sha256(p) == h for p, h in plan["metric_weight_sha256"].items())
    scorers = metrics()
    for scene in plan["scenes"]:
        folder = ROOT / scene
        out = folder / "scores.json"
        if out.exists():
            continue
        rows = {}
        for arm in plan["arms"]:
            path = folder / f"{arm}.png"
            pixels = np.array(Image.open(path).convert("RGB"), dtype=np.float32) / 255
            t = torch.from_numpy(pixels).permute(2, 0, 1)[None]
            rows[arm] = dict(
                sha256=sha256(path), **{name: float(f(t)) for name, f in scorers.items()}
            )
        save_json(out, dict(scene=scene, arms=rows))
        print("SCORED", scene, flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--prepare", action="store_true")
    parser.add_argument("--all", action="store_true")
    parser.add_argument("--score", action="store_true")
    parser.add_argument("--scene")
    args = parser.parse_args()
    if args.prepare:
        prepare()
    elif args.all:
        plan = json.loads((ROOT / "plan.json").read_text())
        for scene in plan["scenes"]:
            print("RUN", scene, flush=True)
            with (ROOT / f"{scene}.log").open("a") as log:
                p = subprocess.run(
                    [sys.executable, __file__, "--scene", scene],
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    check=False,
                )
            if p.returncode:
                raise RuntimeError(f"scene failed; retained log:{scene}")
            print("FINISHED", scene, flush=True)
    elif args.score:
        score()
    else:
        run(args.scene)


if __name__ == "__main__":
    main()
