"""Fixed correct H: endpoint-controlled one/four/eight-stage frozen DRUNet comparison."""

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import torch
from PIL import Image
from r_gyroblur_real import encode
from s37_recipe_isolation import save_json
from s67_bundle import load_case, sha256
from s68_controls import ARMS, NOISE_SIGMA, masks, measures, observation

from gyrorestore.drunet import (
    COLOR_CHECKPOINT_SHA256,
    GAMMA,
    GAMMA_EPS,
    GAMMA_SIGMA_CAP,
    gamma_denoise,
    load_drunet,
)
from gyrorestore.operator import MotionBlur
from gyrorestore.pnp import restore_pnp, schedule

ROOT = Path("../artifacts/fixed-h-stage-comparison-v1")
BUNDLE = Path("../artifacts/forward-attribution-v1")
WEIGHTS = Path("../weights/drunet_color.pth")
KINDS = ["matched_clean", "matched_noise"]


def prepare():
    ROOT.mkdir(parents=True, exist_ok=False)
    manifest = json.loads((BUNDLE / "manifest.json").read_text())
    plan = dict(
        cases=list(map(int, manifest["cases"])),
        conditions=KINDS,
        arms=ARMS,
        operator="saved clean R1_81; same fixed float32 H for rendering and inversion",
        observations="MPS cached H(X); independent CPU Gaussian sigma0.005 on support only; "
        "seed68000+case, no clipping, saturation, original-Y mismatch or extra objects",
        algorithm_noise_sigma=NOISE_SIGMA,
        clean_noise_note="Same schedule sigma0.005 on both conditions isolates added noise. "
        "This is conservative regularization, not an optimal noiseless inversion.",
        schedules={
            name: dict(
                rhos=schedule(NOISE_SIGMA, **arm)[0].tolist(),
                linear_sigmas=schedule(NOISE_SIGMA, **arm)[1].tolist(),
            )
            for name, arm in ARMS.items()
        },
        schedule_note="Primary1/4/8 share terminal sigma/rho. Separate legacy1 uses start49/255. "
        "Stage count also changes continuation path; do not claim a pure count effect.",
        denoiser="checksum-verified released colour DRUNet; eval, frozen; gamma_denoise "
        "linear -> gamma2.2 -> linear; Jacobian sigma mean, cap50/255; sigma_map=False; "
        "GAMMA_EPS=0.001; no passthrough, no test-time augmentation",
        disabled=[
            "RecipeNet",
            "operator PMA",
            "descriptive PMA",
            "learned schedule predictor",
            "refiner",
            "GDN",
        ],
        solve=dict(cg_cap=1500, rtol=1e-5, cache_entries=50_000_000, gather_adjoint=False),
        scoring="central192 intersect 3x3-eroded fixed support; no photometric error screening; "
        "flat evaluation-only reference gradient RMS<=0.01",
        metrics=[
            "unclipped PSNR",
            "RGB RMSE",
            "Laplacian residual RMS",
            "flat-region error",
            "outside[0,1] fraction",
            "reblur RMS",
            "true CG residual/convergence",
            "runtime",
        ],
        interpretation="Laplacian/flat errors are artifact proxies, not a proof of absent ringing. "
        "Inspect raw CG and denoised stages with fixed display settings.",
        development_gate="All solves must converge; candidate multi-stage median PSNR gain "
        ">=0.3dB vs one_terminal in each condition, strong cases2515/3568 "
        "not worse by>0.1dB, and median flat Laplacian error must not increase. "
        "Visual artifacts still require review; retain failures.",
        limitations="Eight reused synthetic dev crops; original sharp may include pasted objects "
        "but all pixels here follow the same H. No real or sealed data/CBSD68, "
        "no training. This compares fixed DPIR schedules, not the trained chain's "
        "learned one-stage parameters or its refiner.",
        bundle_manifest_sha256=sha256(BUNDLE / "manifest.json"),
        bundle_case_records=manifest["cases"],
        weights_sha256=sha256(WEIGHTS),
        source_sha256={
            str(p): sha256(p)
            for p in [
                Path(__file__),
                Path("examples/s68_controls.py"),
                Path("tests/test_s68.py"),
                Path("src/gyrorestore/pnp.py"),
                Path("src/gyrorestore/operator.py"),
                Path("src/gyrorestore/solver.py"),
                Path("src/gyrorestore/drunet.py"),
            ]
        },
    )
    assert plan["weights_sha256"] == COLOR_CHECKPOINT_SHA256
    save_json(ROOT / "plan.json", plan)
    save_json(Path("reports/s68-fixed-h-plan.json"), plan)
    (ROOT / "source").mkdir()
    for path in plan["source_sha256"]:
        p = Path(path)
        (ROOT / "source" / p.name).write_bytes(p.read_bytes())
    print("PREPARED", ROOT, flush=True)


@torch.no_grad()
def run(case, kind):
    torch.set_num_threads(4)
    assert torch.backends.mps.is_available(), "MPS required for the registered experiment"
    plan = json.loads((ROOT / "plan.json").read_text())
    assert case in plan["cases"] and kind in KINDS
    assert sha256(BUNDLE / "manifest.json") == plan["bundle_manifest_sha256"]
    assert all(sha256(p) == h for p, h in plan["source_sha256"].items())
    folder = ROOT / str(case)
    folder.mkdir(exist_ok=True)
    done = folder / f"{kind}.json"
    if done.exists():
        report = json.loads(done.read_text())
        assert all(
            sha256(folder / arm["tensor_file"]) == arm["sha256"] for arm in report["arms"].values()
        )
        print("ALREADY_COMPLETE", case, kind, flush=True)
        return
    data = load_case(BUNDLE, case)
    record = data["operators"]["R1_81"]
    op = MotionBlur(
        record["poses"].to("mps"),
        record["masses"].to("mps"),
        record["shape"],
        mask=record["support"].to("mps"),
        cache_entries=50_000_000,
        gather_adjoint=False,
    )
    sharp = data["X"]
    started = time.perf_counter()
    exact = op.forward(sharp.to("mps")).cpu()
    torch.mps.synchronize()
    render_seconds = time.perf_counter() - started
    inputs_path = folder / "inputs.pt"
    if inputs_path.exists():
        inputs = torch.load(inputs_path, weights_only=True)
        assert torch.equal(inputs["observations"]["matched_clean"], exact)
    else:
        scopes = masks(sharp, record["support"])
        assert scopes["score"].sum() >= 30000
        inputs = dict(
            X=sharp,
            observations=dict(
                matched_clean=exact,
                matched_noise=observation(exact, record["support"], 68000 + case),
            ),
            scopes=scopes,
            operator=record,
            noise_seed=68000 + case,
            original_bundle_case_sha256=plan["bundle_case_records"][str(case)]["sha256"],
            render_cpu_stream_max_difference=float(
                (exact - data["predictions"]["R1_81"]).abs().max()
            ),
        )
        torch.save(inputs, inputs_path)
        for label, image in dict(sharp=sharp, **inputs["observations"]).items():
            Image.fromarray(encode(image[:, 96:288, 96:288])).save(folder / f"{label}.png")
    observed = inputs["observations"][kind].to("mps")
    dru = load_drunet(WEIGHTS, expected_sha256=COLOR_CHECKPOINT_SHA256, channels=3, device="mps")
    report = dict(
        case=case,
        kind=kind,
        inputs_sha256=sha256(inputs_path),
        render_seconds=render_seconds,
        arms={},
        input_metrics=measures(observed.cpu(), sharp, inputs["scopes"]),
    )
    support = op.mask[None].expand_as(observed)
    # Preflight the actual adjoint before an expensive solve; preserve discrepancy.
    probe = torch.randn(sharp.shape, generator=torch.Generator().manual_seed(17)).to("mps")
    residual = torch.randn(sharp.shape, generator=torch.Generator().manual_seed(18)).to("mps")
    lhs = float((op.forward(probe) * residual).sum())
    rhs = float((probe * op.adjoint(residual)).sum())
    report["adjoint_relative_error"] = abs(lhs - rhs) / max(1, abs(lhs), abs(rhs))
    assert report["adjoint_relative_error"] < 2e-4
    for name, settings in ARMS.items():
        stages = []
        arm_started = time.perf_counter()

        def denoiser(image, sigma, stages=stages, name=name):
            denoised = gamma_denoise(dru, image, sigma, sigma_map=False)
            solved_cpu, den_cpu = image.cpu(), denoised.cpu()
            gamma_sigma = (
                sigma / GAMMA * image.clamp_min(GAMMA_EPS).mean(0, keepdim=True) ** (1 / GAMMA - 1)
            )
            stages.append(
                dict(
                    solved=solved_cpu,
                    denoised=den_cpu,
                    linear_sigma=sigma,
                    gamma_sigma_mean=float(gamma_sigma.clamp(max=GAMMA_SIGMA_CAP).mean()),
                    gamma_sigma_cap_fraction=float((gamma_sigma > GAMMA_SIGMA_CAP).float().mean()),
                    solved_metrics=measures(solved_cpu, sharp, inputs["scopes"]),
                    denoised_metrics=measures(den_cpu, sharp, inputs["scopes"]),
                )
            )
            print(
                "STAGE",
                case,
                kind,
                name,
                len(stages),
                "PSNR",
                stages[-1]["denoised_metrics"]["score"]["psnr_unclipped"],
                flush=True,
            )
            return denoised

        result = restore_pnp(
            observed,
            op.forward,
            op.adjoint,
            denoiser,
            noise_sigma=NOISE_SIGMA,
            mask=support,
            cg_steps=plan["solve"]["cg_cap"],
            rtol=plan["solve"]["rtol"],
            **settings,
        )
        torch.mps.synchronize()
        elapsed = time.perf_counter() - arm_started
        for index, (stage, solve) in enumerate(zip(stages, result.solves, strict=True)):
            stage["solve"] = dict(
                iterations=solve.iterations,
                converged=solve.converged,
                true_residual_norm=solve.residual_norm,
            )
            for label in ["solved", "denoised"]:
                Image.fromarray(encode(stage[label][:, 96:288, 96:288])).save(
                    folder / f"{kind}_{name}_{index + 1:02d}_{label}.png"
                )
        output = result.image.cpu()
        reblur = float((op.forward(result.image) - observed)[:, op.mask].square().mean().sqrt())
        path = folder / f"{kind}_{name}.pt"
        torch.save(
            dict(
                output=output,
                stages=stages,
                settings=settings,
                noise_sigma=NOISE_SIGMA,
                elapsed_seconds=elapsed,
            ),
            path,
        )
        row = dict(
            tensor_file=path.name,
            sha256=sha256(path),
            elapsed_seconds=elapsed,
            metrics=measures(output, sharp, inputs["scopes"]),
            reblur_rms=reblur,
            stages=[
                {k: v for k, v in s.items() if k not in ["solved", "denoised"]} for s in stages
            ],
        )
        report["arms"][name] = row
        save_json(folder / f"{kind}.partial.json", report)
        print(
            "ARM_DONE",
            case,
            kind,
            name,
            "seconds",
            elapsed,
            "converged",
            all(s.converged for s in result.solves),
            flush=True,
        )
    save_json(done, report)
    print("COMPLETE", case, kind, flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--prepare", action="store_true")
    parser.add_argument("--all", action="store_true")
    parser.add_argument("--case", type=int)
    parser.add_argument("--kind", choices=KINDS)
    args = parser.parse_args()
    if args.prepare:
        prepare()
    elif args.all:
        plan = json.loads((ROOT / "plan.json").read_text())
        # Strong-blur sentinels first; every condition gets a fresh MPS process.
        cases = [2515, 3568] + [c for c in plan["cases"] if c not in [2515, 3568]]
        for case in cases:
            for kind in KINDS:
                log = ROOT / f"{case}-{kind}.log"
                with log.open("a") as stream:
                    print("RUN", case, kind, flush=True)
                    result = subprocess.run(
                        [sys.executable, __file__, "--case", str(case), "--kind", kind],
                        stdout=stream,
                        stderr=subprocess.STDOUT,
                        check=False,
                    )
                if result.returncode:
                    raise RuntimeError(f"condition failed; preserve and inspect {log}")
                print("FINISHED", case, kind, flush=True)
    else:
        assert args.case is not None and args.kind is not None
        run(args.case, args.kind)


if __name__ == "__main__":
    main()
