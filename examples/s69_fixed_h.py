"""Frozen-H precision-first experiment; independent rho and denoiser-floor controls."""

import argparse
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

import torch
from PIL import Image
from r_gyroblur_real import encode
from s37_recipe_isolation import save_json
from s67_bundle import sha256
from s68_controls import measures
from s69_controls import ARMS, cpu_from_stencils, frozen_stencils, path, restore

from gyrorestore.drunet import (
    COLOR_CHECKPOINT_SHA256,
    GAMMA,
    GAMMA_EPS,
    GAMMA_SIGMA_CAP,
    gamma_denoise,
    load_drunet,
)
from gyrorestore.operator import MotionBlur
from gyrorestore.solver import conjugate_gradient

ROOT = Path("../artifacts/fixed-h-regularization-v1")
PARENT = Path("../artifacts/fixed-h-stage-comparison-v1")
WEIGHTS = Path("../weights/drunet_color.pth")
CASES = [3568, 3873]
KINDS = ["matched_clean", "matched_noise"]


def prepare():
    ROOT.mkdir(exist_ok=False, parents=True)
    files = [
        Path(__file__),
        Path("examples/s69_controls.py"),
        Path("tests/test_s69.py"),
        *[Path("src/gyrorestore") / n for n in ["solver.py", "operator.py", "drunet.py", "pnp.py"]],
    ]
    plan = dict(
        cases=CASES,
        conditions=KINDS,
        selection="Preselected strong artifact cases from S68; reused dev.",
        arms=ARMS,
        schedules={
            name: dict(rhos=path(name)[0].tolist(), linear_sigmas=path(name)[1].tolist())
            for name in ARMS
        },
        stages=8,
        cg_cap=1500,
        accuracy="Compare rtol1e-6 against sealed S68 rtol1e-5. Repeat loose3873/noisy as a "
        "run-variation control. All four tight paths must converge before regularization.",
        regularization="2x2 factorial: rho floor0.001 strengthens early prior anchoring; "
        "linear denoiser sigma floor0.015 strengthens late denoising. "
        "Floors change independently; other schedule values remain fixed.",
        fixed="Exact saved S68 X,Y,masks,poses,masses and MPS cached float32 operator. "
        "Same original clean/noise observations and seeds. No new noise draw or crop.",
        denoiser="Same frozen released colour DRUNet; gamma2.2 wrapper, sigma_map=False, "
        "Jacobian sigma conversion, cap50/255, floor0.001, passthrough=None.",
        scoring="Same unfiltered central192 and reference-defined flat mask as S68. "
        "All scores unclipped linear RGB. No per-image best-stage selection.",
        gate="All candidate CG solves converge. Versus tight baseline, PSNR loss<=0.3dB "
        "on each of4 conditions; flat Laplacian residual drops>=10% on BOTH "
        "clean3568 and noisy3873; other conditions worsen<=5%. Visual review required.",
        cpu_precision=dict(
            cases=[[3568, "matched_clean"], [3873, "matched_noise"]],
            cap=1500,
            rtol=1e-10,
            operator="Freeze actual MPS float32 cache indices/coefficients; evaluate them "
            "in CPU float64 without regenerating interpolation or homographies.",
            comparison="Same first-step Y,prior=Y,rho; compare loose and tight raw solves "
            "to one high-accuracy fixed-stencil solution.",
            screen="Both CPU solves converge; tight score correction RMS<=0.001 and "
            "not larger than loose. Sampled first steps only, not full CPU/MPS parity.",
        ),
        limits="Four reused synthetic conditions, one low-noise draw, finite384 context; "
        "no real/held-out/CBSD68, training, RecipeNet, either PMA, GDN or refiner. "
        "Do not relax a tolerance or hide a failed candidate.",
        source_sha256={str(p): sha256(p) for p in files},
        parent_index_sha256=sha256(PARENT / "hashes.json"),
        weights_sha256=sha256(WEIGHTS),
        sources={},
    )
    assert plan["weights_sha256"] == COLOR_CHECKPOINT_SHA256
    (ROOT / "source").mkdir()
    for p in files:
        shutil.copy2(p, ROOT / "source" / p.name)
    for case in CASES:
        folder = ROOT / str(case)
        folder.mkdir()
        inputs = PARENT / str(case) / "inputs.pt"
        shutil.copy2(inputs, folder / "inputs.pt")
        plan["sources"][str(inputs)] = sha256(inputs)
        for kind in KINDS:
            source = PARENT / str(case) / f"{kind}_eight_continuation.pt"
            shutil.copy2(source, folder / f"{kind}_s68.pt")
            plan["sources"][str(source)] = sha256(source)
    save_json(ROOT / "plan.json", plan)
    save_json(Path("reports/s69-fixed-h-plan.json"), plan)
    print("PREPARED", ROOT, flush=True)


def frozen_plan():
    plan = json.loads((ROOT / "plan.json").read_text())
    assert all(sha256(p) == h for p, h in plan["source_sha256"].items())
    assert sha256(PARENT / "hashes.json") == plan["parent_index_sha256"]
    return plan


@torch.no_grad()
def run(case, kind, arm):
    torch.set_num_threads(4)
    plan = frozen_plan()
    assert torch.backends.mps.is_available()
    assert case in CASES and kind in KINDS and arm in ARMS
    folder = ROOT / str(case)
    done = folder / f"{kind}_{arm}.json"
    if done.exists():
        row = json.loads(done.read_text())
        assert sha256(folder / row["tensor_file"]) == row["sha256"]
        print("SKIP_COMPLETE", case, kind, arm, flush=True)
        return
    inputs = torch.load(folder / "inputs.pt", weights_only=True)
    assert sha256(folder / "inputs.pt") == plan["sources"][str(PARENT / str(case) / "inputs.pt")]
    record = inputs["operator"]
    op = MotionBlur(
        record["poses"].to("mps"),
        record["masses"].to("mps"),
        record["shape"],
        mask=record["support"].to("mps"),
        cache_entries=50_000_000,
    )
    assert torch.equal(
        op.forward(inputs["X"].to("mps")).cpu(), inputs["observations"]["matched_clean"]
    )
    cache_path = folder / "fixed-stencils.pt"
    if not cache_path.exists():
        torch.save(dict(operator=record, blocks=frozen_stencils(op)), cache_path)
        save_json(folder / "fixed-stencils.json", dict(sha256=sha256(cache_path)))
    dru = load_drunet(WEIGHTS, expected_sha256=COLOR_CHECKPOINT_SHA256, channels=3, device="mps")
    observed = inputs["observations"][kind].to("mps")
    stages = []

    def denoise(x, sigma):
        return gamma_denoise(dru, x, sigma, sigma_map=False)

    def capture(x, z, stats):
        raw, out = x.cpu(), z.cpu()
        sigma = stats["linear_sigma"]
        converted = sigma / GAMMA * x.clamp_min(GAMMA_EPS).mean(0, keepdim=True) ** (1 / GAMMA - 1)
        stages.append(
            dict(
                solved=raw,
                denoised=out,
                solve=stats,
                gamma_sigma_mean=float(converted.clamp(max=GAMMA_SIGMA_CAP).mean()),
                gamma_cap_fraction=float((converted > GAMMA_SIGMA_CAP).float().mean()),
                solved_metrics=measures(raw, inputs["X"], inputs["scopes"]),
                denoised_metrics=measures(out, inputs["X"], inputs["scopes"]),
            )
        )
        print(
            "STAGE",
            case,
            kind,
            arm,
            stats["stage"],
            "converged",
            stats["converged"],
            "iters",
            stats["iterations"],
            "PSNR",
            stages[-1]["denoised_metrics"]["score"]["psnr_unclipped"],
            flush=True,
        )

    started = time.perf_counter()
    output, solves = restore(observed, op, denoise, arm, capture, cap=plan["cg_cap"])
    torch.mps.synchronize()
    elapsed = time.perf_counter() - started
    tensor = folder / f"{kind}_{arm}.pt"
    torch.save(dict(output=output.cpu(), stages=stages, arm=arm), tensor)
    for index, stage in enumerate(stages, 1):
        for label in ["solved", "denoised"]:
            Image.fromarray(encode(stage[label][:, 96:288, 96:288])).save(
                folder / f"{kind}_{arm}_{index:02d}_{label}.png"
            )
    row = dict(
        case=case,
        kind=kind,
        arm=arm,
        tensor_file=tensor.name,
        sha256=sha256(tensor),
        inputs_sha256=sha256(folder / "inputs.pt"),
        stencils_sha256=sha256(cache_path),
        metrics=measures(output.cpu(), inputs["X"], inputs["scopes"]),
        solves=solves,
        stages=[{k: v for k, v in s.items() if k not in ["solved", "denoised"]} for s in stages],
        reblur_rms=float((op.forward(output) - observed)[:, op.mask].square().mean().sqrt()),
        elapsed_seconds=elapsed,
        all_converged=all(s["converged"] for s in solves),
    )
    save_json(done, row)
    print("COMPLETE", case, kind, arm, elapsed, row["all_converged"], flush=True)


@torch.no_grad()
def cpu_check():
    torch.set_num_threads(4)
    plan = frozen_plan()
    rows = []
    for case, kind in plan["cpu_precision"]["cases"]:
        folder = ROOT / str(case)
        inputs = torch.load(folder / "inputs.pt", weights_only=True)
        cache_path = folder / "fixed-stencils.pt"
        assert (
            sha256(cache_path) == json.loads((folder / "fixed-stencils.json").read_text())["sha256"]
        )
        cache = torch.load(cache_path, weights_only=True)
        op = cpu_from_stencils(cache["operator"], cache["blocks"])
        del cache
        tight = torch.load(folder / f"{kind}_tight.pt", weights_only=True)
        loose = torch.load(folder / f"{kind}_s68.pt", weights_only=True)
        y = inputs["observations"][kind].double()
        rho = float(path("tight")[0][0])
        rhs = op.adjoint(y * op.mask) + rho * y

        def normal(x, op=op, rho=rho):
            return op.adjoint(op.forward(x) * op.mask) + rho * x

        initial = tight["stages"][0]["solved"].double()
        solved = conjugate_gradient(normal, rhs, initial=initial, steps=1500, rtol=1e-10)
        errors = {}
        for name, data in [("loose", loose), ("tight", tight)]:
            x = data["stages"][0]["solved"].double()
            delta = solved.image - x
            errors[name] = dict(
                score_rms=float(delta[:, inputs["scopes"]["score"]].square().mean().sqrt()),
                max_abs=float(delta[:, inputs["scopes"]["score"]].abs().max()),
                fixed_matrix_relative_residual=float((rhs - normal(x)).norm() / rhs.norm()),
            )
        torch.save(dict(reference_first_solve=solved.image), folder / f"{kind}_fixed-matrix-cpu.pt")
        row = dict(
            case=case,
            kind=kind,
            converged=solved.converged,
            iterations=solved.iterations,
            relative_residual=solved.residual_norm / float(rhs.norm()),
            errors=errors,
            stencils_sha256=sha256(cache_path),
            screen=solved.converged
            and errors["tight"]["score_rms"] <= 0.001
            and errors["tight"]["score_rms"] <= errors["loose"]["score_rms"],
        )
        rows.append(row)
        save_json(ROOT / "cpu-precision.json", dict(rows=rows))
        print(json.dumps(row), flush=True)
    save_json(Path("reports/s69-fixed-matrix-precision.json"), dict(rows=rows))


def all_runs():
    frozen_plan()
    jobs = [(3873, "matched_noise", "repeat_loose")]
    jobs += [(case, kind, "tight") for case in CASES for kind in KINDS]
    jobs += [
        (case, kind, arm)
        for case in CASES
        for kind in KINDS
        for arm in ["rho_floor", "sigma_floor", "both"]
    ]
    for index, (case, kind, arm) in enumerate(jobs):
        if index == 5:
            # Accuracy phase must pass before interpreting independent regularization changes.
            assert all(
                json.loads((ROOT / str(c) / f"{k}_tight.json").read_text())["all_converged"]
                for c in CASES
                for k in KINDS
            ), "tight solve failed; preserve and inspect"
        print("RUN", case, kind, arm, flush=True)
        with (ROOT / f"{case}-{kind}-{arm}.log").open("a") as log:
            p = subprocess.run(
                [sys.executable, __file__, "--case", str(case), "--kind", kind, "--arm", arm],
                stdout=log,
                stderr=subprocess.STDOUT,
                check=False,
            )
        if p.returncode:
            raise RuntimeError(f"failed job {case}/{kind}/{arm}; inspect retained log")
        print("FINISHED", case, kind, arm, flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--prepare", action="store_true")
    parser.add_argument("--all", action="store_true")
    parser.add_argument("--cpu", action="store_true")
    parser.add_argument("--case", type=int, choices=CASES)
    parser.add_argument("--kind", choices=KINDS)
    parser.add_argument("--arm", choices=list(ARMS))
    args = parser.parse_args()
    if args.prepare:
        prepare()
    elif args.all:
        all_runs()
    elif args.cpu:
        cpu_check()
    else:
        run(args.case, args.kind, args.arm)


if __name__ == "__main__":
    main()
