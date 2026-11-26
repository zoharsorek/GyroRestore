#!/usr/bin/env python3
"""019 §10c: what does B6-fair motion input cost the frozen 018 A7 restorer on S dev?

PROTOCOL: docs/019-hypernet-draft.md §10c (rule cc11643), committed before any output.

  seeds     reports/s-fair-seeds.json: seed = case + 1_000_000 for the 583 dev and 4,917 train
            ids (numpy default_rng; disjoint from rsblur's default_rng(case)).
  fidelity  conversion choice, no restoration: 10 dev cases (random.Random("s-fair-fid")); the
            fair field through decode at 9 released poses vs resampled to 2 px, each against
            T_d H_ours,dense(gyro + n) T_-d; median forward rms on the sharp luma over the
            common valid mask; the lower wins and is written to reports/s-fair-conversion.json.
  run       the 150 dev cases: arms CLEAN (dev_case's H) and FAIR (fair field -> decode ->
            the chosen conversion) through A7 end.pt; on the 14 S0(a)-paired cases also
            B6-CLEAN (must reproduce S0(a)'s noisy_gdn_psnr) and B6-FAIR. One row per case,
            appended and flushed.
  summary   sanity abort unless CLEAN's mean is 23.4725 +- 0.05; Delta = CLEAN - FAIR with a
            cluster bootstrap by gyro segment (10k, rng 0); reading per §10c.

    python examples/s_fair_eval.py seeds
    python examples/s_fair_eval.py fidelity
    python examples/s_fair_eval.py run --finetuned END_PT --drunet CKPT --gdn CKPT --out ROWS
    python examples/s_fair_eval.py summary ROWS
"""

import argparse
import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).parent))
import u018_pilot  # noqa: E402
from recipe_e2e import noise, restorer  # noqa: E402
from s_dev_split import segments  # noqa: E402

from gyrorestore import gyrodeblur, rsblur  # noqa: E402
from gyrorestore.benchmark import LUMA, K, gyroblur_metrics  # noqa: E402
from gyrorestore.geometry import exposure_homographies, pose_count  # noqa: E402
from gyrorestore.motion_field import decode, encode, generate, resample  # noqa: E402
from gyrorestore.operator import MotionBlur  # noqa: E402
from gyrorestore.recipe import centre_shift, supplement_corruption  # noqa: E402

ROOT, SHAPE, SEED_OFFSET = Path("data/GyroBlur-Synth"), (720, 1280), 1_000_000
CLEAN_REF, ABORT_TOL = 23.4725, 0.05
SEEDS, CONVERSION = Path("reports/s-fair-seeds.json"), Path("reports/s-fair-conversion.json")
SANITY = Path("reports/s-fair-sanity-ids.json")  # design B: CLEAN re-run on these 20 only


def stored_clean():
    """A7's end rows on the 150 (same code, L4); CLEAN for every case in design B."""
    end = json.loads(Path("reports/u018-a7/report.json").read_text())["evals"][-1]
    return {r["id"]: (r["psnr"], r["ssim"]) for r in end["rows"]}


def stream(root=ROOT):
    starts = [
        int(x) for x in (root / "train/GyroBlur-Synth_train_starting_point.txt").read_text().split()
    ]
    rows = [r.split() for r in (root / "gyro_train.txt").read_text().splitlines()]
    return starts, (
        np.array([int(r[0]) for r in rows], np.int64),
        np.array([[float(v) for v in r[1:]] for r in rows]),
    )


def window(case, starts, st):
    s = starts[case - 1]
    return st[0][s : s + 11], st[1][s : s + 11]


def light_y(observed, radius=3):
    """§13 gate: input-derived saturation, y >= 0.98 in any channel, dilated by `radius` px
    (fixed before any output; never the dataset's sat_mask)."""
    from scipy.ndimage import binary_dilation

    sat = (observed.numpy() >= 0.98).any(-1)
    return binary_dilation(sat, structure=np.ones((2 * radius + 1, 2 * radius + 1), bool))


def fair_field(case, t_ns, rates):
    """(released-format vectors, n, d) for one case, from its committed seed."""
    n, d = supplement_corruption(11, np.random.default_rng(case + SEED_OFFSET))
    poses = centre_shift(generate(t_ns, rates + n, K, SHAPE).point_homographies, d)
    return encode(poses, SHAPE), n, d


def converted(vectors, mode, k=None):
    """decode -> sampling homographies + trapezoid weights (the test path, same code).
    `k`: the field's intrinsics (default S's K; §17 R passes K_S22 / 4)."""
    k = np.array(K) if k is None else np.asarray(k, dtype=np.float64)
    field = decode(vectors)
    poses = field.point_homographies
    if mode == "dense2px":
        poses = resample(poses, field.pose_count(2.0), k)
    elif mode == "fitshift":  # §11a: fit d from the field alone, Slerp in the true rotation frame
        from shift_model_check import fit_shift

        d = fit_shift(poses, k)
        unshifted = centre_shift(poses, -d)
        poses = centre_shift(resample(unshifted, field.pose_count(2.0), k), d)
    elif mode == "unshift":  # §12 auditor: fit d from the field, remove it, no re-shift (≈ clean)
        from shift_model_check import fit_shift

        d = fit_shift(poses, k)
        poses = resample(centre_shift(poses, -d), field.pose_count(2.0), k)
    weights = np.ones(len(poses))
    weights[[0, -1]] = 0.5
    return torch.from_numpy(np.linalg.inv(poses)), torch.from_numpy(weights / weights.sum())


def dense_truth(t_ns, rates, n, d):
    t = torch.tensor((t_ns - t_ns[0]) * 1e-9, dtype=torch.float64)
    g = torch.tensor(rates + n, dtype=torch.float64)
    count = pose_count(t, g, u018_pilot.K64, 0.0, float(t[-1]), SHAPE)
    h, w = exposure_homographies(t, g, u018_pilot.K64, 0.0, float(t[-1]), samples=count)
    return torch.from_numpy(centre_shift(h.numpy(), d)), w


def seeds(_args):
    split = json.loads(Path("reports/s-dev-split.json").read_text())
    dev = sorted(split["dev_ids"])
    on_disk = sorted(int(p.stem) for p in (ROOT / "train/sharp").glob("[0-9]*.png"))
    train = sorted(set(on_disk) - set(dev))
    SEEDS.write_text(
        json.dumps(
            {
                "rule": "seed = case + 1_000_000, numpy default_rng; "
                "supplement_corruption(11, rng): noise first, then d",
                "dev": {c: c + SEED_OFFSET for c in dev},
                "train": {c: c + SEED_OFFSET for c in train},
            }
        )
        + "\n"
    )
    print("SEEDS", len(dev), len(train))


def fidelity(_args):
    from PIL import Image

    starts, st = stream()
    dev = json.loads(SEEDS.read_text())["dev"]
    cases = sorted(random.Random("s-fair-fid").sample(sorted(int(c) for c in dev), 10))
    out = {"cases": cases, "nine": [], "dense2px": []}
    for case in cases:
        t_ns, rates = window(case, starts, st)
        vectors, n, d = fair_field(case, t_ns, rates)
        sharp = (
            np.asarray(Image.open(ROOT / f"train/sharp/{case:06d}.png").convert("RGB"), np.float32)
            / 255
            @ LUMA
        )
        x = torch.from_numpy(sharp)[None]
        th, tw = dense_truth(t_ns, rates, n, d)
        truth = MotionBlur(th.float(), tw.float(), SHAPE, cache_entries=0)
        with torch.no_grad():
            ref = truth.forward(x)[0].numpy()
            for mode in ("nine", "dense2px"):
                h, w = converted(vectors, mode)
                op = MotionBlur(h.float(), w.float(), SHAPE, cache_entries=0)
                mask = op.mask.numpy() & truth.mask.numpy()
                diff = op.forward(x)[0].numpy() - ref
                out[mode].append(float(np.sqrt(np.mean(diff[mask] ** 2))))
        print("FID", case, out["nine"][-1], out["dense2px"][-1], flush=True)
    med = {m: float(np.median(out[m])) for m in ("nine", "dense2px")}
    out |= {"median": med, "chosen": min(med, key=med.get)}
    CONVERSION.write_text(json.dumps(out, indent=1) + "\n")
    print("CHOSEN", out["chosen"], json.dumps(med))


def b6_pairs(subset):
    s0a = [json.loads(x) for x in Path(u018_pilot.S0A_ROWS).read_text().splitlines()]
    return {
        r["id"]: r["noisy_gdn_psnr"] for r in s0a if r["id"] in subset and r.get("noisy_gdn_psnr")
    }


def run(args):
    device = torch.device(args.device)
    mode = args.conversion or json.loads(CONVERSION.read_text())["chosen"]  # §12.2 fitshift arm
    subset = json.loads(Path("reports/u018-subset150.json").read_text())["ids"][: args.limit]
    if args.ids:  # smoke only: explicit cases from the subset
        subset = [c for c in args.ids if c in subset]
    pairs = b6_pairs(set(subset))
    model = restorer(args.drunet, args.finetuned, device)
    gdn = gyrodeblur.load_network(args.gdn, device=args.device) if args.gdn else None
    starts, st = stream(args.root)
    mats = rsblur.matrices()
    is_a7 = checks_reproduction(args.finetuned, args.fair_only)
    print("CHECKPOINT", json.dumps({"reproduction_check": is_a7}), flush=True)
    sanity = set(json.loads(SANITY.read_text())["ids"]) if not args.ids else set(subset)
    subset = [c for c in subset if c in sanity] + [c for c in subset if c not in sanity]
    last_sanity = [c for c in subset if c in sanity][-1]
    stored = stored_clean()
    done = set()
    if args.out.exists():
        done = {json.loads(x)["id"] for x in args.out.read_text().splitlines()}
    print(
        "RUN",
        json.dumps({"mode": mode, "cases": len(subset), "b6_pairs": len(pairs), "done": len(done)}),
        flush=True,
    )
    with open(args.out, "a") as rows:
        for case in subset:
            if case in done:
                continue
            tick = time.perf_counter()
            observed, reference, light, h, w = u018_pilot.dev_case(
                args.root, case, starts, st, mats
            )
            if args.light == "y":  # §13 gate: no oracle sat_mask
                light = light_y(observed)
            t_ns, rates = window(case, starts, st)
            vectors, _, d = fair_field(case, t_ns, rates)
            fh, fw = converted(vectors, mode)
            row = {
                "id": case,
                "d": d.tolist(),
                "stored_clean_psnr": stored[case][0],
                "stored_clean_ssim": stored[case][1],
            }
            y = observed.permute(2, 0, 1).float().contiguous().to(device)
            arms = [("fair", (fh, fw))]
            if case in sanity and not args.fair_only:
                arms.append(("clean", (h, w)))
            for arm, (hh, ww) in arms:
                op = MotionBlur(
                    hh.float().to(device), ww.float().to(device), SHAPE, cache_entries=args.cache
                )
                support = op.mask.cpu().numpy() & ~light
                sigma, context = noise(observed.numpy(), support)
                mask = torch.from_numpy(support).to(device)[None].expand(3, -1, -1)
                with torch.no_grad():
                    out, _ = model(y, sigma, op, mask, context=context)
                m = gyroblur_metrics(out.cpu(), reference)
                row |= {f"{arm}_psnr": m["psnr_db"], f"{arm}_ssim": m["ssim"]}
            if gdn is not None and case in pairs and not args.fair_only:
                for arm, field in (
                    ("b6_clean", generate(t_ns, rates, K, SHAPE).vectors),
                    ("b6_fair", vectors),
                ):
                    f = torch.from_numpy(field).permute(2, 0, 1).float().contiguous().to(device)
                    with torch.no_grad():
                        m = gyroblur_metrics(gyrodeblur.predict(gdn, y, f).cpu(), reference)
                    row |= {f"{arm}_psnr": m["psnr_db"], f"{arm}_ssim": m["ssim"]}
                row["b6_clean_s0a_psnr"] = pairs[case]
            row["seconds"] = time.perf_counter() - tick
            rows.write(json.dumps(row) + "\n")
            rows.flush()
            if case == last_sanity and is_a7:
                # sanity cases run first: stop here if CLEAN does not reproduce (auditor fix 1)
                written = [json.loads(x) for x in args.out.read_text().splitlines()]
                drift = sanity_drift([r for r in written if "clean_psnr" in r])
                print("SANITY", json.dumps({"cases": len(sanity), "drift": drift}), flush=True)
                if not drift <= ABORT_TOL:
                    print("ABORT: CLEAN does not reproduce A7's stored rows", flush=True)
                    return
            print(
                "ROW",
                json.dumps(
                    {k: (round(v, 3) if isinstance(v, float) else v) for k, v in row.items()}
                ),
                flush=True,
            )
    print("RUN_DONE", flush=True)


def cluster_bootstrap(delta, clusters, draws=10_000, seed=0):
    keys = sorted(set(clusters))
    by = {k: [d for d, c in zip(delta, clusters, strict=True) if c == k] for k in keys}
    rng = np.random.default_rng(seed)
    means = []
    for _ in range(draws):
        pick = rng.choice(len(keys), len(keys))
        vals = [v for i in pick for v in by[keys[i]]]
        means.append(np.mean(vals))
    return [float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))]


def reading(delta, ci):
    if delta >= 1.0 and ci[0] > 0:
        return "H is an S lever"
    if delta <= 0.3 or ci[0] <= 0 <= ci[1]:
        return "not a lever"
    return "modest"


def sanity_drift(check):
    """Mean |CLEAN - stored| over the sanity rows; nan when there are none (never passes)."""
    if not check:
        return float("nan")
    return float(np.mean([abs(r["clean_psnr"] - r["stored_clean_psnr"]) for r in check]))


def complete(rows, sanity_ids, cases=150):
    """None if the rows are complete (cases unique ids + exactly the sanity ids with CLEAN)."""
    check = [r for r in rows if "clean_psnr" in r]
    if len(rows) != cases or len({r["id"] for r in rows}) != cases:
        return "INCOMPLETE: no reading"
    if sorted(r["id"] for r in check) != sorted(sanity_ids):
        return "INCOMPLETE: no reading"
    return None


def a7_reproduces(rows):
    """None if CLEAN reproduces A7's stored rows (only meaningful when the model IS A7)."""
    drift = sanity_drift([r for r in rows if "clean_psnr" in r])
    clean = float(np.mean([r["stored_clean_psnr"] for r in rows]))
    if not drift <= ABORT_TOL or abs(clean - CLEAN_REF) > 1e-3:
        return "ABORT: CLEAN does not reproduce A7's stored rows (no FAIR reading)"
    return None


def gate(rows, sanity_ids, cases=150):
    """§10c's gate for an A7 run: completeness, then A7 reproduction."""
    return complete(rows, sanity_ids, cases) or a7_reproduces(rows)


A7_SHA = "c528735fdd675d1d29ca44419423fd22ef5adab7ff6c1a4702258091ec40f53b"


def checkpoint_sha(path):
    import hashlib

    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def checks_reproduction(finetuned, fair_only):
    """The in-run A7-reproduction abort applies only when the evaluated checkpoint IS A7."""
    return not fair_only and checkpoint_sha(finetuned) == A7_SHA


def summary(args):
    rows = [json.loads(x) for x in Path(args.paths[0]).read_text().splitlines()]
    check = [r for r in rows if "clean_psnr" in r]
    out = {
        "cases": len(rows),
        "sanity_cases": len(check),
        "sanity_mean_abs_drift": sanity_drift(check),
        "clean_mean_stored": float(np.mean([r["stored_clean_psnr"] for r in rows]))
        if rows
        else None,
        "clean_reference": CLEAN_REF,
    }
    verdict = gate(rows, json.loads(SANITY.read_text())["ids"])
    if verdict:
        out["verdict"] = verdict
        print(json.dumps(out, indent=1))
        return out
    starts, _ = stream(args.root)
    label, _ = segments(sorted(set(starts)))
    clusters = [label[starts[r["id"] - 1]] for r in rows]
    delta = [r["stored_clean_psnr"] - r["fair_psnr"] for r in rows]
    ci = cluster_bootstrap(delta, clusters)
    out |= {
        "fair_mean": float(np.mean([r["fair_psnr"] for r in rows])),
        "clean_ssim": float(np.mean([r["stored_clean_ssim"] for r in rows])),
        "fair_ssim": float(np.mean([r["fair_ssim"] for r in rows])),
        "delta": float(np.mean(delta)),
        "ci95_cluster": ci,
        "clusters": len(set(clusters)),
        "reading": reading(float(np.mean(delta)), ci),
    }
    b6 = [r for r in rows if "b6_fair_psnr" in r]
    if b6:
        out["b6"] = {
            "pairs": len(b6),
            "b6_clean_minus_s0a_max_abs": float(
                max(abs(r["b6_clean_psnr"] - r["b6_clean_s0a_psnr"]) for r in b6)
            ),
            "a7_fair_minus_b6_fair": float(
                np.mean([r["fair_psnr"] - r["b6_fair_psnr"] for r in b6])
            ),
            "a7_clean_minus_b6_clean": float(
                np.mean([r["stored_clean_psnr"] - r["b6_clean_psnr"] for r in b6])
            ),
            "b6_clean_minus_b6_fair": float(
                np.mean([r["b6_clean_psnr"] - r["b6_fair_psnr"] for r in b6])
            ),
        }
    print(json.dumps(out, indent=1))
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=("seeds", "fidelity", "run", "summary"))
    parser.add_argument("paths", nargs="*")
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--finetuned")
    parser.add_argument("--drunet")
    parser.add_argument("--gdn")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--cache", type=int, default=0)
    parser.add_argument("--limit", type=int, default=150)
    parser.add_argument("--ids", type=int, nargs="*", help="smoke / resume parity only")
    parser.add_argument("--fair-only", action="store_true", help="resume parity: FAIR arm only")
    parser.add_argument("--light", default="oracle", choices=("oracle", "y"), help="§13 sat gate")
    parser.add_argument(
        "--conversion", choices=("dense2px", "fitshift", "unshift"), help="§12.2: fitshift-only arm"
    )
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    {"seeds": seeds, "fidelity": fidelity, "run": run, "summary": summary}[args.mode](args)


if __name__ == "__main__":
    main()
