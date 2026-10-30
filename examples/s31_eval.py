#!/usr/bin/env python3
"""019 §31 evaluation of the chain (s31_chain.chain) on S50, V1 and R20; gate 2; the R20 gallery.

Frames (as the §30 evaluation, s30eval-1333):
- s50: monitor_cache.smoke_dev(50), the fair "unshift" path at k = 0 (r27.operator(case,
  Perturbation()) ≡ u018_pilot.dev_case's field, test_k0_is_the_s50_fair_path);
  PSNR gyroblur_metrics.
- v1: V1 calibration frames 9–20 (picks[8:20]), A2 operator (+5 ms, v1_t1.operator_at);
  PSNR on sRGB bytes (gyrodvd_metrics), as v1_t1.
- r20: the 20 GyroBlur-Real monitor scenes, own operator (r_gyroblur_real.operator, light_y
  support); NR metrics, ripple and gradient energy as r_t1.run; blob fraction in `gates`.
Arms: e1 | recipe | predictor | full (cumulative chain arms); refit (the fair global re-fit (σ, c),
all blocks off); smooth (the σ×1.4 smoothing control exactly as every earlier gallery used it:
r_t1's "t4", 8-stage DPIR gB with the noise σ ×1.4). GyroDeblurNet is not rerun: R20's stored
outputs (benchmarks/r20-gallery/{scene}_b6.png, on which the committed crops were fixed) are the
gallery's labelled reference.

    python examples/s31_eval.py run --dataset s50|v1|r20 --out DIR --recipe CKPT|none
        --predictor CKPT|none --fixed 49,1 --refiner CKPT|none --refit JSON|none [--limit N]
    python examples/s31_eval.py gates --out DIR --record JSON
    python examples/s31_eval.py gallery --out DIR --gallery R20_GALLERY_DIR
"""

import argparse
import hashlib
import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageChops

sys.path.insert(0, str(Path(__file__).parent))
import gamma_wrap  # noqa: E402
import r27_refiner as r27  # noqa: E402
import s30_table as tab  # noqa: E402
import s31_chain  # noqa: E402
from r30_trust import drunet_on  # noqa: E402
from r_t1 import grad_energy  # noqa: E402
from s30_gates import blob, paired  # noqa: E402

from gyrorestore import perturb  # noqa: E402
from gyrorestore.benchmark import gyroblur_metrics  # noqa: E402
from gyrorestore.predictor import GRID_C, GRID_SIGMA, ParamPredictor  # noqa: E402
from gyrorestore.recipe_head import RecipeHead  # noqa: E402

CHAIN = ("e1", "recipe", "predictor", "full")
BLIND = ("full", "e1", "refit", "smooth")
SMOOTH_SCALE = 1.4  # r_t1.T4_SCALE / v1_t1.SIGMA_SCALE["t4"]
CROPS = Path("reports/s24-t1/r20_crops.json")
V1_ROOT = Path("/Volumes/PortableSSD/Zohar Research/benchmarks/v1cal/x")


def load_models(args, device, dru):
    def ckpt(path, model):
        if path == "none":
            return None
        state = torch.load(path, weights_only=False)
        state = state["state"] if "state" in state else state
        if isinstance(model, ParamPredictor):  # a fully joint predictor has a recipe input
            model = ParamPredictor.from_state(state)
        else:
            model.load_state_dict(state)
        return model.to(device).eval()

    fixed = tuple(float(v) for v in args.fixed.split(","))
    refit = None
    if args.refit != "none":
        r = json.loads(Path(args.refit).read_text())
        refit = (float(r["sigma_star_255"]), float(r["c"]))
    return {
        "recipe": ckpt(args.recipe, RecipeHead()),
        "predictor": ckpt(args.predictor, ParamPredictor()),
        "refiner": ckpt(args.refiner, r27.Refiner1()),
        "fixed": fixed,
        "refit": refit,
        "dru": dru,
    }


def gyroblur_bytes(x):
    """GyroBlur-Synth's metric encoding (clip, ×255, truncate; no gamma) as HWC uint8."""
    return (x.detach().cpu().clamp(0, 1) * 255).to(torch.uint8).permute(1, 2, 0).numpy()


def s50_pair(sharp):
    """S50's pair(x) -> (clean, deblurred), both in GyroBlur-Synth's metric encoding."""
    return lambda x: (sharp, gyroblur_bytes(x))


def v1_pair(ref):
    """V1's pair(x) -> (stored GT png, deblurred in the release's sRGB encoding)."""
    import gate_g

    return lambda x: (ref, gate_g.srgb_bytes(x))


def frames(dataset, device, limit, v1_root=V1_ROOT):
    """Yield (frame id, y, light, build_op(corr), gyro, scorer(x) -> metrics dict,
    pair(x) -> (clean, deblurred) uint8 HWC in the set's metric encoding; None for R20)."""
    if dataset == "s50":
        from monitor_cache import smoke_dev
        from s_fair_eval import stream
        from s_solver_check import ROOT

        from gyrorestore import rsblur

        starts, st = stream(ROOT)
        mats = rsblur.matrices()
        clean = perturb.Perturbation()
        for case in smoke_dev(50)[:limit]:
            noisy, sharp = r27.observed(case, clean, mats)

            def build(corr, case=case):
                p = clean if corr is None else perturb.corrected(clean, corr)
                return r27.operator(case, p, starts, st, 0, device)

            yield (
                case,
                noisy.permute(2, 0, 1).float().contiguous().to(device),
                tab.light_y(noisy),
                build,
                tab.gyro_of(case, clean, starts, st, 0),
                lambda x, sharp=sharp: {"psnr_db": gyroblur_metrics(x.cpu(), sharp)["psnr_db"]},
                s50_pair(sharp),
            )
    elif dataset == "v1":
        import gate_g
        import s30_v1_inputs as v1
        from v1_t1 import CENTRE_MS, operator_at

        from gyrorestore.benchmark import gyrodvd_metrics

        for pick in v1.picks()[:limit]:
            folder = Path(v1_root) / "GyroVD_Syn_train" / pick["video"]
            frame = gate_g.Frame(folder, pick["index"], device)
            ref = gate_g.stored_reference(folder, pick["index"])
            plain = operator_at(frame, CENTRE_MS)  # also fixes frame.poses (A2 count)

            def build(corr, frame=frame, plain=plain):
                if corr is None:
                    return plain
                nuisance = torch.zeros(7, dtype=torch.float64)
                nuisance[0] = CENTRE_MS / 1000
                return frame.corrected_operator(corr, nuisance, pivot_scale=frame.shape[1] / 1280)

            yield (
                f"{pick['video']}#{pick['index']}",
                frame.y.float().contiguous(),
                tab.light_y(frame.y.permute(1, 2, 0).cpu()),
                build,
                v1.gyro_v1(frame),
                lambda x, ref=ref: {
                    "psnr_db": gyrodvd_metrics(gate_g.srgb_bytes(x), ref)["psnr_db"]
                },
                v1_pair(ref),
            )
    else:
        from r_eval import SHAPE, SPLITS
        from r_factorial import AXES
        from r_gyroblur_real import load
        from r_gyroblur_real import operator as own_operator
        from r_t1 import PREP

        from gyrorestore.artefacts import ripple_ratio

        for scene in json.loads(SPLITS.read_text())["monitor"][:limit]:
            meta, y = load(PREP, scene, device)
            t = (np.asarray(meta["times_ns"], np.float64) - meta["times_ns"][0]) * 1e-9
            gyro = tab.resample(t, np.asarray(meta["raw_rates"]) @ np.asarray(AXES).T)

            def build(corr, meta=meta, scene=scene):
                if corr is None:  # the frozen path (B6's 11 samples), bit for bit
                    return own_operator(meta, AXES, SHAPE, device)[0]
                return raw_corrected(scene, meta, corr, device)

            yield (
                scene,
                y,
                tab.light_y(y.permute(1, 2, 0).cpu()),
                build,
                gyro,
                lambda x, y=y: {
                    "ripple": ripple_ratio(x.cpu(), y.cpu()),
                    "grad_energy": grad_energy(x.cpu()),
                },
                None,  # no clean reference: the deblurred PNG alone (below)
            )


def run(args):
    device = torch.device(args.device)
    out = args.out / args.dataset
    out.mkdir(parents=True, exist_ok=True)
    rows_path = out / "rows.jsonl"
    done = (
        {json.loads(x)["frame"] for x in rows_path.read_text().splitlines()}
        if rows_path.exists()
        else set()
    )
    dru = drunet_on(device)
    m = load_models(args, device, dru)
    if args.dataset == "r20":
        from r_eval import nr_metrics
        from r_gyroblur_real import encode

        nr = nr_metrics(torch.device("cpu"))
    for fid, y, light, build, gyro, score, pair in frames(
        args.dataset, device, args.limit, args.root
    ):
        if str(fid) in done:
            continue
        tick = time.perf_counter()
        arms, info = s31_chain.chain(
            y, light, build, gyro, dru, m["recipe"], m["predictor"], m["fixed"], m["refiner"]
        )
        op = build(None)
        support = op.mask.cpu().numpy() & ~light
        if m["refit"] is not None:
            arms["refit"] = r27.e1_solve(y, op, support, dru, *m["refit"])[0]
        with torch.no_grad():
            arms["smooth"] = gamma_wrap.dpir(y, op, support, dru, False, sigma_scale=SMOOTH_SCALE)[
                0
            ]
        corr = info["corr"]
        meta = {
            "frame": str(fid),
            "sigma255": info["sigma255"],
            "c": info["c"],
            "sigma_n": info["sigma_n"],
            "corr": None
            if corr is None
            else {
                k: (list(map(float, v)) if isinstance(v, tuple | list) else float(v))
                for k, v in corr.items()
            },
            "seconds": time.perf_counter() - tick,
        }
        lines = []
        # the blurred input, in the same encoding as each set's arms (clean / blurred / arm PNGs)
        blurred = encode(y) if args.dataset == "r20" else pair(y)[1]
        Image.fromarray(blurred).save(out / f"{fid}_blurred.png")
        for arm, x in arms.items():
            row = {"frame": str(fid), "arm": arm} | score(x)
            if args.dataset == "r20":
                pixels = encode(x)
                Image.fromarray(pixels).save(out / f"{fid}_{arm}.png")
                t = torch.from_numpy(pixels).permute(2, 0, 1)[None].float().div(255)
                with torch.no_grad():
                    row |= {k: float(f(t)) for k, f in nr.items()}
            else:
                row["grad_energy"] = grad_energy(x.cpu())
                clean, pixels = pair(x)  # each set's own metric encoding
                if arm == next(iter(arms)):
                    Image.fromarray(clean).save(out / f"{fid}_clean.png")
                Image.fromarray(pixels).save(out / f"{fid}_{arm}.png")
            lines.append(json.dumps(row | (meta if arm in CHAIN else {})))
        with rows_path.open("a") as f:  # all arms of a frame in one append: frame-level resume
            f.write("\n".join(lines) + "\n")
        print("FRAME", args.dataset, fid, f"{meta['seconds']:.0f}s", flush=True)


def table(rows):
    t = {}
    for r in rows:
        t.setdefault(r["frame"], {})[r["arm"]] = r
    return t


def rows_of(path):
    return (
        [json.loads(x) for x in path.read_text().splitlines() if x.strip()] if path.exists() else []
    )


def raw_corrected(scene, meta, corr, device):
    """R20 H′: RecipeNet's correction on the raw gyro.txt stream (r_t1.raw_operator's window): a
    corrected t_d moves the exposure past B6's 11 samples; at a zero correction this is r_t1's
    offset-0 member, checked ≡ the single H (r_t1 check)."""
    from r_eval import SHAPE
    from r_factorial import AXES
    from r_gyroblur_real import K_S22
    from r_t1 import MARGIN_S, RAW

    from gyrorestore import perturb
    from gyrorestore.geometry import exposure_homographies, pose_count
    from gyrorestore.operator import MotionBlur

    rows = [r.split() for r in (RAW / scene / "gyro.txt").read_text().splitlines() if r.strip()]
    origin = meta["times_ns"][0]
    t_end = (meta["times_ns"][-1] - origin) * 1e-9
    t = np.array([(int(r[0]) - origin) * 1e-9 for r in rows])
    reach = abs(float(corr["t_d"])) + MARGIN_S
    keep = (t >= -reach) & (t <= t_end + reach)
    times = torch.tensor(t[keep], dtype=torch.float64)
    rates = torch.tensor([[float(v) for v in r[1:4]] for r, k in zip(rows, keep, strict=True) if k],
                         dtype=torch.float64)  # fmt: skip
    k = torch.tensor(K_S22, dtype=torch.float64).clone()
    k[:2] /= 4
    align = torch.tensor(AXES, dtype=torch.float64)
    rates, k, phi = perturb.geometry_correction(rates, k, align, corr, None, SHAPE[1] / 1280)
    kw = {"camera_from_imu": align, "nuisance": phi}
    n = pose_count(times, rates, k, 0.0, t_end, SHAPE, **kw)
    h, w = exposure_homographies(times, rates, k, 0.0, t_end, samples=n, **kw)
    return MotionBlur(h.float().to(device), w.float().to(device), SHAPE)


def delta(t, x, y, key="psnr_db"):
    keys = sorted(k for k, v in t.items() if x in v and y in v)
    return paired([t[k][x][key] for k in keys], [t[k][y][key] for k in keys]) if keys else None


def flags(t):
    chain = [v["e1"] for v in t.values() if "e1" in v and "sigma255" in v["e1"]]
    if not chain:
        return {}
    s, c = np.array([r["sigma255"] for r in chain]), np.array([r["c"] for r in chain])
    worst = max(chain, key=lambda r: r["sigma255"])
    last = [next((v[a] for a in ("full", "predictor") if a in v), None) for v in t.values()]
    ratio = [
        r["grad_energy"] / v["e1"]["grad_energy"]
        for r, v in zip(last, t.values(), strict=True)
        if r is not None and v["e1"].get("grad_energy")
    ]
    return {
        "max_sigma_frame": worst["frame"],
        "max_sigma255": float(s.max()),
        "share_c_below_0.05": float((c < 0.05).mean()),
        "clamp_share": {
            "sigma_low": float((s <= GRID_SIGMA[0] * 1.01).mean()),
            "sigma_high": float((s >= GRID_SIGMA[-1] * 0.99).mean()),
            "c_low": float((c <= GRID_C[0] * 1.01).mean()),
            "c_high": float((c >= GRID_C[-1] * 0.99).mean()),
        },
        "grad_energy_ratio_vs_e1_mean": float(np.mean(ratio)) if ratio else None,
    }


def gates(args):
    rec = {}
    for ds in ("s50", "v1"):
        t = table(rows_of(args.out / ds / "rows.jsonl"))
        rec[ds] = {
            f"{a}_minus_e1": delta(t, a, "e1")
            for a in ("recipe", "predictor", "full", "refit", "smooth")
        }
        rec[ds]["flags"] = flags(t)
        last = next((a for a in ("full", "predictor") if rec[ds][f"{a}_minus_e1"]), None)
        rec[ds]["chain_arm"] = last
    lows = [
        rec[ds][f"{rec[ds]['chain_arm']}_minus_e1"]["ci95"][0]
        for ds in ("s50", "v1")
        if rec[ds]["chain_arm"]
    ]
    rec["gate2_no_harm"] = len(lows) == 2 and min(lows) >= -0.05
    # §27 refiner gates (537b8b3): S50 and V1 9–20 no-harm of the refiner vs its own base (the chain
    # without it), CI low ≥ −0.05 dB; None when no refiner arm was run.
    ref = [delta(table(rows_of(args.out / ds / "rows.jsonl")), "full", "predictor")
           for ds in ("s50", "v1")]  # fmt: skip
    rec["refiner_minus_base"] = {"s50": ref[0], "v1": ref[1]}
    rec["refiner_no_harm"] = (
        all(ref) and min(r["ci95"][0] for r in ref) >= -0.05 if any(ref) else None
    )
    t = table(rows_of(args.out / "r20" / "rows.jsonl"))
    from r_t1 import PREP

    summary = {}
    for arm in sorted({a for v in t.values() for a in v}):
        rs = [v[arm] for v in t.values() if arm in v]
        keys = [
            k
            for k, x in rs[0].items()
            if isinstance(x, float) and k not in ("sigma255", "c", "sigma_n", "seconds")
        ]
        summary[arm] = {k: float(np.mean([r[k] for r in rs])) for k in keys}
        png = [r["frame"] for r in rs if (args.out / "r20" / f"{r['frame']}_{arm}.png").exists()]
        if png and (PREP / f"{png[0]}.png").exists():
            summary[arm]["blob_fraction"] = float(
                np.mean([blob(args.out / "r20", s, arm) for s in png])
            )
    rec["r20"] = {"summary": summary, "flags": flags(t)}
    args.record.parent.mkdir(parents=True, exist_ok=True)
    args.record.write_text(json.dumps(rec, indent=1) + "\n")
    print(
        "GATE2",
        json.dumps(
            {
                "no_harm": rec["gate2_no_harm"],
                "s50": rec["s50"]["chain_arm"],
                "v1": rec["v1"]["chain_arm"],
            }
        ),
        flush=True,
    )


def strip(panels, y, x, size):
    s = Image.new("RGB", (size * len(panels), size))
    for i, p in enumerate(panels):
        s.paste(p.crop((x, y, x + size, y + size)), (i * size, 0))
    return s


def phase_shift(a, b):
    """Integer (dy, dx) that best maps image b onto a (phase correlation on luminance)."""
    a, b = (np.asarray(x.convert("L"), np.float64) for x in (a, b))
    f = np.fft.fft2(a - a.mean()) * np.conj(np.fft.fft2(b - b.mean()))
    r = np.fft.ifft2(f / (np.abs(f) + 1e-9)).real
    y, x = np.unravel_index(r.argmax(), r.shape)
    h, w = r.shape
    return int(y if y <= h // 2 else y - h), int(x if x <= w // 2 else x - w)


def align(img, ref, tolerance):
    """(img shifted onto ref for display if |shift| > tolerance px, {"dy", "dx", "applied"})."""
    dy, dx = phase_shift(img, ref)
    applied = max(abs(dy), abs(dx)) > tolerance
    shown = ImageChops.offset(img, -dx, -dy) if applied else img
    return shown, {"dy": dy, "dx": dx, "applied": applied}


def gallery(args):
    """Blind: [blurry | GyroDeblurNet (labelled) | A B C D] = seeded per-scene permutation of BLIND,
    at the committed crops (fixed before any output). Unblinded (open only after the judgments are
    committed): [blurry | e1 | recipe | predictor | full]."""
    runs, record = args.out / "r20", json.loads(CROPS.read_text())
    size, items, open_items, key = record["size"], [], [], {}
    t = table(rows_of(runs / "rows.jsonl"))
    worst = flags(t).get("max_sigma_frame")
    assert worst is None or worst in record["yx"], "the max-σ scene must have committed crops"
    site, later = args.out / "gallery_site", args.out / "gallery_unblinded"
    (site / "strips").mkdir(parents=True, exist_ok=True)
    (later / "strips").mkdir(parents=True, exist_ok=True)
    blind_arms = tuple(args.chain_arm if a == "full" else a for a in BLIND)
    shifts = {}
    for scene, windows in record["yx"].items():
        if not all((runs / f"{scene}_{a}.png").exists() for a in blind_arms):
            continue
        order = list(blind_arms)
        random.Random(f"s31-blind-key-{scene}").shuffle(order)
        key[scene] = dict(zip("ABCD", order, strict=True))
        blurry = Image.open(args.gallery / f"{scene}_blurry.png").convert("RGB")
        e1 = Image.open(runs / f"{scene}_e1.png").convert("RGB")
        # Display-only alignment to e1 (auditor, 28 Oct): GyroDeblurNet always; a blind arm only
        # past 2 px (expected 0: H′ keeps the reference pose). Every shift is recorded.
        ref = Image.open(args.gallery / f"{scene}_b6.png").convert("RGB")
        gdn, shifts[scene] = align(ref, e1, 0)
        arms = {}
        for a in order:
            img = Image.open(runs / f"{scene}_{a}.png").convert("RGB")
            arms[a], shifts[f"{scene}/{a}"] = align(img, e1, 2)
        blind = [blurry, gdn] + [arms[a] for a in order]
        shown = [a for a in CHAIN if (runs / f"{scene}_{a}.png").exists()]
        open_panels = [blurry] + [
            Image.open(runs / f"{scene}_{a}.png").convert("RGB") for a in shown
        ]
        for name, (y, x) in windows.items():
            strip(blind, y, x, size).save(site / f"strips/{scene}_{name}.png")
            items.append(
                {
                    "scene": scene,
                    "crop": name,
                    "src": f"strips/{scene}_{name}.png",
                    "panels": ["blurry", "GyroDeblurNet", "A", "B", "C", "D"],
                    "max_sigma_scene": scene == worst,
                }
            )
            strip(open_panels, y, x, size).save(later / f"strips/{scene}_{name}.png")
            open_items.append({"scene": scene, "crop": name, "panels": ["blurry", *shown]})
    if not items:  # every scene skipped (a missing arm PNG): fail loudly, never an empty gallery
        raise SystemExit(f"GALLERY_EMPTY: no scene has all of {blind_arms} in {runs}")
    (site / "items.json").write_text(json.dumps(items, indent=1) + "\n")
    (later / "items.json").write_text(json.dumps(open_items, indent=1) + "\n")
    (later / "README.txt").write_text(
        "UNBLINDED panels: open only after the blind judgments are committed.\n"
    )
    (site / "display_shifts.json").write_text(json.dumps(shifts, indent=1, sort_keys=True) + "\n")
    blob_ = json.dumps(key, indent=1, sort_keys=True).encode()
    (runs / "blind_key_s31.json").write_bytes(blob_)
    print("strips", len(items), "key sha256", hashlib.sha256(blob_).hexdigest(), flush=True)


def main():
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--dataset", choices=("s50", "v1", "r20"), required=True)
    r.add_argument("--out", type=Path, required=True)
    for name in ("recipe", "predictor", "refiner", "refit"):
        r.add_argument(f"--{name}", default="none")
    r.add_argument("--fixed", default="49,1")
    r.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    r.add_argument("--limit", type=int)
    r.add_argument("--root", type=Path, default=V1_ROOT, help="V1 calibration data (v1cal/x)")
    g = sub.add_parser("gates")
    g.add_argument("--out", type=Path, required=True)
    g.add_argument("--record", type=Path, required=True)
    q = sub.add_parser("gallery")
    q.add_argument("--out", type=Path, required=True)
    q.add_argument("--gallery", type=Path, required=True)
    q.add_argument("--chain-arm", default="full", choices=("full", "predictor"),
                   help="predictor when the refiner failed its no-harm gates")  # fmt: skip
    args = parser.parse_args()
    {"run": run, "gates": gates, "gallery": gallery}[args.cmd](args)


if __name__ == "__main__":
    main()
