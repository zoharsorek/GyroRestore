#!/usr/bin/env python3
"""019 §7b: which blur-model parameters carry the V1 ceiling gain? (descriptive, dev frames)

PROTOCOL (019 §7b; committed before any output):

  Frames    the 20 V1 calibration frames of 019 §7, with that run's committed oracle fits
            (reports/v1-transfer-ceiling/ceiling.rows.jsonl). No new fits.
  Groups    t_d (nuisance[0]), b (gyro bias, [1:4]), dr (rotation offset, [4:7]), w
            (fronto-parallel translation). A2 = t_d 5 ms, all else 0, w none.
  swap-in   A2 with only group g at the frame's oracle value.
  swap-out  the oracle with only group g reset to A2.
  Restore   DPIR floor3 (frozen DRUNet, restore_pnp, CG cap 300), as 019 §7; each H its own
            valid mask. Score: V1 convention, gyrodvd_metrics on sRGB bytes.
  Gate      frame 0: A2 and the full oracle rebuilt from the stored parameters must reproduce
            the committed §7 rows within 0.05 dB each.
  Report    per group: swap-in D = swap-in - A2, swap-out D = oracle - swap-out (the loss when
            g alone is removed), each a bootstrap 95 % CI (10,000, default_rng(0)); the sum of
            swap-in means vs the full oracle mean (non-additivity); per-frame top swap-in
            group. Descriptive only (dev frames already used for A2): no pass/fail.
  Use       RecipeNet v1 outputs = groups with swap-in or swap-out CI low > 0; none but
            the full CI low > 0: all four ("non-separable on n = 20").

    python examples/v1_ceiling_breakdown.py --root SUBSET_DIR --drunet CKPT --out-dir OUT
        [--frames N] [--gate-only]
"""

import argparse
import json
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).parent))
import gate_g  # noqa: E402
from u018_a6_analysis import bootstrap  # noqa: E402
from v1_transfer_ceiling import a2_frame, run_dpir, score  # noqa: E402

from gyrorestore.drunet import COLOR_CHECKPOINT_SHA256, load_drunet  # noqa: E402

GROUPS = {"t_d": slice(0, 1), "b": slice(1, 4), "dr": slice(4, 7), "w": None}
ROWS = Path("reports/v1-transfer-ceiling/ceiling.rows.jsonl")
GATE_DB = 0.05


def variants(base, oracle, oracle_w):
    """(label, nuisance, w) for every swap-in and swap-out H."""
    out = []
    for g, idx in GROUPS.items():
        n_in, n_out = base.clone(), oracle.clone()
        if idx is not None:
            n_in[idx], n_out[idx] = oracle[idx], base[idx]
        out.append((f"in_{g}", n_in, oracle_w if g == "w" else None))
        out.append((f"out_{g}", n_out, None if g == "w" else oracle_w))
    return out


def summarise(rows):
    out = {"frames": len(rows), "groups": {}}
    full = [r["oracle"] - r["a2"] for r in rows]
    for g in GROUPS:
        d_in = bootstrap([r[f"in_{g}"] - r["a2"] for r in rows])
        d_out = bootstrap([r["oracle"] - r[f"out_{g}"] for r in rows])
        out["groups"][g] = {"swap_in": {"mean": d_in[0], "ci": d_in[1]},
                            "swap_out": {"mean": d_out[0], "ci": d_out[1]}}  # fmt: skip
    out["full"] = dict(zip(("mean", "ci"), bootstrap(full), strict=True))
    out["sum_swap_in"] = sum(v["swap_in"]["mean"] for v in out["groups"].values())
    top = [max(GROUPS, key=lambda g, r=r: r[f"in_{g}"]) for r in rows]
    out["top_group_count"] = {g: top.count(g) for g in GROUPS}
    out["outputs"] = [g for g, v in out["groups"].items()
                      if v["swap_in"]["ci"][0] > 0 or v["swap_out"]["ci"][0] > 0]  # fmt: skip
    if not out["outputs"] and out["full"]["ci"][0] > 0:
        out["outputs"], out["note"] = list(GROUPS), "non-separable on n = 20"
    out["label"] = "descriptive; 20 dev frames already used for A2"
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--drunet", required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--cache-entries", type=int, default=None)
    parser.add_argument("--frames", type=int, default=20)
    parser.add_argument("--gate-only", action="store_true")
    args = parser.parse_args()
    gate_g.CACHE = args.cache_entries
    device = torch.device(args.device)
    dru = load_drunet(args.drunet, expected_sha256=COLOR_CHECKPOINT_SHA256, channels=3,
                      device=device)  # fmt: skip
    committed = [json.loads(x) for x in ROWS.read_text().splitlines() if x.strip()]
    args.out_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for n, ref_row in enumerate(committed[: 1 if args.gate_only else args.frames]):
        began = time.perf_counter()
        pick = {"video": ref_row["video"], "index": ref_row["index"]}
        frame, base = a2_frame(args.root, pick, device)
        reference = gate_g.stored_reference(
            args.root / "GyroVD_Syn_train" / pick["video"], pick["index"]
        )
        oracle = torch.tensor(ref_row["fit"]["nuisance"], dtype=torch.float64)
        oracle_w = torch.tensor(ref_row["fit"]["w"], dtype=torch.float64)

        def psnr(nuisance, w, frame=frame, reference=reference):
            return score(run_dpir(dru, frame, frame.operator(nuisance, w))[0], reference)["psnr_db"]

        row = {"video": pick["video"], "index": pick["index"],
               "a2": ref_row["a2"]["psnr_db"], "oracle": ref_row["oracle"]["psnr_db"]}  # fmt: skip
        if n == 0:
            gate = {
                "a2": psnr(base, None) - row["a2"],
                "oracle": psnr(oracle, oracle_w) - row["oracle"],
            }
            print("GATE", json.dumps(gate), flush=True)
            if max(abs(v) for v in gate.values()) > GATE_DB:
                raise SystemExit("GATE_FAIL")
            print("GATE_OK", flush=True)
            if args.gate_only:
                return
        for label, nuisance, w in variants(base, oracle, oracle_w):
            row[label] = psnr(nuisance, w)
        row["seconds"] = time.perf_counter() - began
        rows.append(row)
        with (args.out_dir / "rows.jsonl").open("a") as f:
            f.write(json.dumps(row) + "\n")
        print(n, f"{row['seconds']:.0f} s", flush=True)
    summary = summarise(rows)
    (args.out_dir / "summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    print("BREAKDOWN", json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
