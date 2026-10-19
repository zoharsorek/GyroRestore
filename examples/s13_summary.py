#!/usr/bin/env python3
"""019 §13 readings (pre-registered in the doc, committed before any output).

Per arm (A = R2a continued, B = R2a + head) vs the in-job baseline R2a+unshift (same mask):
cluster-bootstrap Δ on the 150, R1's scale. Head adopted iff B − A >= +0.3 dB with CI low > 0 AND
B's V1 no-harm vs R2a PASS. V1 stop signal: any arm's V1 vs R2a FAIL. Also V1 vs R1 (committed
R1 transfer rows, same frames) and A vs B on V1. A null B − A reads "not at this scale".

    python examples/s13_summary.py ROWS_A ROWS_B ROWS_BASE V1_A V1_B [ROOT]
"""

import hashlib
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from r1_summary import r2a_reading, v1_no_harm  # noqa: E402
from s_dev_split import segments  # noqa: E402
from s_fair_eval import SANITY, cluster_bootstrap, complete, stream  # noqa: E402

R1_V1, R1_V1_SHA = (
    Path("reports/r1/transfer.rows.jsonl"),
    "14887f8c110ab4b98654ab2268a8f017a7c3b8b0deffdb95a7396b9e0f311529",
)


def load(path):
    return [json.loads(x) for x in Path(path).read_text().splitlines()]


def frame(r):
    return (r["video"], r["index"])


def compare(rows, base, label, starts):
    b = {r["id"]: r["fair_psnr"] for r in base}
    delta = [r["fair_psnr"] - b[r["id"]] for r in rows]
    ci = cluster_bootstrap(delta, [label[starts[r["id"] - 1]] for r in rows])
    return float(np.mean(delta)), ci


def summarise(a, b, base, v1a, v1b, r1v1, root):
    sanity = json.loads(SANITY.read_text())["ids"]
    gates = {k: complete(rows, sanity) for k, rows in (("A", a), ("B", b), ("base", base))}
    if any(gates.values()):
        return {"verdict": "INCOMPLETE: no reading", "gates": gates}
    starts, _ = stream(root)
    label, _ = segments(sorted(set(starts)))
    out = {"base_fair": float(np.mean([r["fair_psnr"] for r in base]))}
    for name, rows in (("A", a), ("B", b)):
        mean, ci = compare(rows, base, label, starts)
        out[name] = {"fair": float(np.mean([r["fair_psnr"] for r in rows])), "delta": mean,
                     "ci95_cluster": ci, "reading": r2a_reading(mean, ci)}  # fmt: skip
    base_clean = {r["id"]: r["clean_psnr"] for r in base if "clean_psnr" in r}
    for name, rows in (("A", a), ("B", b)):  # descriptive (auditor): FAIR gains bought with CLEAN?
        clean = [r["clean_psnr"] - base_clean[r["id"]] for r in rows if "clean_psnr" in r]
        out[name]["clean_vs_base_mean"] = float(np.mean(clean))
    head, ci = compare(b, a, label, starts)
    r1 = {frame(r): r["finetuned"]["psnr_db"] for r in r1v1}
    v1 = {}
    for name, rows in (("A", v1a), ("B", v1b)):
        vs_r2a = [r["finetuned"]["psnr_db"] - r["frozen"]["psnr_db"] for r in rows]
        vs_r1 = [r["finetuned"]["psnr_db"] - r1[frame(r)] for r in rows]
        v1[name] = {"vs_r2a": v1_no_harm(vs_r2a), "vs_r1_mean": float(np.mean(vs_r1))}
    fa = {frame(r): r["finetuned"]["psnr_db"] for r in v1a}
    v1["B_minus_A_mean"] = float(np.mean([r["finetuned"]["psnr_db"] - fa[frame(r)] for r in v1b]))
    out |= {
        "head": {
            "delta_B_minus_A": head,
            "ci95_cluster": ci,
            "adopted": bool(head >= 0.3 and ci[0] > 0 and v1["B"]["vs_r2a"]["check"] == "PASS"),
            "null_reads": "not at this scale",
        },  # fmt: skip
        "v1": v1,
        "v1_stop_signal": any(v1[k]["vs_r2a"]["check"] == "FAIL" for k in ("A", "B")),
    }
    return out


def main():
    if hashlib.sha256(R1_V1.read_bytes()).hexdigest() != R1_V1_SHA:
        raise SystemExit("R1 V1 rows are not the audited §11d file")
    root = Path(sys.argv[6]) if len(sys.argv) > 6 else Path("data/GyroBlur-Synth")
    args = [load(p) for p in sys.argv[1:6]]
    print(json.dumps(summarise(*args, load(R1_V1), root), indent=1))


if __name__ == "__main__":
    main()
