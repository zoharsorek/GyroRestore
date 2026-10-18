#!/usr/bin/env python3
"""019 §11 R1 readings (pre-registered in §11, committed before any output).

Primary   Delta = R1-FAIR - A7-FAIR on the 150 (A7-FAIR = reports/s-fair-eval/rows.jsonl),
          cluster bootstrap by gyro segment (10k, rng 0): >= +0.5 and CI low > 0 "robustness
          gain"; +0.2..+0.5 and CI low > 0 "partial"; otherwise "not trainable at this scale".
Gate      as §10c: 150 unique rows and the 20 sanity ids with CLEAN, else INCOMPLETE.
Guards    CLEAN: mean(R1-CLEAN - A7 stored CLEAN) over the 20 sanity ids >= -0.3 dB, else
          "CLEAN guard FAIL"; V1 no-harm on the 20 calibration frames: FAIL iff mean
          (R1 - A7) <= -0.1 dB and bootstrap CI high < 0 (10k, rng 0).
H         headroom on S = A7-CLEAN - R1-FAIR (150): <= 0.3 no H S arm; >= 0.6 H S arm stays;
          otherwise the user's call. Also R1-FAIR - B6-FAIR on the 14 pairs.

  python examples/r1_summary.py R1_ROWS V1_TRANSFER_ROWS
"""

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from s_dev_split import segments  # noqa: E402
from s_fair_eval import SANITY, cluster_bootstrap, complete, stream  # noqa: E402

A7_FAIR_ROWS = Path("reports/s-fair-eval/rows.jsonl")
A7_FAIR_SHA = "cf7555199e42b6919cf42041e672f5e8cebe9a2f57443573b6afe4239db0789b"  # §10c merged


def r1_reading(delta, ci):
    if delta >= 0.5 and ci[0] > 0:
        return "robustness gain"
    if delta >= 0.2 and ci[0] > 0:
        return "partial"
    return "not trainable at this scale"


def h_decision(headroom):
    if headroom <= 0.3:
        return "no H S arm"
    if headroom >= 0.6:
        return "H S arm stays"
    return "user's call"


def v1_no_harm(deltas, draws=10_000):
    rng = np.random.default_rng(0)
    means = [np.mean(rng.choice(deltas, len(deltas))) for _ in range(draws)]
    hi = float(np.percentile(means, 97.5))
    mean = float(np.mean(deltas))
    return {"mean": mean, "ci_high": hi, "check": "FAIL" if mean <= -0.1 and hi < 0 else "PASS"}


def summarise(r1_rows, a7_rows, v1_rows, root=Path("data/GyroBlur-Synth")):
    out = {"cases": len(r1_rows)}
    verdict = complete(r1_rows, json.loads(SANITY.read_text())["ids"])  # no A7-reproduction gate
    if verdict:
        return out | {"verdict": verdict}
    a7 = {r["id"]: r for r in a7_rows}
    starts, _ = stream(root)
    label, _ = segments(sorted(set(starts)))
    delta = [r["fair_psnr"] - a7[r["id"]]["fair_psnr"] for r in r1_rows]
    ci = cluster_bootstrap(delta, [label[starts[r["id"] - 1]] for r in r1_rows])
    clean = [r["clean_psnr"] - r["stored_clean_psnr"] for r in r1_rows if "clean_psnr" in r]
    r1_fair = float(np.mean([r["fair_psnr"] for r in r1_rows]))
    a7_clean = float(np.mean([r["stored_clean_psnr"] for r in r1_rows]))
    pairs = [r for r in r1_rows if "b6_fair_psnr" in r]
    out |= {
        "r1_fair": r1_fair,
        "a7_fair": float(np.mean([a7[r["id"]]["fair_psnr"] for r in r1_rows])),
        "delta": float(np.mean(delta)),
        "ci95_cluster": ci,
        "reading": r1_reading(float(np.mean(delta)), ci),
        "clean_guard": {
            "mean": float(np.mean(clean)),
            "check": "PASS" if np.mean(clean) >= -0.3 else "FAIL",
        },
        "h_headroom": a7_clean - r1_fair,
        "h_decision": h_decision(a7_clean - r1_fair),
        "r1_fair_minus_b6_fair": float(
            np.mean([r["fair_psnr"] - r["b6_fair_psnr"] for r in pairs])
        ),
        "b6_pairs": len(pairs),
    }
    if v1_rows:
        d = [r["finetuned"]["psnr_db"] - r["frozen"]["psnr_db"] for r in v1_rows]
        out["v1_no_harm"] = v1_no_harm(d) | {"frames": len(d)}
    return out


def demo():
    assert r1_reading(0.6, [0.1, 1.0]) == "robustness gain"
    assert r1_reading(0.3, [0.05, 0.6]) == "partial"
    assert r1_reading(0.3, [-0.1, 0.6]) == "not trainable at this scale"
    assert r2a_reading(0.6, [0.1, 1.0]) == "capacity gain"
    assert r2a_reading(0.1, [0.01, 0.2]) == "no gain from crop size at this scale"
    assert h_decision(0.2) == "no H S arm" and h_decision(0.7) == "H S arm stays"
    assert h_decision(0.45) == "user's call"
    assert v1_no_harm([-0.3, -0.2, -0.25, -0.15])["check"] == "FAIL"
    assert v1_no_harm([-0.3, 0.4, -0.2, 0.3])["check"] == "PASS"


R1_ROWS, R1_ROWS_SHA = (
    Path("reports/r1/rows.jsonl"),
    "d553966efb0badb88f621a5fe8220ae666a6cbbdee89c16578f9c53d565925a2",
)


def r2a_reading(delta, ci):
    """§12.1: R2a vs R1-FAIR, R1's scale; a null reads "not at this scale"."""
    if delta >= 0.5 and ci[0] > 0:
        return "capacity gain"
    if delta >= 0.2 and ci[0] > 0:
        return "partial"
    return "no gain from crop size at this scale"


def vs_r1(rows, root=Path("data/GyroBlur-Synth")):
    import hashlib

    if hashlib.sha256(R1_ROWS.read_bytes()).hexdigest() != R1_ROWS_SHA:
        raise SystemExit("R1-FAIR baseline is not the audited §11d file")
    r1 = {r["id"]: r["fair_psnr"] for r in map(json.loads, R1_ROWS.read_text().splitlines())}
    starts, _ = stream(root)
    label, _ = segments(sorted(set(starts)))
    delta = [r["fair_psnr"] - r1[r["id"]] for r in rows]
    ci = cluster_bootstrap(delta, [label[starts[r["id"] - 1]] for r in rows])
    mean = float(np.mean(delta))
    return {"r1_fair": float(np.mean(list(r1.values()))), "delta": mean, "ci95_cluster": ci,
            "reading": r2a_reading(mean, ci)}  # fmt: skip


def load_a7_fair(path=A7_FAIR_ROWS):
    import hashlib

    if hashlib.sha256(path.read_bytes()).hexdigest() != A7_FAIR_SHA:
        raise SystemExit("A7-FAIR baseline is not the §10c merged file")
    return [json.loads(x) for x in path.read_text().splitlines()]


def main():
    demo()
    r1 = [json.loads(x) for x in Path(sys.argv[1]).read_text().splitlines()]
    a7 = load_a7_fair()
    v1 = (
        [json.loads(x) for x in Path(sys.argv[2]).read_text().splitlines()]
        if len(sys.argv) > 2
        else []
    )
    root = (
        Path(sys.argv[3])
        if len(sys.argv) > 3 and sys.argv[3] != "--vs-r1"
        else Path("data/GyroBlur-Synth")
    )
    out = summarise(r1, a7, v1, root)
    if "--vs-r1" in sys.argv and "verdict" not in out:  # §12.1 R2a primary
        out["vs_r1"] = vs_r1(r1, root)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
