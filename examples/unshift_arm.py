#!/usr/bin/env python3
"""019 §12 unshift arm (auditor rule, committed before output), folded into R2a's job.

choose   UNSHIFT_BASE R2a iff R2a's summary is complete, its §12.1 primary vs R1 is >= +0.2 dB with
         cluster CI low > 0, and V1 no-harm PASS (the §12.2 replacement rule); otherwise A7.
summary  the arm's own gate (exactly the 150 subset ids, unique) and the method FAIR baseline:
         mean FAIR with unshift, and Delta vs the same restorer's dense2px rows (cluster bootstrap).

    python examples/unshift_arm.py choose R2A_SUMMARY_JSON
    python examples/unshift_arm.py summary UNSHIFT_ROWS DENSE2PX_ROWS [ROOT]
"""

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from s_dev_split import segments  # noqa: E402
from s_fair_eval import cluster_bootstrap, stream  # noqa: E402


def choose(summary):
    vs = summary.get("vs_r1")
    ok = (
        "verdict" not in summary
        and vs is not None
        and vs["delta"] >= 0.2
        and vs["ci95_cluster"][0] > 0
        and summary.get("v1_no_harm", {}).get("check") == "PASS"
    )
    return "R2a" if ok else "A7"


def complete(rows):
    ids = json.loads(Path("reports/u018-subset150.json").read_text())["ids"]
    return len(rows) == len(ids) and sorted(r["id"] for r in rows) == sorted(ids)


def summarise(rows, dense, root):
    if not complete(rows):
        return {"cases": len(rows), "verdict": "INCOMPLETE: no reading"}
    base = {r["id"]: r["fair_psnr"] for r in dense}
    starts, _ = stream(root)
    label, _ = segments(sorted(set(starts)))
    delta = [r["fair_psnr"] - base[r["id"]] for r in rows]
    return {
        "cases": len(rows),
        "unshift_fair": float(np.mean([r["fair_psnr"] for r in rows])),
        "unshift_ssim": float(np.mean([r["fair_ssim"] for r in rows])),
        "dense2px_fair": float(np.mean([base[r["id"]] for r in rows])),
        "delta": float(np.mean(delta)),
        "ci95_cluster": cluster_bootstrap(delta, [label[starts[r["id"] - 1]] for r in rows]),
    }


def demo():
    good = {"vs_r1": {"delta": 0.3, "ci95_cluster": [0.1, 0.5]}, "v1_no_harm": {"check": "PASS"}}
    assert choose(good) == "R2a"
    assert choose(good | {"verdict": "INCOMPLETE: no reading"}) == "A7"
    assert choose(good | {"v1_no_harm": {"check": "FAIL"}}) == "A7"
    assert choose({"vs_r1": {"delta": 0.3, "ci95_cluster": [-0.1, 0.5]}}) == "A7"
    assert choose({}) == "A7"
    assert not complete([{"id": 14}])


def main():
    demo()
    if sys.argv[1] == "choose":
        path = Path(sys.argv[2])
        summary = json.loads(path.read_text()) if path.exists() else {}
        base = choose(summary)
        print(
            "UNSHIFT_BASE",
            base,
            json.dumps({k: summary.get(k) for k in ("verdict", "vs_r1", "v1_no_harm")}),
            flush=True,
        )
        print(base)
    else:
        load = lambda p: [json.loads(x) for x in Path(p).read_text().splitlines()]  # noqa: E731
        root = Path(sys.argv[4]) if len(sys.argv) > 4 else Path("data/GyroBlur-Synth")
        print(json.dumps(summarise(load(sys.argv[2]), load(sys.argv[3]), root), indent=1))


if __name__ == "__main__":
    main()
