#!/usr/bin/env python3
"""019 §25 auditor check: how much did S2b's frozen robust weights engage? Re-runs S2b (same code
path, outputs to OUT) and records, per image, the fraction of support pixels with w < 0.5 (and
< 0.9, median w). Re-run outputs are compared with the committed ones (reproduction).

    python examples/s25_weights.py v1 --root V1CAL_DIR --out DIR
    python examples/s25_weights.py r20 --out DIR
"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import gamma_wrap  # noqa: E402
import v1_t1  # noqa: E402

STATS = []


def patched(real):
    def restore(*args, mask=None, **kw):
        res = real(*args, mask=mask, **kw)
        rb = res.robust.reshape(-1, *mask.shape[-2:])  # V1 ensemble path: per channel (1, 3, H, W)
        w = rb.expand(mask.shape)[mask].float().cpu()
        STATS.append({"lt_0.5": float((w < 0.5).float().mean()),
                      "lt_0.9": float((w < 0.9).float().mean()),
                      "median": float(w.median())})  # fmt: skip
        return res

    return restore


def main():
    mode, rest = sys.argv[1], sys.argv[2:]
    out = Path(rest[rest.index("--out") + 1])
    out.mkdir(parents=True, exist_ok=True)
    if mode == "v1":
        v1_t1.restore_pnp = patched(v1_t1.restore_pnp)
        rest[rest.index("--out") + 1] = str(out / "rows.jsonl")
        sys.argv = ["v1_t1.py", *rest, "--arms", "s2b"]
        v1_t1.main()
    else:
        import r_t1

        gamma_wrap.restore_pnp = patched(gamma_wrap.restore_pnp)
        sys.argv = ["r_t1.py", "run", *rest, "--arms", "s2b"]
        r_t1.main()
    rows = [json.loads(r) for r in (out / "rows.jsonl").open()]
    (out / "weights.jsonl").write_text("".join(
        json.dumps(r | s) + "\n" for r, s in zip(rows, STATS, strict=True)))  # fmt: skip


if __name__ == "__main__":
    main()
