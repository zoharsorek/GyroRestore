"""019 §32 tile loss mask: add s30_table.tile_record's fields to existing whole-frame records (the
s32-dev-r1 set, generated before the mask existed), rewriting each record and its sha256 sidecar.
Records already carrying the current operator's map are skipped.

    .venv/bin/python examples/s32_tile_backfill.py DIR [--part i/n]
"""

from __future__ import annotations

import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).parent))
import s30_table as tab  # noqa: E402
from head_cache import write  # noqa: E402
from s_fair_eval import stream  # noqa: E402
from s_solver_check import ROOT  # noqa: E402

from gyrorestore import hprime, perturb, rsblur  # noqa: E402
from gyrorestore.training.datasets.frames import frame_paths  # noqa: E402


def main() -> None:
    root = Path(sys.argv[1])
    i, n = map(int, (sys.argv[sys.argv.index("--part") + 1] if "--part" in sys.argv else "0/1")
                    .split("/"))  # fmt: skip
    starts, st = stream(ROOT)
    mats = rsblur.matrices()
    paths = [p for split in ("train", "val") for p in frame_paths(str(root), split)]
    for path in paths[i::n]:
        (row,) = torch.load(path, weights_only=False)
        if row.get("tile_operator") == hprime.OPERATOR:
            continue
        p = perturb.Perturbation(**row["perturbation"])
        row |= tab.tile_record(int(row["case"]), int(row["draw"]), p, row["sharp"].numpy(),
                               row["light"].numpy(), float(row["sigma_n"]), len(row["weights"]),
                               starts, st, mats)  # fmt: skip
        write([row], path)
        print("TILES", path.name, f"{float((row['tile_rms'].float() > 1.0).float().mean()):.3f}",
              flush=True)  # fmt: skip
    print("BACKFILL_DONE", flush=True)


if __name__ == "__main__":
    main()
