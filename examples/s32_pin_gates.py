#!/usr/bin/env python3
"""019 §32: pin each gate script's transitive repository closure {path: sha256} (ScriptEvaluator).
Run only in an audit-noted commit: python examples/s32_pin_gates.py
"""

from __future__ import annotations

import json

from gyrorestore.training.evaluation.script import PINS, closure, git

GATES = ("examples/s31_recipe.py", "examples/s30_predictor.py", "examples/r27_refiner.py",
         "examples/s31_eval.py")  # fmt: skip


def main() -> None:
    closures = {g: closure(g) for g in GATES}
    PINS.write_text(json.dumps({"base_commit": git("rev-parse", "HEAD"), "closures": closures},
                               indent=1, sort_keys=True) + "\n")  # fmt: skip
    print({g: len(c) for g, c in closures.items()})


if __name__ == "__main__":
    main()
