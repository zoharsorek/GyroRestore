"""019 §13 readings: identical arms read 0 and the head is not adopted; a V1 drop trips the stop."""

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "examples"))
import s13_summary as s  # noqa: E402

DATA = ROOT / "data/GyroBlur-Synth"


@pytest.mark.skipif(not (DATA / "train").exists(), reason="needs S train")
def test_identical_arms_and_v1_stop():
    rows = s.load(ROOT / "reports/r2a/rows.jsonl")
    v1 = s.load(ROOT / "reports/r2a/transfer.rows.jsonl")
    r1 = s.load(ROOT / "reports/r1/transfer.rows.jsonl")
    out = s.summarise(rows, rows, rows, v1, v1, r1, DATA)
    assert out["head"]["delta_B_minus_A"] == 0 and not out["head"]["adopted"]
    assert not out["v1_stop_signal"]
    worse = [json.loads(json.dumps(r)) for r in v1]
    for r in worse:
        r["finetuned"]["psnr_db"] = r["frozen"]["psnr_db"] - 0.5
    assert s.summarise(rows, rows, rows, worse, v1, r1, DATA)["v1_stop_signal"]
    assert s.summarise(rows[:-1], rows, rows, v1, v1, r1, DATA)["verdict"].startswith("INCOMPLETE")
