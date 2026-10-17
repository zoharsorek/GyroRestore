"""019 §11 R1: the A7-reproduction abort is A7-only; R1 readings issue with its own CLEAN guard."""

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "examples"))
import r1_summary  # noqa: E402
import s_fair_eval  # noqa: E402

DATA = ROOT / "data/GyroBlur-Synth/train/GyroBlur-Synth_train_starting_point.txt"


def test_reproduction_abort_fires_only_for_the_a7_checkpoint(monkeypatch, tmp_path):
    ckpt = tmp_path / "x.pt"
    ckpt.write_bytes(b"x")
    monkeypatch.setattr(s_fair_eval, "checkpoint_sha", lambda p: s_fair_eval.A7_SHA)
    assert s_fair_eval.checks_reproduction(ckpt, fair_only=False)
    assert not s_fair_eval.checks_reproduction(ckpt, fair_only=True)
    monkeypatch.setattr(s_fair_eval, "checkpoint_sha", lambda p: "0" * 64)
    assert not s_fair_eval.checks_reproduction(ckpt, fair_only=False)


def test_a7_fair_baseline_is_the_committed_merged_file(tmp_path):
    rows = r1_summary.load_a7_fair()
    assert len(rows) == 150
    edited = tmp_path / "rows.jsonl"
    edited.write_text((ROOT / "reports/s-fair-eval/rows.jsonl").read_text() + "\n")
    with pytest.raises(SystemExit):
        r1_summary.load_a7_fair(edited)


@pytest.mark.skipif(not DATA.exists(), reason="S data not mounted")
def test_r1_reading_issues_with_its_own_clean_guard():
    a7 = r1_summary.load_a7_fair()
    sanity = set(json.loads((ROOT / "reports/s-fair-sanity-ids.json").read_text())["ids"])

    def rows(clean_shift):
        out = []
        for r in a7:
            row = {
                "id": r["id"],
                "stored_clean_psnr": r["stored_clean_psnr"],
                "fair_psnr": r["fair_psnr"] + 0.6,
            }
            if r["id"] in sanity:
                row["clean_psnr"] = r["stored_clean_psnr"] + clean_shift
            out.append(row)
        return out

    up = r1_summary.summarise(rows(0.2), a7, [], ROOT / "data/GyroBlur-Synth")
    assert "verdict" not in up and up["clean_guard"]["check"] == "PASS"
    assert up["reading"] == "robustness gain" and abs(up["delta"] - 0.6) < 1e-9
    down = r1_summary.summarise(rows(-0.4), a7, [], ROOT / "data/GyroBlur-Synth")
    assert "verdict" not in down and down["clean_guard"]["check"] == "FAIL"
    assert down["reading"] == "robustness gain"
