"""019 §11 R1: crop operator conjugation, no eval leakage, and kill-and-resume reproducibility."""

import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "examples"))
import r1_train  # noqa: E402
from r1_train import crop_homographies  # noqa: E402

from gyrorestore.benchmark import K  # noqa: E402

DRUNET = Path(os.environ.get("R1_DRUNET", Path.home() / "thesis/weights/drunet_color.pth"))
A7 = os.environ.get("R1_A7")
DATA = ROOT / "data/GyroBlur-Synth/train/sharp"


def test_crop_conjugation_equals_a_shifted_principal_point():
    k = torch.tensor(K, dtype=torch.float64)
    angle = torch.tensor(0.01)
    r = torch.tensor(
        [
            [torch.cos(angle), -torch.sin(angle), 0.0],
            [torch.sin(angle), torch.cos(angle), 0.0],
            [0.0, 0.0, 1.0],
        ],
        dtype=torch.float64,
    )
    r = r @ torch.tensor([[1.0, 0, 0.004], [0, 1, -0.003], [-0.004, 0.003, 1]], dtype=torch.float64)
    h = (k @ r @ torch.linalg.inv(k))[None]
    shifted = k.clone()
    shifted[0, 2] -= 300
    shifted[1, 2] -= 200
    want = shifted @ r @ torch.linalg.inv(shifted)
    assert torch.allclose(crop_homographies(h, 300, 200)[0], want, atol=1e-9)


@pytest.mark.skipif(not DATA.exists(), reason="S train data not mounted")
def test_training_ids_exclude_every_dev_id():
    from r1_train import train_ids

    dev = set(json.loads((ROOT / "reports/s-dev-split.json").read_text())["dev_ids"])
    ids = train_ids(ROOT / "data/GyroBlur-Synth")
    assert len(ids) == 4917 and not dev & set(ids)


@pytest.mark.skipif(not (A7 and DRUNET.exists() and DATA.exists()), reason="needs A7, DRUNet, data")
def test_kill_and_resume_reproduces_the_uninterrupted_run(tmp_path):
    def run(out, *extra):
        cmd = [
            sys.executable,
            str(ROOT / "examples/r1_train.py"),
            "--drunet",
            str(DRUNET),
            "--a7",
            A7,
            "--out",
            str(out),
            "--device",
            "cpu",
            "--workers",
            "0",
            "--samples",
            "16",
            "--crop",
            "64",
            "--iterations",
            "1",
            "--cg-steps",
            "2",
            "--train-limit",
            "3",
            *extra,
        ]
        subprocess.run(cmd, check=True, cwd=ROOT, capture_output=True)

    run(tmp_path / "straight")
    run(tmp_path / "killed", "--stop-after", "8")
    run(tmp_path / "killed")  # resumes from its own checkpoint
    a = torch.load(tmp_path / "straight/ckpt.pt", weights_only=False)
    b = torch.load(tmp_path / "killed/ckpt.pt", weights_only=False)
    assert a["state"]["step"] == b["state"]["step"] == 2
    assert np.allclose(a["state"]["losses"], b["state"]["losses"], rtol=0, atol=1e-7)
    wa = torch.load(tmp_path / "straight/r1_end.pt")
    wb = torch.load(tmp_path / "killed/r1_end.pt")
    assert all(torch.allclose(wa[k], wb[k], atol=1e-7) for k in wa)


def test_valid_mask_is_bit_identical_to_the_operator_mask():
    from s_fair_eval import SHAPE, converted

    from gyrorestore.motion_field import encode, generate
    from gyrorestore.operator import MotionBlur, valid_mask
    from gyrorestore.recipe import centre_shift

    t = (np.arange(11) * 4_761_905).astype(np.int64)
    w = np.tile([0.4, -0.3, 0.6], (11, 1)) + np.linspace(0, 0.2, 11)[:, None]
    for d in ([0.0, 0.0], [420.0, -310.0], [-499.0, 499.0]):
        poses = centre_shift(generate(t, w, K, SHAPE).point_homographies, np.array(d))
        h, wt = converted(encode(poses, SHAPE), "dense2px")
        want = MotionBlur(h.float(), wt.float(), SHAPE, cache_entries=0).mask
        assert torch.equal(valid_mask(h.float(), wt.float(), SHAPE), want)


def test_seed_tag_gives_a_disjoint_stream_and_r1_default_is_unchanged():
    from s_fair_eval import stream

    root = ROOT / "data/GyroBlur-Synth"
    if not (root / "train/sharp").exists():
        pytest.skip("S train not available")
    ids = r1_train.train_ids(root)[:1]
    starts, st = stream(root)
    r1 = r1_train.FairSamples(root, ids, starts, st, 0, 128)
    assert r1.tag == 2_000_000  # R1's stream, as run
    a, b = r1[0], r1_train.FairSamples(root, ids, starts, st, 0, 128, 3_000_000)[0]
    assert not torch.equal(a["h"], b["h"])


@pytest.mark.skipif(not (A7 and DRUNET.exists() and DATA.exists()), reason="needs A7, DRUNet, data")
@pytest.mark.parametrize("idle, budget", [(-1.0, 1.0), (1.0, 1e-9)])
def test_gate_stops_on_idle_or_fixes_n(tmp_path, idle, budget):
    cmd = [sys.executable, "examples/r1_train.py", "--drunet", str(DRUNET), "--start", A7,
           "--out", str(tmp_path), "--device", "cpu", "--workers", "0", "--samples", "40",
           "--crop", "64", "--iterations", "1", "--cg-steps", "2", "--train-limit", "6",
           "--gate", "--gate-mark", "1", "--gate-span", "1", "--gate-idle", str(idle),
           "--budget-hours", str(budget)]  # fmt: skip
    run = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True)
    saved = torch.load(tmp_path / "ckpt.pt", weights_only=False)["state"]
    if idle < 0:  # every pace fails the gate: checkpoint at step 2, exit 3, no end weights
        assert run.returncode == 3 and "GATE_IDLE_FAIL" in run.stdout
        assert saved["step"] == 2 and not (tmp_path / "r1_end.pt").exists()
    else:  # a tiny budget fixes N to what is already done: training ends at step 2
        assert run.returncode == 0 and "N_FIXED" in run.stdout
        assert saved["n_fixed"] == saved["done"] == 16


def test_training_light_is_full_frame_light_y_then_cropped():
    """§13: full-frame light, then cropped, equals the eval mask's crop (no truncation)."""
    from s_fair_eval import light_y

    full = torch.zeros(64, 64, 3)
    full[30, 33, 0] = 0.99  # saturated 1 px left of the crop (columns 34+)
    ds = r1_train.FairSamples(None, [], None, None, 0, 32, light="y")
    window = (slice(16, 48), slice(34, 66))
    got = ds.saturation(full, None)[window]
    assert np.array_equal(got, light_y(full)[window]) and got[14, :2].any()
    assert not light_y(full[window])[14, :2].any()  # computing on the crop would truncate
