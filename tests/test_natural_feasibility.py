"""Independent renderer parity, immutable gyro hypotheses and conditional quality gates."""

import json
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from PIL import Image

from gyrorestore import natural_feasibility as n
from gyrorestore.motion_field import MotionField


def test_independent_renderer_and_adjoint_gate():
    poses = np.repeat(np.eye(3)[None], 3, axis=0)
    poses[:, 0, 2] = [-0.7, 0.1, 0.9]
    poses[:, 1, 2] = [0.2, -0.4, 0.5]
    weights = np.array([0.25, 0.5, 0.25])
    op = n.MotionBlur(torch.from_numpy(poses), torch.from_numpy(weights), (16, 20))
    rng = np.random.default_rng(127)
    image = rng.random((16, 20))
    expected = n.render(image, poses, weights) * op.mask.numpy()
    np.testing.assert_allclose(
        op.forward(torch.from_numpy(image)[None])[0].numpy(), expected, atol=1e-10, rtol=0
    )
    single = n.MotionBlur(
        torch.from_numpy(poses).float(), torch.from_numpy(weights).float(), (16, 20)
    )
    x = torch.from_numpy(image).float()[None]
    y = torch.from_numpy(rng.random((16, 20))).float()[None]
    left = (single.forward(x) * y).sum()
    right = (x * single.adjoint(y)).sum()
    assert float(abs(left - right) / max(abs(left), abs(right))) <= 1e-5


def test_prepare_determinism_hash_and_time_coverage(tmp_path, monkeypatch):
    p = tmp_path / "sharp.png"
    Image.fromarray(np.full((16, 16, 3), 100, np.uint8)).save(p)
    sample = {
        "id": "000001",
        "start_index": 1,
        "assets": {"sharp": {"path": str(p), "sha256": n.sha256(p)}},
    }
    times = np.arange(15, dtype=np.int64) * 5_000_000 + 1700000000000000000
    rates = np.zeros((15, 3))
    monkeypatch.setattr(n, "K", np.array([[20.0, 0, 8], [0, 20.0, 8], [0, 0, 1]]))
    a = n.prepare_case(sample, times, rates)
    b = n.prepare_case(sample, times, rates)
    np.testing.assert_array_equal(a[1], b[1])
    assert set(a[2]) == {"matched", "gyro_005", "gyro_020", "time_1ms", "time_5ms"}
    assert not torch.equal(a[2]["matched"].homographies, a[2]["gyro_020"].homographies)
    sample["start_index"] = 14
    with pytest.raises(ValueError, match="slice"):
        n.prepare_case(sample, times, rates)
    sample["start_index"] = 4
    with pytest.raises(ValueError, match="coverage"):
        n.prepare_case(sample, times, rates)
    p.write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="checksum"):
        n.prepare_case(sample, times, rates)


def test_gate_requires_both_groups_quality_and_convergence():
    rows = [
        {
            "id": i,
            "method": "ircnn_fixed",
            "failure": None,
            "delta_psnr_db": 2.0,
            "delta_ssim": 0.01,
        }
        for i in ["a", "b"]
    ]
    groups = {"a": "dev", "b": "reserved"}
    assert n.gate(rows, groups) == ["ircnn_fixed"]
    assert n.gate(rows[:1], groups) == []
    rows[1]["delta_ssim"] = -0.01
    assert n.gate(rows, groups) == []
    rows[1]["delta_ssim"] = 0.01
    rows[1]["failure"] = "failed"
    assert n.gate(rows, groups) == []


@pytest.mark.parametrize("failure", [None, "all", "dpir"])
def test_conditional_run_retains_failures(tmp_path, monkeypatch, failure):
    gyro = tmp_path / "gyro.txt"
    gyro.write_text("0 0 0 0\n1 0 0 0")
    selection = tmp_path / "selection.json"
    spec = {
        "gyro_sha256": n.sha256(gyro),
        "samples": [{"id": "1"}, {"id": "2"}],
        "groups": {"1": "dev", "2": "reserved"},
    }
    selection.write_text(json.dumps(spec))
    field = MotionField(
        np.zeros((16, 24, 16), np.float32), np.repeat(np.eye(3)[None], 9, axis=0), (32, 48)
    )

    def prepare(*args):
        op = field.operator()
        return (
            np.full((32, 48), 0.2, np.float32),
            np.full((32, 48), 0.1, np.float32),
            {k: op for k in ["matched", "gyro_005", "gyro_020", "time_1ms", "time_5ms"]},
            op.mask,
        )

    monkeypatch.setattr(n, "prepare_case", prepare)
    monkeypatch.setattr(n, "load_stages", lambda *a, **k: [torch.nn.Identity()] * 8)
    monkeypatch.setattr(n, "load_drunet", lambda *a, **k: object())

    def hqs(self, y, *args, **kwargs):
        if failure == "all":
            raise RuntimeError("fixture failure")
        return y + 0.09, [{"converged": True}]

    monkeypatch.setattr(n.PenaltyHQS, "forward", hqs)
    monkeypatch.setattr(n, "denoise", lambda model, x, s: x + 0.09)

    def pnp(y, forward, adjoint, denoiser, **kwargs):
        return SimpleNamespace(
            image=denoiser(y, 0.01), solves=[SimpleNamespace(image=y, converged=failure is None)]
        )

    monkeypatch.setattr(n, "restore_pnp", pnp)
    report = n.run(selection, gyro, "unused", "unused", tmp_path / "out", device="cpu")
    assert report["mismatch_grid_executed"] == (failure != "all")
    assert len(report["rows"]) == (6 if failure == "all" else 30)
    assert (
        sum(r["failure"] is not None for r in report["rows"])
        == {None: 0, "all": 6, "dpir": 10}[failure]
    )
    gyro.write_text("changed")
    with pytest.raises(ValueError, match="checksum"):
        n.run(selection, gyro, "unused", "unused", tmp_path / "bad", device="cpu")
