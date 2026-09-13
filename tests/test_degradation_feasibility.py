"""Continuous-path invariants, independent degradation draws and guarded execution."""

import json

import numpy as np
import pytest
import torch

from gyrorestore import degradation_feasibility as d
from gyrorestore.motion_field import MotionField


def test_slerp_preserves_analytic_path_endpoints_and_midpoint():
    k = np.array([[100.0, 0, 32], [0, 100.0, 8], [0, 0, 1]])

    def rotation(a):
        return np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]])

    points = np.stack([k @ rotation(a) @ np.linalg.inv(k) for a in np.linspace(-0.02, 0.02, 9)])
    actual = d.resample(points, 33, k)
    expected = np.stack([k @ rotation(a) @ np.linalg.inv(k) for a in np.linspace(-0.02, 0.02, 33)])
    np.testing.assert_allclose(actual, expected, atol=1e-12)
    np.testing.assert_allclose(actual[16], np.eye(3), atol=1e-12)
    with pytest.raises(ValueError, match="odd"):
        d.resample(points, 4, k)


def test_overlay_midpoint_and_support():
    sharp = np.arange(16 * 64).reshape(16, 64).astype(float)
    np.testing.assert_array_equal(d.overlay(sharp, 0), sharp)
    shifted = d.overlay(sharp, 4)
    np.testing.assert_array_equal(shifted[6:9, 29:42], sharp[6:9, 25:38])
    assert not np.array_equal(shifted, sharp)
    with pytest.raises(ValueError, match="support"):
        d.overlay(sharp, 17)


def test_all_degradations_deterministic_and_saturation_defined():
    sharp = np.full((16, 64), 0.9, np.float32)
    sharp[6:9, 25:38] = 0.4
    base = MotionField(
        np.zeros((8, 32, 16), np.float32), np.repeat(np.eye(3)[None], 9, axis=0), sharp.shape
    ).operator()
    ops, mask, cases = d.observations(sharp, base, "000001")
    _, _, again = d.observations(sharp, base, "000001")
    assert set(ops) == {9, 33, 129} and mask.any()
    assert len(cases) == 10
    for a, b in zip(cases, again, strict=True):
        np.testing.assert_array_equal(a[2], b[2])
    values = {name: array for name, _, array in cases}
    clean = d.render(sharp, base.homographies.double().numpy(), base.weights.double().numpy())
    noise = np.random.default_rng(160001).normal(0, 0.01, sharp.shape)
    np.testing.assert_allclose(
        values["saturation_2"], np.minimum(2 * clean, 1) / 2 + noise, atol=1e-7
    )
    assert not np.array_equal(values["moving_4"], values["matched"])
    assert not np.array_equal(values["signal_0.002"], values["matched"])


@pytest.mark.parametrize("failure", [False, True])
def test_guarded_run_and_failure_retention(tmp_path, monkeypatch, failure):
    gyro = tmp_path / "gyro.txt"
    gyro.write_text("0 0 0 0\n1 0 0 0")
    selection = tmp_path / "selection.json"
    spec = {"gyro_sha256": d.sha256(gyro), "samples": [{"id": "000001"}, {"id": "005238"}]}
    selection.write_text(json.dumps(spec))
    gate = tmp_path / "gate.json"

    def bind():
        gate.write_text(
            json.dumps(
                {"accepted_baselines": ["ircnn_fixed"], "selection_sha256": d.sha256(selection)}
            )
        )

    bind()
    op = MotionField(
        np.zeros((16, 32, 16), np.float32), np.repeat(np.eye(3)[None], 9, axis=0), (32, 64)
    ).operator()
    sharp = np.full((32, 64), 0.2, np.float32)
    observed = np.full((32, 64), 0.1, np.float32)
    monkeypatch.setattr(d, "prepare_case", lambda *a: (sharp, observed, {"matched": op}, op.mask))
    monkeypatch.setattr(
        d, "observations", lambda *a: ({9: op}, op.mask, [("matched", 9, observed)])
    )
    monkeypatch.setattr(d, "load_stages", lambda *a, **k: [torch.nn.Identity()] * 8)

    def forward(*a, **k):
        if failure:
            raise RuntimeError("fixture failure")
        return torch.from_numpy(observed + 0.01)[None], [{"converged": True}]

    monkeypatch.setattr(d.PenaltyHQS, "forward", forward)
    report = d.run(selection, gyro, gate, "unused", tmp_path / "out", device="cpu")
    assert len(report["rows"]) == 2 and all(bool(r["failure"]) == failure for r in report["rows"])
    gate.write_text(json.dumps({"accepted_baselines": [], "selection_sha256": d.sha256(selection)}))
    with pytest.raises(ValueError, match="gate"):
        d.run(selection, gyro, gate, "unused", tmp_path / "bad")
    bind()
    original = gyro.read_text()
    gyro.write_text("changed")
    with pytest.raises(ValueError, match="checksum"):
        d.run(selection, gyro, gate, "unused", tmp_path / "bad")
    gyro.write_text(original)
    spec["samples"] = []
    selection.write_text(json.dumps(spec))
    bind()
    with pytest.raises(ValueError, match="two fixed"):
        d.run(selection, gyro, gate, "unused", tmp_path / "missing", device="cpu")
