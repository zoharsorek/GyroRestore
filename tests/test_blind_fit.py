"""015 A3 blind fit: folds, readings, guard, and GT isolation (M3) on a tiny scene."""

import sys
from pathlib import Path

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "examples"))
import blind_fit  # noqa: E402
import gate_g  # noqa: E402


def test_checkerboard_alternates_in_blocks_and_partitions_the_frame():
    board = blind_fit.checkerboard((192, 256), 64)
    assert board[0, 0] and not board[0, 64] and not board[64, 0] and board[64, 64]
    assert board[:64, :64].all() and board.sum() == (~board).sum()


@pytest.mark.parametrize(
    "delta,ci,expected",
    [(0.3, [0.01, 1], "RECOVERS"), (0.3, [0.0, 1], "NONE"), (-0.3, [-1, -0.01], "HURTS"),
     (-0.3, [-1, 0.0], "NONE"), (0.29, [0.1, 1], "NONE")],
)  # fmt: skip
def test_reading_zones(delta, ci, expected):
    assert blind_fit.reading(delta, ci) == expected


def row(a2, blind, start, final):
    return {"a2": {"psnr_db": a2, "ssim": 0.7}, "blind": {"psnr_db": blind, "ssim": 0.71},
            "heldout_start": start, "heldout_final": final}  # fmt: skip


def test_guard_keeps_a2_where_the_heldout_residual_got_worse():
    rows = [row(28, 28.5, 1.0, 0.9) for _ in range(19)] + [row(28, 22, 1.0, 1.2)]
    out = blind_fit.summarise(rows)
    assert out["guard"]["frames_kept_a2"] == [19]
    assert out["guard"]["delta"] == pytest.approx(0.5 * 19 / 20)
    assert out["delta"] == pytest.approx((0.5 * 19 - 6) / 20)


class Identity:
    """Stand-in restorer: returns the observation (the fit path is what is tested)."""

    def __call__(self, y, sigma, op, mask, context):
        return y, []


def tiny_frame():
    frame = gate_g.Frame.__new__(gate_g.Frame)
    frame.name, frame.device = "tiny", torch.device("cpu")
    frame.times = torch.linspace(-0.02, 0.06, 17, dtype=torch.float64)
    frame.rates = torch.tensor([[0.3, -0.2, 0.1]], dtype=torch.float64).repeat(17, 1)
    frame.start, frame.end = 0.0, 0.04
    frame.k = torch.tensor([[150.0, 0, 63.5], [0, 150.0, 63.5], [0, 0, 1]], dtype=torch.float64)
    frame.align, frame.shape, frame.poses = torch.eye(3, dtype=torch.float64), (128, 128), 9
    g = torch.Generator().manual_seed(0)
    sharp = torch.rand(3, 128, 128, generator=g)
    frame.x = sharp
    frame.y = frame.operator(torch.zeros(7, dtype=torch.float64), None).forward(sharp)
    frame.y_np = frame.y.permute(1, 2, 0).numpy()
    frame.mask = frame.operator(torch.zeros(7, dtype=torch.float64), None).mask
    return frame


def test_the_fit_never_sees_the_sharp_image(monkeypatch):
    frame = tiny_frame()
    frame.x = torch.full_like(frame.x, float("nan"))  # sentinel: any use poisons the fit
    sc = blind_fit.scene(frame)
    assert sc.x is None and "x" not in {k for k, v in sc.__dict__.items() if v is frame.x}
    monkeypatch.setattr(blind_fit, "STEPS", 3)
    monkeypatch.setattr(blind_fit.u018_pilot, "noise_context", lambda *a: ([0.0] * 3, False, 0))
    start = torch.zeros(7, dtype=torch.float64)
    start[0] = 0.005
    nuisance, w, info = blind_fit.blind_fit(Identity(), sc, start, log=lambda *a: None)
    assert torch.isfinite(nuisance).all() and torch.isfinite(w).all()
    assert np.isfinite([info["heldout_start"], info["heldout_final"]]).all()
    assert all(np.isfinite(r["fit_last"]) for r in info["rounds"]) and len(info["rounds"]) == 2
    assert sc.x is None and torch.equal(sc.mask, frame.mask)
