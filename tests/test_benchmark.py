"""G5: metric-domain fixtures and exact case accounting, independent of networks."""

import math

import numpy as np
import pytest
import torch

from gyrorestore.benchmark import (
    V1_GAMMA,
    gyroblur_metrics,
    gyrodvd_ids,
    gyrodvd_metrics,
    read_gyro,
    read_gyrodvd_frame,
    score_predictions,
)


def test_byte_truncation_and_hand_calculated_metrics():
    prediction = torch.full((3, 9, 10), 100.9 / 255)
    reference = np.full((9, 10, 3), 102, dtype=np.uint8)
    result = gyroblur_metrics(prediction, reference)
    assert result["psnr_db"] == pytest.approx(10 * math.log10(255**2 / 4))
    expected_ssim = (2 * 100 * 102 + (255 * 0.01) ** 2) / (100**2 + 102**2 + (255 * 0.01) ** 2)
    assert result["ssim"] == pytest.approx(expected_ssim)
    assert gyroblur_metrics(torch.zeros_like(prediction), reference * 0)["psnr_db"] is None


def test_dvd_rotation_alpha_and_clipping():
    reference = np.arange(8 * 9 * 3, dtype=np.uint8).reshape(8, 9, 3)
    output = np.rot90(reference, -1)
    alpha = np.concatenate([output, np.zeros((*output.shape[:2], 1), dtype=np.uint8)], -1)
    assert gyrodvd_metrics(alpha, reference) == {"psnr_db": None, "ssim": 1.0}
    white = np.full((8, 9, 3), 255, dtype=np.uint8)
    assert gyroblur_metrics(torch.ones(3, 8, 9) * 2, white)["psnr_db"] is None


def test_dvd_exact_ids_and_natural_order():
    sequences = {
        f"scene{s:03}": [f"frame{n}_gt.png" for n in reversed(range(100))] for s in range(77)
    }
    ids = gyrodvd_ids(sequences)
    assert len(ids) == 7392 and ids[0] == "scene000/frame2_gt.png"
    assert ids[95] == "scene000/frame97_gt.png"
    sequences["scene000"][0] = sequences["scene000"][1]
    with pytest.raises(ValueError, match="unique"):
        gyrodvd_ids(sequences)
    with pytest.raises(ValueError, match="77"):
        gyrodvd_ids({})


def test_failure_denominator_and_strict_ids():
    references = {k: np.full((8, 8, 3), 102, dtype=np.uint8) for k in ("a", "b", "c")}
    inputs = {k: torch.full((3, 8, 8), 100 / 255) for k in references}
    predictions = {"a": torch.full((3, 8, 8), 101 / 255), "b": torch.full((3, 8, 8), float("nan"))}
    rows = score_predictions(inputs, references, predictions)
    assert len(rows) == 3 and rows[0]["failure"] is None
    assert rows[1]["failure"] == "nonfinite_output" and rows[2]["failure"] == "missing_output"
    assert rows[1]["metrics"] == gyroblur_metrics(inputs["b"], references["b"])
    assert rows[2]["used_input_fallback"]
    with pytest.raises(ValueError, match="IDs"):
        score_predictions(inputs, {"z": references["a"]}, predictions)
    with pytest.raises(ValueError, match="IDs"):
        score_predictions(inputs, references, {"extra": inputs["a"]})
    predictions["a"] = torch.ones(3, 7, 8)
    assert score_predictions(inputs, references, predictions)[0]["failure"] == "shape_mismatch"


@pytest.mark.parametrize(
    "reference", [np.zeros((9, 9, 3), dtype=float), np.zeros((9, 9), dtype=np.uint8)]
)
def test_bad_reference(reference):
    with pytest.raises(ValueError):
        gyroblur_metrics(torch.zeros(3, 9, 9), reference)


def test_bad_prediction_and_dvd_dtype():
    ref = np.zeros((9, 9, 3), dtype=np.uint8)
    with pytest.raises(ValueError):
        gyroblur_metrics(torch.ones(3, 9, 9) * float("nan"), ref)
    with pytest.raises(ValueError):
        gyrodvd_metrics(ref.astype(float), ref)


def test_read_gyro_preserves_nanoseconds(tmp_path):
    p = tmp_path / "gyro.txt"
    p.write_text("1309154983495295 0.1 -0.2 0.3\n1309154988251337 0 0 0\n")
    times, rates = read_gyro(p)
    assert times.dtype == np.int64 and times[1] - times[0] == 4756042
    assert rates.shape == (2, 3)


@pytest.mark.parametrize("content", ["", "1 2 3", "2 0 0 0\n1 0 0 0", "1 nan 0 0"])
def test_read_gyro_rejects_malformed(tmp_path, content):
    p = tmp_path / "gyro.txt"
    p.write_text(content)
    with pytest.raises(ValueError, match="require"):
        read_gyro(p)


def test_read_gyrodvd_frame_conventions(tmp_path):
    from PIL import Image

    video = tmp_path / "0420/VID_x"
    for folder in ("blur", "gt", "meta_info"):
        (video / folder).mkdir(parents=True)
    landscape = np.zeros((2, 3, 3), np.uint8)
    landscape[0, 2] = 255  # top-right pixel
    name = "000003_1000000500_1000040500_1000060500_avg15"
    Image.fromarray(landscape).save(video / f"blur/{name}_blur.png")
    Image.fromarray(landscape // 2).save(video / f"gt/{name}_gt.png")
    (video / "meta_info/gyro.csv").write_text("0.1,0.2,0.3,1000000000\n0.1,0.2,0.3,1000002500\n")
    frame = read_gyrodvd_frame(video, 3)
    assert frame["blur"].shape == (3, 2, 3)  # rotated to portrait
    assert frame["blur"][2, 1].max() == 1.0  # top-right -> bottom-right after clockwise turn
    np.testing.assert_allclose(frame["sharp"][2, 1, 0], (127 / 255) ** V1_GAMMA, rtol=1e-6)
    np.testing.assert_allclose(frame["times"], [0.0, 2.5e-6])
    assert frame["start"] == pytest.approx(5e-7) and frame["end"] == pytest.approx(6.05e-5)
    with pytest.raises(ValueError):
        read_gyrodvd_frame(video, 4)
    (video / "meta_info/gyro.csv").write_text("0.1,0.2,1000000000\n")
    with pytest.raises(ValueError):
        read_gyrodvd_frame(video, 3)
    (video / "meta_info/gyro.csv").write_text("0.1,0.2,0.3,2\n0.1,0.2,0.3,1\n")
    with pytest.raises(ValueError):
        read_gyrodvd_frame(video, 3)
