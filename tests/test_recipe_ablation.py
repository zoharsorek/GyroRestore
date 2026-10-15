"""019 §9F RecipeNet ablation: S draws expressible, step 0 = base, pixel gyro, C4 rank, splits."""

import json
import math
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "examples"))
from recipe_ablation import (  # noqa: E402
    ARMS,
    GYRO_SAMPLES,
    PX,
    V1,
    RecipeNet,
    S,
    base,
    bounds,
    pixel_gyro,
    rank,
    rank_frames,
    s_check_cases,
    sealed,
    summarise,
    v1_dev_videos,
    v1_splits,
)

from gyrorestore import recipe as corruption  # noqa: E402
from gyrorestore.benchmark import K  # noqa: E402
from gyrorestore.geometry import exposure_homographies  # noqa: E402


def rotation_log(r):
    angle = math.acos(max(-1.0, min(1.0, (float(torch.trace(r)) - 1) / 2)))
    skew = torch.stack([r[2, 1] - r[1, 2], r[0, 2] - r[2, 0], r[1, 0] - r[0, 1]])
    return skew * (angle / (2 * math.sin(angle))) if angle > 1e-12 else skew / 2


def test_every_s_draw_is_undone_by_a_recipe_inside_the_bound():
    """C2: offset, bias and axis draws at strength 1 are expressible; scale and noise off."""
    times = torch.linspace(-0.019, 0.067, 19, dtype=torch.float64)
    clean = torch.stack([0.4 + 3 * times, -0.3 + 2 * times, 0.2 - times], 1)  # linear: exact
    k = torch.tensor(K, dtype=torch.float64)
    bound = bounds()
    kinds = ("offset", "bias", "axis")
    gen = torch.Generator().manual_seed(0)
    for _ in range(200):
        draw = corruption.draw_corruption(1, 19, 1.0, kinds=kinds, generator=gen)
        measured = corruption.corrupt(times[None], clean[None], draw)[0]
        dr = rotation_log(draw["rotation"][0].T)
        fix = torch.cat([-draw["offset"][0], draw["bias"][0, 0], dr, torch.zeros_like(dr)])
        assert torch.all(fix.abs() <= bound + 1e-12)
        want, _ = exposure_homographies(times, clean, k, 0.0, 0.048, samples=9)
        got, _ = exposure_homographies(times, measured, k, 0.0, 0.048, samples=9,
                                       nuisance=fix[:7], translation=fix[7:])  # fmt: skip
        assert torch.allclose(got / got[:, 2:, 2:], want / want[:, 2:, 2:], atol=1e-6)


def test_bounds_cover_the_s_draws_and_keep_w_at_three_sd():
    b = bounds()
    assert b[0] >= 0.005 and torch.all(b[1:4] >= 0.05) and torch.all(b[4:7] >= math.radians(1))
    assert torch.all(b > 0) and b.shape == (10,)


def frame(dataset, h=40, w=56):
    rng = np.random.default_rng(dataset)
    return {"dataset": dataset, "blur": rng.random((h, w, 3), dtype=np.float32),
            "times": np.linspace(-0.05, 0.1, 40), "rates": rng.normal(size=(40, 3)),
            "start": 0.0, "end": 0.04, "k": K, "align": np.eye(3)}  # fmt: skip


def test_step_zero_is_the_base_for_every_arm_and_outputs_stay_bounded():
    for arm in ARMS:
        net = RecipeNet(arm, bounds())
        for dataset in (V1, S):
            assert torch.equal(net(frame(dataset), "cpu"), base(dataset))
        with torch.no_grad():
            last = net.table if arm == "constant" else net.head[-1].bias
            last.fill_(100.0)
        out = net(frame(S), "cpu")
        assert torch.all(out.abs() <= bounds() + 1e-12)


def test_pixel_gyro_is_blur_extent_in_pixels():
    f = frame(V1)
    f["rates"] = np.tile([0.0, 0.5, 0.0], (40, 1))  # yaw about the camera y axis
    out = pixel_gyro(f).view(3, GYRO_SAMPLES)
    assert torch.allclose(out[1], torch.full((GYRO_SAMPLES,), K[0, 0] * 0.5 * 0.04 / PX))
    assert torch.all(out[0] == 0) and torch.all(out[2] == 0)


def rows(gains):
    out = []
    for i, g in enumerate(gains):
        out.append({"set": "v1", "video": f"v{i % 8}", "index": i, "recipe_psnr": 30.0 + g})
    return out


def test_rank_keeps_the_simpler_arm_unless_the_margin_holds():
    flat = rows([0.0] * 40)
    small = rows([0.1 + 0.01 * (i % 3) for i in range(40)])
    big = rows([0.5 + 0.01 * (i % 3) for i in range(40)])
    assert rank({"constant": flat, "gyro": small, "image": small})["chosen"] == "constant"
    assert rank({"constant": flat, "gyro": small, "image": small})["label"].startswith("recal")
    assert rank({"constant": flat, "gyro": big, "image": big})["chosen"] == "gyro"
    assert rank({"constant": flat, "gyro": small, "image": big})["chosen"] == "image"


def test_readings_are_frozen_and_disjoint():
    videos = v1_dev_videos()
    calibration = {p["video"] for p in json.loads(Path("reports/v1-a2-calibration.json")
                                                  .read_text())["frames"]}  # fmt: skip
    assert len(videos) == 23 and not set(videos) & calibration
    picks = rank_frames()
    assert len(picks) == 40 and len({v for v, _ in picks}) == 8 and picks == rank_frames()
    assert all(1 <= i <= 100 for _, i in picks)
    cases = s_check_cases()
    subset = set(json.loads(Path("reports/u018-subset150.json").read_text())["ids"])
    dev = set(json.loads(Path("reports/s-dev-split.json").read_text())["dev_ids"])
    assert len(cases) == 40 and set(cases) <= dev and not set(cases) & subset


def test_rank_and_eval_splits_partition_the_23_dev_videos():
    rank_videos, eval_videos = v1_splits()
    assert len(rank_videos) == 8 and len(eval_videos) == 15
    assert sorted(rank_videos + eval_videos) == v1_dev_videos()
    assert {v for v, _ in rank_frames()} == set(rank_videos)


def test_s_check_fails_only_on_clear_harm():
    def s_rows(gains):
        return [{"set": "s", "video": i, "index": i, "base": 30.0, "recipe_psnr": 30.0 + g}
                for i, g in enumerate(gains)]  # fmt: skip

    assert summarise(s_rows([-0.3 + 0.01 * (i % 3) for i in range(40)]))["s"]["check"] == "FAIL"
    assert summarise(s_rows([-0.05 + 0.01 * (i % 3) for i in range(40)]))["s"]["check"] == "PASS"
    noisy = [(-1) ** i * 2.0 - 0.15 for i in range(40)]  # mean -0.15 but CI spans 0
    assert summarise(s_rows(noisy))["s"]["check"] == "PASS"


def test_committed_splits_file_matches_the_code():
    stored = json.loads(Path("reports/v1-dev-splits.json").read_text())
    rank_videos, eval_videos = v1_splits()
    assert stored["rank_videos"] == rank_videos and stored["eval_videos"] == eval_videos
    assert [tuple(x) for x in stored["rank_frames"]] == rank_frames()


def test_training_refuses_to_start_if_an_eval_video_is_present(tmp_path):
    (tmp_path / "GyroVD_Syn_train" / v1_splits()[0][0]).mkdir(parents=True)
    sealed(tmp_path)  # a rank video is fine
    (tmp_path / "GyroVD_Syn_train" / v1_splits()[1][0]).mkdir(parents=True)
    with pytest.raises(SystemExit):
        sealed(tmp_path)
