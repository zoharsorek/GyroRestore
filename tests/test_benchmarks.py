"""Guard against dropped examples, split drift and comparisons across unmatched scene IDs."""

import csv
import os
from pathlib import Path
from statistics import mean

import numpy as np
import pytest
import torch
from PIL import Image

from gyrorestore.pipeline import Restorer

ROOT = Path(__file__).resolve().parents[1]


def rows(dataset):
    with (ROOT / "benchmarks" / f"{dataset}.csv").open() as f:
        return list(csv.DictReader(f))


def test_synthetic_scorecard():
    scores = rows("gyroblur-synth")
    selected = {r["frame"]: float(r["psnr"]) for r in scores if r["method"] == "selected"}
    gdn = {r["frame"]: float(r["psnr"]) for r in scores if r["method"] == "gdn"}
    assert len(scores) == 1280
    assert selected.keys() == gdn.keys() == {f"{i:06}" for i in range(1, 641)}
    assert sum(selected[k] > gdn[k] for k in selected) == 629
    assert mean(selected.values()) == pytest.approx(27.47395, abs=1e-5)


def test_released_field_solver_comparison():
    records = ROOT / "reproduction/records"
    with (records / "s77-released-field.csv").open() as f:
        scores = list(csv.DictReader(f))
    assert [int(r["frame"]) for r in scores] == list(range(1, 641))
    assert {int(r["score_pixels"]) for r in scores} == {192 * 192}
    assert mean(float(r["gdn_official_display"]) for r in scores) == pytest.approx(
        23.49731, abs=1e-5
    )


def test_real_scorecard():
    scores = rows("gyroblur-real")
    hybrid = {r["scene"]: r for r in scores if r["method"] == "hybrid"}
    selected = {r["scene"]: r for r in scores if r["method"] == "selected"}
    assert set(selected) == set(hybrid) == {f"{i:03}" for i in range(1, 101) if i != 83}
    filtered = {r["scene"]: r for r in scores if r["method"] == "gdn_filtered"}
    observed = {r["scene"]: r for r in scores if r["method"] == "observed"}
    assert observed.keys() == selected.keys()
    assert mean(float(r["topiq"]) for r in observed.values()) == pytest.approx(0.19966, abs=1e-5)
    trees = {r["scene"]: r for r in scores if r["method"] == "trees"}
    assert trees.keys() == selected.keys()
    assert mean(float(r["topiq"]) for r in trees.values()) == pytest.approx(0.30940153, abs=1e-6)
    assert len(scores) == 6 * len(selected)
    assert filtered.keys() == selected.keys()
    topiq_wins = {k for k in selected if float(selected[k]["topiq"]) > float(filtered[k]["topiq"])}
    niqe_wins = {k for k in selected if float(selected[k]["niqe"]) < float(filtered[k]["niqe"])}
    assert (len(topiq_wins), len(niqe_wins), len(topiq_wins & niqe_wins)) == (22, 87, 17)
    wins = [
        k
        for k, a in selected.items()
        if float(a["topiq"]) > float(hybrid[k]["topiq"])
        and float(a["niqe"]) < float(hybrid[k]["niqe"])
    ]
    assert len(wins) == 92
    assert sum(selected[k]["split"] == "sealed" for k in wins) == 64


def test_official_video_test():
    panel = [r for r in rows("gyrovd-test") if r["official"] == "1"]
    ids = {(r["video"], int(r["frame"])) for r in panel}
    videos = (ROOT / "reproduction/records/gyrovd-test-videos.txt").read_text().splitlines()
    assert len(panel) == 7392
    assert ids == {(v, i) for v in videos for i in range(3, 99)}
    gain = mean(float(r["trees_psnr"]) - float(r["gdn_psnr"]) for r in panel)
    assert gain == pytest.approx(0.145686, abs=1e-6)


def test_native_synthetic_prediction():
    data = os.getenv("S_TEST")
    weights = os.getenv("GYRORESTORE_CHECKPOINT")
    if not (data and weights and torch.backends.mps.is_available()):
        pytest.skip("Set S_TEST and GYRORESTORE_CHECKPOINT on an MPS host")
    directory = Path(data)
    y = np.array(Image.open(directory / "avg_blur/000384.png"))
    gt = np.array(Image.open(directory / "sharp/000384.png"))
    pred = Restorer(weights).synthetic(y, np.load(directory / "camera_motion_field/000384.npy"))
    psnr = -10 * np.log10(np.mean(((pred.astype("d") - gt) / 255) ** 2))
    assert psnr == pytest.approx(30.0825, abs=0.001)
