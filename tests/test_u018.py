"""018 pre-launch tests L1-L10 (docs/u018-smoke-spec.md). L5, L7 and L10 need the local data
(and L10 MPS plus the KAIR weights); they are skipped where those are absent."""

import copy
import json
import math
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "examples"))
import u018_pilot as pilot  # noqa: E402
import u018_smoke_dod as dod  # noqa: E402

from gyrorestore.operator import MotionBlur  # noqa: E402
from gyrorestore.unrolled import Unrolled  # noqa: E402

DATA = ROOT / "data/GyroBlur-Synth"
WEIGHTS = Path.home() / "thesis/weights/drunet_color.pth"
needs_data = pytest.mark.skipif(not (DATA / "train/sharp").exists(), reason="no local S data")


@pytest.fixture(autouse=True)
def in_repo(monkeypatch):
    monkeypatch.chdir(ROOT)  # the pilot and checker read reports/ relative to the repo


def passing_report():
    s0a = [json.loads(x) for x in Path(pilot.S0A_ROWS).read_text().splitlines()][:8]
    rows = [
        {"id": r["id"], "psnr": 19.120, "sigma": r["noisy_sigma"], "context": [-3.3, -5.0, -9.0]}
        for r in s0a
    ]
    cg300 = [{"id": r["id"], "psnr": r["noisy_dpirfloor3_psnr"] + 0.05} for r in s0a[:2]]
    proj = {"seconds_per_sample": 0.35, "per_case": 10.0}
    proj["full_scale_units"] = pilot.full_scale_units(0.35, 10.0, 0.0, 15_000, 450, 1.7)
    return {
        "lean": True,
        "units_per_hour": 1.7,
        "mask_cache": {"loaded": True, "seconds": 0.0, "spot_check": True},
        "persisted": True,
        "evals": [
            {"label": "init", "mean_psnr": 19.120, "rows": copy.deepcopy(rows)},
            {"label": "two_thirds", "mean_psnr": 19.2, "rows": copy.deepcopy(rows)},
            {"label": "end", "mean_psnr": 19.3, "rows": copy.deepcopy(rows)},
        ],
        "cg300_check": cg300,
        "criterion": {},
        "projection_measured": proj,
        "step_losses": [0.02] * 25,
        "coverage": {"n": 200, "fallbacks": 2, "lo": [-3.6, -6.0, -12.0], "hi": [-2.5, -4.0, -6.0]},
    }


# L1: every gate passes on a good report, and each fails when its input is broken
def test_l1_checker_passes_a_good_report():
    gates, _ = dod.check(passing_report(), cap=6.0, dry_run=False)
    assert all(gates.values()), [g for g, ok in gates.items() if not ok]


@pytest.mark.parametrize(
    ("gate", "breaks"),
    [
        ("G1_complete", lambda r: r.update(stopped="x")),
        ("G1_complete", lambda r: r["evals"].pop()),
        ("G1b_clip_range", lambda r: r["coverage"].update(lo=[math.inf, 0, 0])),
        ("G2_finite", lambda r: r["evals"][2]["rows"][0].update(psnr=math.nan)),
        ("G2b_train_loss", lambda r: r.update(step_losses=[0.02] * 12 + [math.nan] * 13)),
        ("G2b_train_loss", lambda r: r.update(step_losses=[0.02] * 12 + [0.05] * 13)),
        ("G3_dev_parity", lambda r: r["evals"][0]["rows"][0].update(sigma=1.0)),
        ("G4_cg300_check", lambda r: r["cg300_check"][0].update(psnr=0.0)),
        ("G4_cg300_check", lambda r: r.update(cg300_check=[])),
        ("G5_context", lambda r: r["coverage"].update(fallbacks=21)),
        ("G5b_context_parity", lambda r: r["coverage"].update(hi=[-3.4, -4.0, -6.0])),
        ("G6_formula", lambda r: r["projection_measured"].update(full_scale_units=12302.0)),
        ("S3b_reproduces", lambda r: r["evals"][0].update(mean_psnr=19.2)),
        ("S7_rates", lambda r: r["projection_measured"].update(per_case=20.0)),
        ("S8_mask_cache", lambda r: r["mask_cache"].update(spot_check=False)),
        ("S9_persisted", lambda r: r.pop("persisted")),
    ],
)
def test_l1_each_gate_fails_on_its_broken_input(gate, breaks):
    report = passing_report()
    breaks(report)
    if gate == "S7_rates":  # keep G6_formula consistent so only the rate gate moves
        p = report["projection_measured"]
        p["full_scale_units"] = pilot.full_scale_units(0.35, 20.0, 0.0, 15_000, 450, 1.7)
    gates, _ = dod.check(report, cap=6.0, dry_run=False)
    assert not gates[gate]


def test_l1_empty_report_fails_without_raising():
    gates, _ = dod.check({}, cap=6.0, dry_run=False)
    assert not any(gates[g] for g in ("G1_complete", "G2_finite", "G3_dev_parity", "G6_cost"))


def test_l1_l6_cost_cap_boundary():
    report = passing_report()
    units = report["projection_measured"]["full_scale_units"]
    assert dod.check(report, cap=units, dry_run=False)[0]["G6_cost"]
    assert not dod.check(report, cap=units - 1e-6, dry_run=False)[0]["G6_cost"]


# L2: the 12 Oct unit bug (seconds printed as units)
def test_l2_full_scale_units_by_hand():
    # (1000 * 0.5 + 10 * 10 + 100) s = 700 s = 0.19444 h; x 1.8 units/h = 0.35 units
    assert math.isclose(pilot.full_scale_units(0.5, 10.0, 100.0, 1000, 10, 1.8), 0.35)


# L4: mask cache round trip, keyed by the train-id list
def test_l4_mask_cache_round_trip_and_refusal(tmp_path):
    masks = [np.packbits(np.random.default_rng(i).random(64) > 0.5) for i in range(3)]
    path = tmp_path / "masks.npz"
    built, loaded = pilot.cached_masks(path, [5, 6, 7], lambda: masks)
    assert not loaded
    again, loaded = pilot.cached_masks(path, [5, 6, 7], lambda: pytest.fail("rebuilt"))
    assert loaded and all(np.array_equal(a, b) for a, b in zip(masks, again, strict=True))
    with pytest.raises(ValueError):
        pilot.cached_masks(path, [5, 6, 8], lambda: masks)


# L5: the committed 150 subset is the A1 rule's output
@needs_data
def test_l5_committed_subset_matches_the_rule():
    dev = sorted(json.loads(Path("reports/s-dev-split.json").read_text())["dev_ids"])
    on_disk = {int(p.stem) for p in (DATA / "train/sharp").glob("*.png") if p.stem.isdigit()}
    dev = [i for i in dev if i in on_disk]
    committed = json.loads(Path(pilot.SUBSET).read_text())["ids"]
    assert len(committed) == 150 and committed == pilot.subset150(DATA, dev)


# L7: sample draws depend on (seed, index) only: distinct, reproducible, worker-independent
@needs_data
def test_l7_samples_are_indexed_not_worker_seeded():
    from recipe_train import PAD, windows

    from gyrorestore.geometry import pose_count

    dev = set(json.loads(Path("reports/s-dev-split.json").read_text())["dev_ids"])
    ids = [i for i in range(1, 40) if i not in dev and (DATA / f"train/sharp/{i:06d}.png").exists()]
    ids = ids[:4]
    times, clean = windows(DATA, ids)
    counts = [
        pose_count(t[PAD : PAD + 11], c[PAD : PAD + 11], pilot.K64, 0.0, float(t[PAD + 10]),
                   pilot.SHAPE)
        for t, c in zip(times, clean, strict=True)
    ]  # fmt: skip
    masks = pilot.frame_masks(times, clean, counts, torch.device("cpu"))
    data = pilot.Samples(DATA, ids, times, clean, counts, masks, 1.0, 0, 128)

    def draw(workers):
        loader = torch.utils.data.DataLoader(
            data, batch_size=1, num_workers=workers, collate_fn=pilot.collate,
            worker_init_fn=pilot._one_thread,
        )  # fmt: skip
        return [item for (item,) in loader]

    serial, parallel = draw(0), draw(2)
    for a, b in zip(serial, parallel, strict=True):
        assert torch.equal(a["y"], b["y"]) and torch.equal(a["h"], b["h"])
    assert not torch.equal(serial[0]["y"], serial[1]["y"])


# L8: the data term must use the crop operator's own valid region
def test_l8_crop_mask_is_not_the_cropped_frame_mask():
    shape, crop, shift = (64, 96), (32, 32), 6.0
    poses = torch.eye(3, dtype=torch.float64).repeat(2, 1, 1)
    poses[1, 0, 2] = shift  # one pose sampled 6 px to the right
    weights = torch.full((2,), 0.5, dtype=torch.float64)
    frame = MotionBlur(poses, weights, shape).mask
    top, left = 16, 32  # an interior crop: the frame is valid there, the crop's right edge is not
    shifted = poses.clone()  # the E3 crop operator: same motion in crop coordinates
    crop_mask = MotionBlur(shifted, weights, crop).mask
    cropped = frame[top : top + crop[0], left : left + crop[1]]
    assert cropped.all() and not crop_mask.all()
    assert not bool((cropped <= crop_mask).all())  # the pilot's assert would fire on it


# L9: the context guard survives a checkpoint round trip
def test_l9_checkpoint_round_trips_mlp_prior_and_clip(tmp_path):
    from test_unrolled import tiny_prior

    model = Unrolled(tiny_prior(), features=3, floor=7.65 / 255, bound=2.0).double()
    with torch.no_grad():
        model.mlp[-1].weight.normal_()
        model.lo.copy_(torch.tensor([-5.0, -6.0, -7.0]))
        model.hi.copy_(torch.tensor([-1.0, -2.0, -3.0]))
    torch.save(model.state_dict(), tmp_path / "end.pt")
    fresh = Unrolled(tiny_prior(), features=3, floor=7.65 / 255, bound=2.0).double()
    fresh.load_state_dict(torch.load(tmp_path / "end.pt"))
    for (name, a), b in zip(model.state_dict().items(), fresh.state_dict().values(), strict=True):
        assert torch.equal(a, b), name
    far = fresh.schedule(0.002, context=[-60.0, 9.0, -1.0])
    edge = fresh.schedule(0.002, context=[-5.0, -2.0, -3.0])
    torch.testing.assert_close(far, edge)  # clipped to the recorded range


# L10 (+ L6): the real pilot end to end on MPS, then the real checker on its report
@needs_data
@pytest.mark.skipif(
    not (torch.backends.mps.is_available() and WEIGHTS.exists()), reason="no MPS or weights"
)
def test_l10_end_to_end_dry_run_on_mps(tmp_path):
    def run(out, *extra):
        return subprocess.run(
            [sys.executable, "examples/u018_pilot.py", "--drunet", str(WEIGHTS), "--out", str(out),
             "--device", "mps", "--lean", "--crop", "128", "--iterations", "2", "--cg-steps", "2",
             "--train-limit", "16", "--samples", "6", "--batch", "2", "--dev-limit", "2",
             "--workers", "2", "--mask-cache", str(tmp_path / "masks.npz"),
             "--init-cache", str(tmp_path / "init.json"), "--persist", str(out / "persist"),
             *extra],
            capture_output=True, text=True, timeout=900,
        )  # fmt: skip

    first = run(tmp_path / "a")
    assert first.returncode == 0, first.stderr[-2000:]
    checked = subprocess.run(
        [sys.executable, "examples/u018_smoke_dod.py", str(tmp_path / "a"), "--dry-run"],
        capture_output=True, text=True,
    )  # fmt: skip
    assert checked.returncode == 0, checked.stdout
    second = run(tmp_path / "b", "--arm", "sigma")  # reuses the mask and init caches
    report = json.loads((tmp_path / "b/report.json").read_text())
    assert second.returncode == 0 and report["init_cached"] and report["mask_cache"]["loaded"]
    stopped = run(tmp_path / "c", "--budget", "0.0")  # L6: the in-run cost stop fires
    assert "STOP measured projected cost" in stopped.stdout
    assert "stopped" in json.loads((tmp_path / "c/report.json").read_text())


def test_l1_dry_run_mode_skips_value_gates():
    report = copy.deepcopy(passing_report())
    report["evals"][0]["mean_psnr"] = 5.0  # a value gate that dry runs must not judge
    gates, _ = dod.check(report, cap=6.0, dry_run=True)
    assert "S3b_reproduces" not in gates and all(gates.values())
