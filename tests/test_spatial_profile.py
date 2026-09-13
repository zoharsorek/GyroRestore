"""Full-extent engineering profile and independent fixed-region metric checks."""

import json
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from PIL import Image

from gyrorestore import spatial_profile as p


def test_fixed_regions_and_empty_support():
    ref = np.zeros((32, 48), np.float32)
    pred = np.full_like(ref, 0.1)
    result = p.regions(pred, ref, np.ones_like(ref, dtype=bool))
    assert result["full"]["psnr_db"] == pytest.approx(20)
    assert result["center"]["pixels"] == 16 * 24
    assert result["periphery"]["pixels"] == 32 * 48 - 16 * 24
    assert result["center"]["ssim_windows"] == 10 * 18
    empty = p.regions(ref, ref, np.zeros_like(ref, dtype=bool))
    assert empty["full"]["mse"] is None and empty["full"]["ssim"] is None
    assert p.regions(ref, ref, np.ones_like(ref, dtype=bool))["full"]["psnr_db"] is None


def setup(tmp_path, monkeypatch):
    for name, value in [("blur", 100), ("sharp", 110)]:
        Image.fromarray(np.full((32, 48, 3), value, np.uint8)).save(tmp_path / f"{name}.png")
    np.save(tmp_path / "field.npy", np.zeros((16, 24, 16), np.float32))
    samples = [
        {
            "id": "000001",
            **{
                name: {"path": filename, "sha256": p.sha256(tmp_path / filename)}
                for name, filename in [
                    ("blur", "blur.png"),
                    ("sharp", "sharp.png"),
                    ("field", "field.npy"),
                ]
            },
        }
    ]
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps({"samples": samples}))
    parameters = tmp_path / "selected.pt"
    torch.save({"checkpoint_sha256": p.CHECKPOINT_SHA256, "theta": torch.zeros(8)}, parameters)
    monkeypatch.setattr(p, "load_stages", lambda *a, **k: [torch.nn.Identity() for _ in range(8)])
    monkeypatch.setattr(p, "load_drunet", lambda *a, **k: object())
    monkeypatch.setattr(p, "denoise", lambda m, x, s: x)
    return manifest, parameters


@pytest.mark.parametrize("failure", [None, "ircnn", "dpir"])
def test_full_shape_and_retained_failures(tmp_path, monkeypatch, failure):
    manifest, parameters = setup(tmp_path, monkeypatch)
    if failure == "ircnn":

        def fail(*args, **kwargs):
            raise RuntimeError("fixture failure")

        monkeypatch.setattr(p.PenaltyHQS, "forward", fail)
    if failure == "dpir":
        monkeypatch.setattr(
            p,
            "restore_pnp",
            lambda x, *a, **k: SimpleNamespace(
                image=x, solves=[SimpleNamespace(converged=False, iterations=100)]
            ),
        )
    report = p.run(manifest, "unused", "unused", parameters, tmp_path / "out", device="cpu")
    assert len(report["rows"]) == 9 and report["shape"] == [32, 48]
    assert (
        sum(bool(row["failure"]) for row in report["rows"])
        == {None: 0, "ircnn": 7, "dpir": 2}[failure]
    )
    for row in report["rows"]:
        assert row["masked"]["center"]["pixels"] == 16 * 24
        assert np.load(tmp_path / "out" / f"{row['method']}.npy").shape == (32, 48)


def test_provenance_and_shape_rejection(tmp_path, monkeypatch):
    manifest, parameters = setup(tmp_path, monkeypatch)
    torch.save({"checkpoint_sha256": "wrong", "theta": torch.zeros(8)}, parameters)
    with pytest.raises(ValueError, match="scalar"):
        p.run(manifest, "unused", "unused", parameters, tmp_path / "out", device="cpu")
    np.save(tmp_path / "field.npy", np.zeros((16, 16, 16), np.float32))
    with pytest.raises(ValueError, match="checksum"):
        p.run(manifest, "unused", "unused", parameters, tmp_path / "out", device="cpu")
    spec = json.loads(manifest.read_text())
    spec["samples"][0]["field"]["sha256"] = p.sha256(tmp_path / "field.npy")
    manifest.write_text(json.dumps(spec))
    with pytest.raises(ValueError, match="geometry"):
        p.run(manifest, "unused", "unused", parameters, tmp_path / "out", device="cpu")


@pytest.mark.parametrize("budget", [0, -1, True, 1.5])
def test_invalid_budget(tmp_path, budget):
    with pytest.raises(ValueError, match="budget"):
        p.run("unused", "unused", "unused", "unused", tmp_path, cg_steps=budget)


def test_explicit_budget_reaches_both_solvers(tmp_path, monkeypatch):
    manifest, parameters = setup(tmp_path, monkeypatch)
    budgets = []
    original_hqs = p.PenaltyHQS.forward
    original_pnp = p.restore_pnp

    def hqs(self, *args, **kwargs):
        budgets.append(self.cg_steps)
        return original_hqs(self, *args, **kwargs)

    def pnp(*args, **kwargs):
        budgets.append(kwargs["cg_steps"])
        return original_pnp(*args, **kwargs)

    monkeypatch.setattr(p.PenaltyHQS, "forward", hqs)
    monkeypatch.setattr(p, "restore_pnp", pnp)
    report = p.run(
        manifest, "unused", "unused", parameters, tmp_path / "out", device="cpu", cg_steps=300
    )
    assert budgets == [300] * 9
    assert report["cg_steps"] == 300 and report["rtol"] == 1e-5


def test_shuffled_pairing_shared_support_and_validation(tmp_path, monkeypatch):
    supports = []
    original = p.MotionBlur

    def capture_support(*args, **kwargs):
        supports.append(kwargs["mask"].clone())
        return original(*args, **kwargs)

    monkeypatch.setattr(p, "MotionBlur", capture_support)
    manifest, parameters = setup(tmp_path, monkeypatch)
    spec = json.loads(manifest.read_text())
    with pytest.raises(ValueError, match="distinct sorted"):
        p.run(
            manifest,
            "unused",
            "unused",
            parameters,
            tmp_path / "bad",
            device="cpu",
            include_shuffled=True,
        )
    field = np.zeros((16, 24, 16), np.float32)
    field[:, :, 0::2] = 0.25
    np.save(tmp_path / "shuffled.npy", field)
    spec["samples"].append(
        {
            "id": "000002",
            "field": {"path": "shuffled.npy", "sha256": p.sha256(tmp_path / "shuffled.npy")},
        }
    )
    manifest.write_text(json.dumps(spec))
    report = p.run(
        manifest,
        "unused",
        "unused",
        parameters,
        tmp_path / "out",
        device="cpu",
        cg_steps=300,
        include_shuffled=True,
    )
    mask = np.load(tmp_path / "out/mask.npy")
    assert not mask.all()
    assert len(supports) == 4
    assert all(np.array_equal(support.numpy(), mask) for support in supports)
    assert report["shuffled_control"] == {"enabled": True, "source_id": "000002"}
    assert len(report["rows"]) == 10
    assert all(r["masked"]["full"]["pixels"] == int(mask.sum()) for r in report["rows"])
    assert report["mask_sha256"] == p.sha256(tmp_path / "out/mask.npy")
    np.save(tmp_path / "shuffled.npy", np.zeros((16, 16, 16), np.float32))
    spec["samples"][1]["field"]["sha256"] = p.sha256(tmp_path / "shuffled.npy")
    manifest.write_text(json.dumps(spec))
    with pytest.raises(ValueError, match="geometry"):
        p.run(
            manifest,
            "unused",
            "unused",
            parameters,
            tmp_path / "bad",
            device="cpu",
            include_shuffled=True,
        )
