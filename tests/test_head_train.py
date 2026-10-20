"""019 §15: dihedral augmentation moves poses with images; cache = training forward; resume."""

import os
import sys
from pathlib import Path

import pytest
import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "examples"))
import head_cache  # noqa: E402
import head_train  # noqa: E402

from gyrorestore.operator import MotionBlur  # noqa: E402
from gyrorestore.unrolled import Unrolled  # noqa: E402

N = 32
DRUNET = Path(os.environ.get("R1_DRUNET", Path.home() / "thesis/weights/drunet_color.pth"))


def poses():
    """Three sampling homographies: small rotation about an off-centre point plus shifts."""
    out = []
    for a, dx, dy in ((-0.02, -1.0, 0.5), (0.0, 0.0, 0.0), (0.03, 1.5, -0.7)):
        c, s = torch.cos(torch.tensor(a)), torch.sin(torch.tensor(a))
        out.append(torch.tensor([[c, -s, dx + 3.0 * s], [s, c, dy - 3.0 * (1 - c)], [0, 0, 1]]))
    return torch.stack(out).double(), torch.tensor([0.25, 0.5, 0.25], dtype=torch.float64)


class Identity3(nn.Module):  # a prior that returns its image: the solve alone is equivariant
    def forward(self, x):
        return x[:, :3]


@pytest.mark.parametrize("k", range(8))
def test_dihedral_moves_poses_with_images(k):
    torch.manual_seed(k)
    h, w = poses()
    image, T = head_train.dihedral(k, N)
    x = torch.rand(3, N, N, dtype=torch.float64)
    op = MotionBlur(h, w, (N, N))
    moved = MotionBlur(T @ h @ torch.linalg.inv(T), w, (N, N))
    torch.testing.assert_close(moved.forward(image(x)), image(op.forward(x)), atol=1e-9, rtol=0)
    assert torch.equal(moved.mask, image(op.mask))
    model = Unrolled(Identity3(), iterations=2, cg_steps=5).double()
    y = op.forward(x) + 0.01 * torch.rand(3, N, N, dtype=torch.float64)
    m = op.mask.expand(3, -1, -1)
    a = model(image(y), 0.02, moved, image(m))[0]
    torch.testing.assert_close(a, image(model(y, 0.02, op, m)[0]), atol=1e-6, rtol=0)


def test_cache_uses_the_training_forward():
    h, w = poses()
    model = Unrolled(Identity3(), iterations=2, cg_steps=3, features=3).float().eval()
    item = {"h": h.float(), "w": w.float(), "y": torch.rand(3, N, N), "sigma": 0.02,
            "support": MotionBlur(h.float(), w.float(), (N, N)).mask,
            "context": torch.tensor([0.0, 0.0, 0.0])}  # fmt: skip
    op = MotionBlur(item["h"], item["w"], (N, N))
    direct, _ = model(item["y"], 0.02, op, item["support"][None].expand(3, -1, -1), [0.0] * 3)
    assert torch.equal(head_cache.restore(model, item, torch.device("cpu")), direct)


def synthetic_cache(folder, crops=12):
    torch.manual_seed(0)
    h, w = poses()
    common, xk = [], []
    for case in range(crops):
        x = torch.rand(3, N, N)
        y = MotionBlur(h.float(), w.float(), (N, N)).forward(x)
        case_id = 20 * (case + 1) if case % 4 == 0 else case + 1  # every 4th crop: validation
        common.append({"case": case_id, "y": y.half(), "x": (x * 255).round().to(torch.uint8),
                       "support": MotionBlur(h.float(), w.float(), (N, N)).mask, "h": h.float(),
                       "w": w.float(), "sigma": 0.02, "context": torch.zeros(3)})  # fmt: skip
        xk.append((y + 0.05 * torch.randn_like(y)).half())
    torch.save(common, folder / "common_0000.pt")
    torch.save(xk, folder / "xk_p_0000.pt")


@pytest.mark.skipif(not DRUNET.exists(), reason="needs DRUNet weights for the merged export")
def test_kill_at_epoch_boundary_and_resume_matches(tmp_path):
    synthetic_cache(tmp_path)
    common = ["--cache", str(tmp_path), "--arm", "p", "--drunet", str(DRUNET), "--epochs", "2",
              "--batch", "4", "--workers", "0", "--device", "cpu"]  # fmt: skip
    a, _ = head_train.main([*common, "--out", str(tmp_path / "straight")])
    head_train.main([*common, "--out", str(tmp_path / "killed"), "--stop-epochs", "1"])
    b, trainer = head_train.main([*common, "--out", str(tmp_path / "killed")])  # resumes
    assert trainer.current_epoch == 2 and str(trainer.ckpt_path).endswith("last.ckpt")
    for (k, va), vb in zip(a.head.state_dict().items(), b.head.state_dict().values(), strict=True):
        torch.testing.assert_close(va, vb, atol=1e-6, rtol=0, msg=k)
    merged = torch.load(tmp_path / "killed/merged_p.pt")
    assert any(k.startswith("head.") for k in merged) and any(
        k.startswith("prior.") for k in merged
    )


def fake_crops(n=6):
    h, w = poses()
    torch.manual_seed(1)
    items = []
    for _ in range(n):
        x = torch.rand(3, N, N)
        op = MotionBlur(h.float(), w.float(), (N, N))
        items.append({"y": op.forward(x), "x": x, "support": op.mask, "h": h.float(),
                      "w": w.float(), "sigma": 0.02, "context": torch.zeros(3)})  # fmt: skip
    return items, list(range(1, n + 1))


def cache_args(tmp_path, **kw):
    from types import SimpleNamespace

    base = {"crops": 6, "shard": 3, "out": tmp_path / "local", "persist": tmp_path / "drive",
            "workers": 0, "backbone": "p", "pace_after": 2,
            "budget_hours": float("inf")}  # fmt: skip
    return SimpleNamespace(**(base | kw))


def tiny_model():
    return Unrolled(Identity3(), iterations=2, cg_steps=3, features=3).float().eval()


def test_truncated_persisted_shard_is_detected_and_regenerated(tmp_path):
    items, cases = fake_crops()
    args = cache_args(tmp_path)
    args.out.mkdir(parents=True)
    assert head_cache.run(args, items, cases, tiny_model(), torch.device("cpu")) == 0
    good = (args.persist / "common_0000.pt").read_bytes()
    (args.persist / "common_0000.pt").write_bytes(good[: len(good) // 2])  # truncated on "Drive"
    for f in args.out.iterdir():  # a fresh VM: nothing local
        f.unlink()
    assert "common_0000.pt" not in head_cache.restore_shards(args.persist, args.out)
    assert head_cache.valid(args.out / "xk_p_0000.pt")  # the intact shards come back
    head_cache.run(args, items, cases, tiny_model(), torch.device("cpu"))
    assert head_cache.valid(args.persist / "common_0000.pt")
    assert len(torch.load(args.persist / "common_0000.pt")) == 3


def test_pairing_check(tmp_path):
    items, cases = fake_crops()
    for arm in ("a", "p"):
        args = cache_args(tmp_path, backbone=arm, out=tmp_path / f"l{arm}", persist=tmp_path / arm)
        args.out.mkdir(parents=True)
        head_cache.run(args, items, cases, tiny_model(), torch.device("cpu"))
    assert head_cache.verify_pairing(tmp_path / "a", tmp_path / "p")
    (tmp_path / "p/common_0001.pt.sha256").write_text("0" * 64)
    assert not head_cache.verify_pairing(tmp_path / "a", tmp_path / "p")


@pytest.mark.parametrize("budget, code", [(1e-12, 3), (1e6, 0)])
def test_cache_pace_gate(tmp_path, budget, code):
    items, cases = fake_crops()
    args = cache_args(tmp_path, budget_hours=budget)
    args.out.mkdir(parents=True)
    assert head_cache.run(args, items, cases, tiny_model(), torch.device("cpu")) == code


@pytest.mark.skipif(not DRUNET.exists(), reason="needs DRUNet weights for the merged export")
def test_train_pace_gate_stops_at_epoch_boundary_and_resumes(tmp_path):
    synthetic_cache(tmp_path)
    common = ["--cache", str(tmp_path), "--arm", "p", "--drunet", str(DRUNET), "--epochs", "2",
              "--batch", "4", "--workers", "0", "--device", "cpu", "--pace-start", "1",
              "--pace-window", "1", "--out", str(tmp_path / "run")]  # fmt: skip
    with pytest.raises(SystemExit) as stop:
        head_train.main([*common, "--budget-hours", "1e-12"])
    assert stop.value.code == 3 and (tmp_path / "run/last.ckpt").exists()
    _, trainer = head_train.main([*common, "--budget-hours", "1e6"])  # resumes and finishes
    assert trainer.current_epoch == 2 and (tmp_path / "run/merged_p.pt").exists()


def test_partial_last_shard_is_kept_when_the_data_runs_out(tmp_path):
    """§16 smoke bug: 5 crops, --crops 6, shard 3 wrote only shard 0; now shard 1 (2 rows) too."""
    items, cases = fake_crops(5)
    args = cache_args(tmp_path, mode="refiner")
    args.out.mkdir(parents=True)
    assert head_cache.run(args, items, cases, tiny_model(), torch.device("cpu")) == 0
    assert len(torch.load(args.out / "ref_0001.pt", weights_only=False)) == 2
    assert head_cache.valid(args.persist / "ref_0001.pt")


@pytest.mark.skipif(not (ROOT / "data/GyroBlur-Synth/train/sharp").exists(), reason="needs S train")
def test_crops_beyond_one_per_image_use_further_passes():
    """§16 smoke bug: more crops than images draw further passes with fresh epoch seeds."""
    data, cases = head_cache.crops(ROOT / "data/GyroBlur-Synth", 30, 9, 64, (0.004, "s16-smoke"))
    n = round(0.004 * 4917)
    assert len(data) == len(cases) == n * -(-30 // n) and cases[:n] == cases[n : 2 * n]
    assert [d.dataset.epoch for d in data.datasets] == list(range(-(-30 // n)))
