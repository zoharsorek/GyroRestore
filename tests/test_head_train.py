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
