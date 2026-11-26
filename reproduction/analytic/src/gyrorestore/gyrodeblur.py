"""Load hash-verified, unmodified CVPR 2025 source without its CUDA-only scripts."""

import builtins
import json
from pathlib import Path
from types import ModuleType

import torch

from gyrorestore.device import select_device
from gyrorestore.intake import sha256

VENDOR = Path(__file__).parent / "_vendor/gyrodeblurnet"
CHECKPOINT_SHA256 = "2583f2069cd0c0b0e66268b0b7200180c14a32f930a41094160a7c01e8440283"
REVISION = "ff8beec5d0af6e8e132bbff1db19ce46247ce869"


def verified_source(name):
    """Refuse changed upstream bytes; ORIGIN is the reviewed source manifest."""
    origin = json.loads((VENDOR / "ORIGIN.json").read_text())
    path = VENDOR / name
    if sha256(path) != origin["files"][name]:
        raise ValueError(f"upstream source checksum mismatch: {name}")
    return path.read_text()


def network():
    """Execute original classes with a local import binding, leaving sys.modules intact."""
    arch = ModuleType("gyrorestore._upstream_arch")
    exec(
        compile(verified_source("arch_util.py"), str(VENDOR / "arch_util.py"), "exec"),
        arch.__dict__,
    )

    def local_import(name, *args, **kwargs):
        return arch if name == "arch_util" else builtins.__import__(name, *args, **kwargs)

    module = {"__builtins__": {**vars(builtins), "__import__": local_import}}
    exec(compile(verified_source("model.py"), str(VENDOR / "model.py"), "exec"), module)
    return module["GyroDeblurNet"](
        img_channel=3, width=32, enc_blk_nums=[2, 2, 2], middle_blk_num=16, dec_blk_nums=[1, 1, 1]
    )


def load_network(checkpoint, *, device="cpu"):
    """Strictly load the published synthetic checkpoint, never substitute random weights."""
    if sha256(checkpoint) != CHECKPOINT_SHA256:
        raise ValueError("GyroDeblurNet checkpoint checksum mismatch")
    model = network()
    model.load_state_dict(
        torch.load(checkpoint, map_location="cpu", weights_only=True), strict=True
    )
    return model.eval().requires_grad_(False).to(select_device(device))


def predict(model, image, field):
    """RGB CHW + 16-channel half-resolution CMF; vectors retain full-image pixel units."""
    parameter = next(model.parameters())
    if (
        image.ndim != 3
        or image.shape[0] != 3
        or min(image.shape[-2:]) < 8
        or any(n % 8 for n in image.shape[-2:])
        or field.shape != (16, image.shape[-2] // 2, image.shape[-1] // 2)
        or any(t.dtype != parameter.dtype or t.device != parameter.device for t in (image, field))
        or not image.isfinite().all()
        or not field.isfinite().all()
    ):
        raise ValueError(
            "require finite RGB/CMF, dimensions divisible by 8, matching model dtype/device"
        )
    with torch.inference_mode():
        result = model(image[None], field[None], field[None], 100)[0]
    if not result.isfinite().all():
        raise ValueError("nonfinite GyroDeblurNet output")
    return result


def gdn_field(op, shape):
    """GyroDeblurNet's 16-channel field from 9 equally spaced poses of the same exposure."""
    poses = torch.linalg.inv(op.homographies.cpu().double())  # GDN maps the other way (checked)
    idx = torch.linspace(0, len(poses) - 1, 9).round().long()
    h, w = shape
    ys, xs = torch.meshgrid(torch.arange(0, h, 2.0, dtype=torch.float64),
                            torch.arange(0, w, 2.0, dtype=torch.float64),
                            indexing="ij")  # fmt: skip
    src = torch.stack([xs, ys, torch.ones_like(xs)], -1)
    moved = torch.einsum("kij,hwj->khwi", poses[idx], src)
    pts = moved[..., :2] / moved[..., 2:]
    return torch.cat([pts[i + 1] - pts[i] for i in range(8)], -1).permute(2, 0, 1).float()
