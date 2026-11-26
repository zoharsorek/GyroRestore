import builtins
import hashlib
import json
from pathlib import Path
from types import ModuleType

import torch
from torch import nn

VENDOR = Path(__file__).parent / "_vendor/gyrodeblurnet"


def sha256(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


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


class SingleGyro(nn.Module):
    def __init__(self, net):
        super().__init__()
        self.net = net

    def forward(self, inp, gyro, second, epoch):
        if epoch != 100 or gyro.data_ptr() != second.data_ptr():
            raise ValueError("single measured field required")
        n = self.net
        x = n.intro(inp)
        g = n.intro_gyro(gyro)
        skips = []
        for i, (enc, down, refine) in enumerate(zip(n.encoders, n.downs, n.gyro_refine_blks)):
            x = enc(x)
            skips.append(x)
            if i:
                g = refine(x, g)
            x = down(x)
        for mid, deblur in zip(n.middle_blks, n.gyro_deblurring_blks):
            x, g = deblur(mid(x), g)
        for decoder, up, skip in zip(n.decoders, n.ups, reversed(skips)):
            x = decoder(up(x) + skip)
        return n.ending(x) + inp


def exact(net):
    for group in list(net.gyro_refine_blks)[1:]:
        old = group.conv_ca_weight[1]
        new = nn.Conv2d(old.in_channels, old.out_channels, 1).to(old.weight)
        new.weight.data.copy_(old.weight[:, :, 1:2, 1:2])
        new.bias.data.copy_(old.bias)
        group.conv_ca_weight[1] = new
    return SingleGyro(net).eval()


def build_initializer(base, ranks):
    net = exact(base)
    for name, rank in ranks.items():
        original = net.get_submodule(name)
        first = nn.Conv2d(
            original.in_channels,
            rank,
            original.kernel_size,
            stride=original.stride,
            padding=original.padding,
            bias=False,
        )
        last = nn.Conv2d(rank, original.out_channels, 1, bias=True)
        parent, attr = name.rsplit(".", 1)
        setattr(net.get_submodule(parent), attr, nn.Sequential(first, last))
    return net
