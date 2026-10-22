import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).parents[1] / "examples"))
import gamma_wrap  # noqa: E402


def test_oracle_sigma_maps():
    seen = {}

    def net(x):
        seen["s"] = x[:, 3:]
        return x[:, :3]

    gt = torch.full((3, 40, 48), 0.5)
    x = gt.clone()
    x[:, :, 24:] += 0.1  # error only on the right half
    out = gamma_wrap.oracle_denoise(net, x, gt, "lin", "map")
    torch.testing.assert_close(out, x)
    s = seen["s"][0, 0, :40, :48]
    assert s[:, :5].max() < 0.02 and abs(float(s[:, -5:].mean()) - 0.1) < 1e-3
    gamma_wrap.oracle_denoise(net, x, gt, "lin", "scalar")
    assert torch.allclose(seen["s"], torch.tensor(0.1 / 2**0.5))
    out = gamma_wrap.oracle_denoise(net, x, gt, "gam", "map")
    torch.testing.assert_close(out, x, rtol=1e-4, atol=1e-5)


def test_blend_endpoints_and_midpoint():
    from gyrorestore.drunet import DRUNet

    torch.manual_seed(0)
    pre, a = DRUNet(3, widths=(2, 4, 8, 16), blocks=2), DRUNet(3, widths=(2, 4, 8, 16), blocks=2)
    for alpha, want in ((0.0, pre), (1.0, a)):
        got = gamma_wrap.blend(pre, a, alpha).state_dict()
        assert all(torch.allclose(got[k], v) for k, v in want.state_dict().items())
    mid = gamma_wrap.blend(pre, a, 0.25).state_dict()
    k = next(iter(mid))
    torch.testing.assert_close(mid[k], 0.75 * pre.state_dict()[k] + 0.25 * a.state_dict()[k])
