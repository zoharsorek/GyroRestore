"""019 §77p P3: Unrolled on MPS equals CPU on the input that exposed the fault (case 4923, 384²,
real exact-gyro H; before affe276 the 0-d view rho[k] gave wrong CG solves on MPS from stage 2,
11.1 vs 21.6 dB). Only this input with the §77p model (build_model, bound 4) showed it: a tiny
prior, an unbounded Unrolled, synthetic and 256² pool inputs did not. ~1 min."""

from pathlib import Path

import pytest
import torch

from gyrorestore.operator import MotionBlur

FIXTURE = Path("/Volumes/PortableSSD/Zohar Research/benchmarks/s77p-prior/mps-fault-4923.pt")
DRUNET = Path.home() / "thesis/weights/drunet_color.pth"


NEEDS = torch.backends.mps.is_available() and FIXTURE.exists() and DRUNET.exists()


@pytest.mark.skipif(not NEEDS, reason="needs MPS, the SSD fixture and DRUNet")
def test_unrolled_mps_matches_cpu_on_fault_input():
    from gyrorestore.training.configs.s77p.prior import get_config
    from gyrorestore.training.lightning_modules.unrolled_module import build_model

    f = torch.load(FIXTURE, weights_only=True)
    out = {}
    for dev in ("cpu", "mps"):
        model = build_model(get_config().model, dev).eval()  # the §77p model (bound 4, rtol 1e-5)
        op = MotionBlur(f["h"].to(dev), f["w"].to(dev), tuple(f["y"].shape[-2:]),
                        cache_entries=50_000_000)  # fmt: skip
        mask = f["mask"][None].expand_as(f["y"]).float().to(dev)
        with torch.no_grad():
            out[dev], _ = model(f["y"].to(dev), f["sigma"], op, mask)
    torch.testing.assert_close(out["mps"].cpu(), out["cpu"], rtol=1e-3, atol=1e-3)
