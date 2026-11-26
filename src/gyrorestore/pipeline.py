"""Frozen inference for the two GyroBlur camera protocols."""

from functools import cached_property
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from . import poses, real
from .exposure import update, verified_points
from .initializer import build_initializer, network, predict, sha256
from .readout import features
from .sharpen import apply, maps_from_poses

HERE = Path(__file__).parent
CHECKPOINT_SHA256 = "1acfbbaa197b5671b54c7941642913d67d88c649ae6253ceef20529f37f0dc4c"


class Restorer:
    """Load once per process and reuse across images on Apple silicon."""

    def __init__(self, checkpoint):
        if not torch.backends.mps.is_available():
            raise RuntimeError("This inference backend requires an MPS-capable Mac.")
        if sha256(checkpoint) != CHECKPOINT_SHA256:
            raise ValueError("Unexpected compact initializer checkpoint checksum.")
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)
        self.net = build_initializer(network(), state["ranks"])
        self.net.load_state_dict(state["initializer"])
        self.net.eval().to("mps")
        self.gate = state["gate"].numpy()
        self.readout = (
            torch.from_numpy(np.load(HERE / "assets/readout.npy")).to("mps").T[:, :, None, None]
        )

    @cached_property
    def forest(self):
        with np.load(HERE / "assets/forest.npz") as state:
            arrays = [torch.from_numpy(state[k]).to("mps") for k in ("nodes", "values", "roots")]
        return torch.mps.compile_shader((HERE / "forest.metal").read_text()), arrays

    def _hybrid(self, image, field, geometry):
        y = torch.from_numpy(np.ascontiguousarray(image)).to("mps").permute(2, 0, 1).float() / 255
        initial = predict(self.net, y, field).clamp(0, 1)
        old, residual = update(y, initial, image, geometry, self.gate)
        change = initial - old
        luma = y.new_tensor([0.2126, 0.7152, 0.0722])[:, None, None]
        base = (old + 0.9 * (change - (change * luma).sum(0))).clamp(0, 1)
        inputs = torch.cat([torch.ones_like(base[:1]), base, residual])[None]
        return (
            y,
            initial,
            (base + F.conv2d(inputs, self.readout)[0].clamp(-0.035, 0.035)).clamp(0, 1),
        )

    @torch.inference_mode()
    def synthetic(self, image, field):
        """Native linear RGB uint8 + measured half-grid field -> linear RGB uint8."""
        if (
            image.dtype != np.uint8
            or image.shape != (720, 1280, 3)
            or field.shape != (360, 640, 16)
        ):
            raise ValueError("Expected uint8 RGB 720×1280 and a 360×640×16 motion field.")
        nine = np.linalg.inv(verified_points(field))
        geometry = poses.retime(poses.corrected(np.repeat(nine, 10, axis=0)[:81])[0]).astype("f")
        field = torch.from_numpy(np.ascontiguousarray(field.transpose(2, 0, 1))).to(
            "mps", dtype=torch.float32
        )
        y, initial, base = self._hybrid(image, field, geometry)
        a = features(y, initial, geometry).contiguous()
        shader, arrays = self.forest
        correction = torch.empty_like(base, memory_format=torch.contiguous_format)
        pixels = image.shape[0] * image.shape[1]
        shader.forest(
            a,
            *arrays,
            correction,
            torch.tensor(pixels, device="mps", dtype=torch.int32),
            threads=3 * pixels,
        )
        result = (base + correction.clamp(-0.05, 0.05)).clamp(0, 1)
        return (result * 255).byte().permute(1, 2, 0).cpu().numpy()

    @torch.inference_mode()
    def real(self, image, metadata):
        """Prepared linear S22 portrait RGB + synchronized rates -> display RGB uint8."""
        if image.dtype != np.uint8 or image.shape != (1000, 760, 3):
            raise ValueError("Expected prepared uint8 RGB of height 1000 and width 760.")
        times = np.asarray(metadata["times_ns"])
        rates = np.asarray(metadata["raw_rates"])
        if (
            times.shape != (11,)
            or rates.shape != (11, 3)
            or not np.isfinite(rates).all()
            or not np.all(np.diff(times) > 0)
        ):
            raise ValueError("Expected 11 increasing timestamps and 11 finite 3-axis rates.")
        h, w, _ = real.geometry(metadata)
        _, _, base = self._hybrid(image, real.b6_field(metadata, "mps"), h.float().numpy())
        display = (base.cpu().pow(1 / 2.2) * 255).byte().permute(1, 2, 0).numpy()
        return apply(display, maps_from_poses(h.numpy(), w.numpy(), image.shape[:2]))
