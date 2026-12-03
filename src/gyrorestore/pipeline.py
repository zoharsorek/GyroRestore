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


def verified_asset(directory, name, expected):
    path = directory / name
    if not path.is_file():
        raise FileNotFoundError(
            f"Missing {path}. Place the model files together as described in MODEL.md."
        )
    if sha256(path) != expected:
        raise ValueError(f"Unexpected checksum for {path}")
    return path


def synthetic_geometry(field):
    """Decode the eight supplied motion vectors into the fixed 81-pose exposure path."""
    nine = np.linalg.inv(verified_points(field))
    return poses.retime(poses.corrected(np.repeat(nine, 10, axis=0)[:81])[0]).astype("f")


class Restorer:
    """Load once per process and reuse across images on Apple silicon."""

    def __init__(self, checkpoint):
        if not torch.backends.mps.is_available():
            raise RuntimeError("This inference backend requires an MPS-capable Mac.")
        self._load_parameters(checkpoint, "mps")

    def _load_parameters(self, checkpoint, device):
        if sha256(checkpoint) != CHECKPOINT_SHA256:
            raise ValueError("Unexpected compact initializer checkpoint checksum.")
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)
        self.net = build_initializer(network(), state["ranks"])
        self.net.load_state_dict(state["initializer"])
        self.net.eval().to(device)
        self.model_dir = Path(checkpoint).parent
        self.gate = state["gate"].numpy()
        self.readout = (
            torch.from_numpy(
                np.load(
                    verified_asset(
                        self.model_dir,
                        "readout.npy",
                        "b41f8762ca1b1fd69c635fb03b5fe8f6d23ea8d827074172d835fa4c3df09bf0",
                    )
                )
            )
            .to(device)
            .T[:, :, None, None]
        )

    def _forest_arrays(self, device):
        with np.load(
            verified_asset(
                self.model_dir,
                "forest.npz",
                "d9e332169768f55d88cce3fdb389fbf04160613572a98d616eb7f26d8e39f45e",
            )
        ) as state:
            return [torch.from_numpy(state[k]).to(device) for k in ("nodes", "values", "roots")]

    @cached_property
    def forest(self):
        shader = torch.mps.compile_shader((HERE / "forest.metal").read_text())
        return shader, self._forest_arrays("mps")

    def _hybrid(self, image, field, geometry):
        y = torch.from_numpy(np.ascontiguousarray(image)).to("mps").permute(2, 0, 1).float() / 255
        return self._hybrid_linear(y, image, field, geometry)

    def _hybrid_linear(self, y, image, field, geometry):
        initial = predict(self.net, y, field).clamp(0, 1)
        return y, initial, self._correct_initial(y, initial, image, geometry)

    def _correct_initial(self, y, initial, image, geometry, update_fn=update):
        old, residual = update_fn(y, initial, image, geometry, self.gate)
        return self._apply_readout(y, initial, old, residual)

    def _apply_readout(self, y, initial, old, residual):
        change = initial - old
        luma = y.new_tensor([0.2126, 0.7152, 0.0722])[:, None, None]
        base = (old + 0.9 * (change - (change * luma).sum(0))).clamp(0, 1)
        inputs = torch.cat([torch.ones_like(base[:1]), base, residual])[None]
        return (base + F.conv2d(inputs, self.readout)[0].clamp(-0.035, 0.035)).clamp(0, 1)

    @torch.inference_mode()
    def synthetic(self, image, field, *, before_trees=False):
        """Native linear RGB uint8 + measured half-grid field -> linear RGB uint8."""
        if (
            image.dtype != np.uint8
            or image.shape != (720, 1280, 3)
            or field.shape != (360, 640, 16)
        ):
            raise ValueError("Expected uint8 RGB 720×1280 and a 360×640×16 motion field.")
        geometry = synthetic_geometry(field)
        field = torch.from_numpy(np.ascontiguousarray(field.transpose(2, 0, 1))).to(
            "mps", dtype=torch.float32
        )
        y, initial, base = self._hybrid(image, field, geometry)
        if before_trees:
            return (base * 255).byte().permute(1, 2, 0).cpu().numpy()
        result = self._tree_finish(y, initial, base, geometry)
        return (result * 255).byte().permute(1, 2, 0).cpu().numpy()

    def _tree_finish(self, y, initial, base, geometry):
        a = features(y, initial, geometry).contiguous()
        shader, arrays = self.forest
        correction = torch.empty_like(base, memory_format=torch.contiguous_format)
        pixels = base.shape[-2] * base.shape[-1]
        shader.forest(
            a,
            *arrays,
            correction,
            torch.tensor(pixels, device="mps", dtype=torch.int32),
            threads=3 * pixels,
        )
        return (base + correction.clamp(-0.05, 0.05)).clamp(0, 1)

    @torch.inference_mode()
    def real(self, image, metadata, *, before_finish=False):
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
        if before_finish:
            return display
        return apply(display, maps_from_poses(h.numpy(), w.numpy(), image.shape[:2]))


def load_restorer(checkpoint, profile):
    """Use verified CUDA geometry for synthetic images on NVIDIA systems."""
    if profile == "synthetic" and torch.cuda.is_available():
        from .cuda import CudaRestorer

        return CudaRestorer(checkpoint)
    return Restorer(checkpoint)
