import numpy as np
import pytest
import torch

from gyrorestore.field import decode
from gyrorestore.initializer import verified_source
from gyrorestore.pipeline import HERE
from gyrorestore.sharpen import apply, maps_from_poses


def test_identity_field():
    poses = decode(np.zeros((8, 12, 16)))
    np.testing.assert_allclose(poses, np.tile(np.eye(3), (9, 1, 1)), atol=1e-12)


def test_nonprojective_field():
    field = np.zeros((8, 12, 16))
    field[2, 4, 1] = 1.0
    with pytest.raises(ValueError, match="reprojection"):
        decode(field)


def test_frozen_finish_preserves_flat_color_and_bounds():
    rgb = np.full((31, 47, 3), [42, 180, 90], dtype=np.uint8)
    maps = maps_from_poses(np.tile(np.eye(3), (9, 1, 1)), np.ones(9) / 9, rgb.shape[:2])
    np.testing.assert_array_equal(apply(rgb, maps), rgb)
    rgb[:, 16:22] = [100, 180, 80]
    out = apply(rgb, maps)
    assert np.max(abs(out.astype(int) - rgb)) <= 6


def test_inference_assets():
    assert verified_source("model.py") and verified_source("arch_util.py")
    assert np.load(HERE / "assets/readout.npy").shape == (7, 3)
    with np.load(HERE / "assets/forest.npz") as forest:
        assert forest["roots"].shape == (3 * 96,)
        assert forest["nodes"].shape == (len(forest["values"]), 4)
        assert forest["roots"].max() < len(forest["nodes"])
    assert (HERE / "exposure.metal").is_file() and (HERE / "forest.metal").is_file()


def test_noise_floor_for_empty_support():
    from gyrorestore.exposure import sparse_sigma

    assert sparse_sigma(np.zeros((16, 16, 3)), np.zeros((16, 16), dtype=bool)) == 0


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="Metal adjoint requires MPS")
def test_native_adjoint_on_geometric_support():
    from gyrorestore.exposure import render, transpose

    rng = np.random.default_rng(384)
    image = torch.from_numpy(rng.normal(size=(3, 24, 32)).astype("f")).to("mps")
    probe = torch.from_numpy(rng.normal(size=(3, 24, 32)).astype("f")).to("mps")
    poses = np.tile(np.eye(3, dtype="f"), (9, 1, 1))
    poses[:, 0, 2] = np.linspace(-2, 2, 9)
    poses[:, 1, 2] = np.linspace(0.4, -0.4, 9)
    blurred, valid, context = render(image, poses)
    adjoint = transpose(probe, valid, context)[:3]
    torch.testing.assert_close(
        (blurred * probe * valid).sum(), (image * adjoint).sum(), atol=5e-5, rtol=1e-5
    )
