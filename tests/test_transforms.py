"""G1: pixel-center conventions and physical crop/halo consistency."""

import pytest
import torch

from gyrorestore.operator import MotionBlur
from gyrorestore.transforms import ImageTransform


def test_crop_resize_pixel_centers_and_intrinsics():
    transform = ImageTransform((12, 18), crop=(2, 3, 8, 10), size=(4, 20))
    expected = torch.tensor([[2.0, 0, -5.5], [0, 0.5, -1.25], [0, 0, 1]], dtype=torch.float64)
    torch.testing.assert_close(transform.matrix, expected)
    k = torch.tensor([[50.0, 0, 8.5], [0, 60, 5.5], [0, 0, 1]], dtype=torch.float64)
    transformed, poses = transform.geometry(k, torch.eye(3, dtype=k.dtype)[None])
    torch.testing.assert_close(transformed, expected @ k)
    torch.testing.assert_close(poses[0], torch.eye(3, dtype=k.dtype))
    assert transform.image(torch.ones(2, 12, 18)).shape == (2, 4, 20)


@pytest.mark.parametrize("turns", range(4))
@pytest.mark.parametrize("flip", [False, True])
def test_orientation_matches_pixels(turns, flip):
    image = torch.arange(24).reshape(1, 4, 6).float()
    transform = ImageTransform((4, 6), turns=turns, flip=flip)
    transformed = transform.image(image)
    for y in range(4):
        for x in range(6):
            q = transform.matrix @ torch.tensor([x, y, 1.0], dtype=torch.float64)
            assert transformed[0, int(q[1]), int(q[0])] == image[0, y, x]
    assert transformed.shape[1:] == transform.output_shape


def test_crop_halo_forward_matches_full_image():
    torch.manual_seed(2)
    image = torch.rand(1, 12, 18, dtype=torch.float64)
    poses = torch.eye(3, dtype=image.dtype).repeat(3, 1, 1)
    poses[:, 0, 2] = torch.tensor([-1.2, 0.2, 1.4])
    poses[:, 1, 2] = torch.tensor([0.5, -0.3, 1.2])
    weights = torch.tensor([0.25, 0.5, 0.25], dtype=image.dtype)
    full = MotionBlur(poses, weights, (12, 18))
    transform = ImageTransform((12, 18), crop=(2, 3, 8, 12))
    _, local_poses = transform.geometry(torch.eye(3, dtype=image.dtype), poses)
    local = MotionBlur(local_poses, weights, transform.output_shape)
    reference = transform.image(full.forward(image))
    actual = local.forward(transform.image(image))
    torch.testing.assert_close(
        actual[:, local.mask], reference[:, local.mask], atol=1e-12, rtol=1e-12
    )
    assert not local.mask.all()  # A crop without a halo cannot promise every output pixel.


@pytest.mark.parametrize(
    "kwargs",
    [
        {"shape": (1, 6)},
        {"crop": (-1, 0, 4, 4)},
        {"crop": (0, 0, 5, 7)},
        {"size": (1, 4)},
        {"turns": 4},
        {"crop": (0, 0, 2)},
    ],
)
def test_invalid_transform(kwargs):
    values = {"shape": (4, 6), **kwargs}
    with pytest.raises(ValueError):
        ImageTransform(**values)


def test_wrong_image_shape():
    with pytest.raises(ValueError, match="shape"):
        ImageTransform((4, 6)).image(torch.ones(3, 3))
