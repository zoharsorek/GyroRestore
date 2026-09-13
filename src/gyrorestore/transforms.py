"""One explicit pixel-center map for image operations, intrinsics and homographies."""

import torch
from torch import Tensor
from torch.nn import functional as F


class ImageTransform:
    """Crop, half-pixel bilinear resize, clockwise quarter turns, then horizontal flip.

    H' = A H A^-1 and K' = A K. Resizing is a new sampling approximation; it is not
    asserted to commute exactly with blur. Retain a halo for supported crop outputs.
    """

    def __init__(self, shape, *, crop=None, size=None, turns=0, flip=False):
        crop = (0, 0, *shape) if crop is None else crop
        if len(shape) != 2 or min(shape) < 2 or len(crop) != 4 or turns not in range(4):
            raise ValueError("invalid shape, crop or quarter turns")
        top, left, height, width = crop
        size = (height, width) if size is None else size
        if (
            min(top, left) < 0
            or min(height, width) < 2
            or top + height > shape[0]
            or left + width > shape[1]
            or len(size) != 2
            or min(size) < 2
        ):
            raise ValueError("crop/resize must be inside the image with dimensions >= 2")
        self.shape, self.crop, self.size, self.turns, self.flip = shape, crop, size, turns, flip
        sy, sx = size[0] / height, size[1] / width
        matrix = torch.tensor(
            [[sx, 0, -left * sx + (sx - 1) / 2], [0, sy, -top * sy + (sy - 1) / 2], [0, 0, 1]],
            dtype=torch.float64,
        )
        h, w = size
        for _ in range(turns):
            matrix = matrix.new_tensor([[0, -1, h - 1], [1, 0, 0], [0, 0, 1]]) @ matrix
            h, w = w, h
        if flip:
            matrix = matrix.new_tensor([[-1, 0, w - 1], [0, 1, 0], [0, 0, 1]]) @ matrix
        self.matrix, self.output_shape = matrix, (h, w)

    def image(self, image: Tensor) -> Tensor:
        if image.ndim != 3 or tuple(image.shape[-2:]) != tuple(self.shape):
            raise ValueError("image shape must match transform C x H x W")
        top, left, h, w = self.crop
        result = image[:, top : top + h, left : left + w]
        if tuple(self.size) != (h, w):
            result = F.interpolate(
                result[None], size=self.size, mode="bilinear", align_corners=False
            )[0]
        result = torch.rot90(result, -self.turns, (-2, -1))
        return result.flip(-1) if self.flip else result

    def geometry(self, intrinsics: Tensor, homographies: Tensor) -> tuple[Tensor, Tensor]:
        matrix = self.matrix.to(intrinsics)
        inverse = torch.linalg.inv(self.matrix).to(intrinsics)
        return matrix @ intrinsics, matrix @ homographies @ inverse
