"""One pooled displacement-histogram PSF and zero-boundary FFT convolution."""

import numpy as np
import torch
from scipy.fft import next_fast_len


def histogram_psf(h, masses, shape, *, legacy_bins=False, grid=50):
    """Pool the version_0 central +/-200px grid into a global kernel.

    Current H maps observation to reference, so convolution offsets are minus
    sampling displacement. Preserve exposure masses and reference-frame anchor;
    do not recenter the histogram or discard tails. Legacy bins reproduce the
    old 65-bin/64-pixel convention; unit bins use integer pixel centres.
    """
    height, width = shape
    yy, xx = np.meshgrid(
        np.linspace(height // 2 - 200, height // 2 + 200, grid),
        np.linspace(width // 2 - 200, width // 2 + 200, grid),
        indexing="ij",
    )
    p = np.stack((xx.ravel(), yy.ravel(), np.ones(xx.size)))
    hs = h.detach().cpu().double().numpy()
    q = hs @ p
    d = -(q[:, :2] / q[:, 2:] - p[:2])
    radius = max(32, int(np.ceil(np.abs(d).max())) + 1)
    edge = radius if legacy_bins else radius + 0.5
    weights = np.broadcast_to(masses.detach().cpu().numpy()[:, None], d[:, 0].shape)
    hist, _, _ = np.histogram2d(
        d[:, 1].ravel(),
        d[:, 0].ravel(),
        bins=2 * radius + 1,
        range=[[-edge, edge], [-edge, edge]],
        weights=weights.ravel(),
    )
    assert np.isclose(hist.sum(), weights.sum())
    return torch.from_numpy(hist / hist.sum()), dict(
        radius=radius,
        grid=grid,
        bin_width=2 * edge / (2 * radius + 1),
        max_displacement=float(np.abs(d).max()),
        clipped_mass=0.0,
    )


class KernelBlur:
    """Spatially invariant convolution with zero extension and exact transpose.

    FFT is only a linear-convolution accelerator: pad before transform, then crop.
    There is no periodic image-boundary assumption. Operates on CPU tensors.
    """

    def __init__(self, kernel, shape):
        if kernel.ndim != 2 or any(v % 2 != 1 for v in kernel.shape):
            raise ValueError("kernel must be odd-sized 2D")
        if (kernel < 0).any() or not torch.isclose(kernel.sum(), kernel.new_tensor(1.0)):
            raise ValueError("kernel must be normalized and nonnegative")
        self.kernel, self.shape = kernel, shape
        self.radius = tuple(v // 2 for v in kernel.shape)
        self.fft_shape = tuple(
            next_fast_len(n + k - 1) for n, k in zip(shape, kernel.shape, strict=True)
        )
        self.spectra = [torch.fft.rfft2(k, s=self.fft_shape) for k in [kernel, kernel.flip((0, 1))]]
        self.mask = torch.zeros(shape, dtype=torch.bool)
        ry, rx = self.radius
        self.mask[ry : shape[0] - ry, rx : shape[1] - rx] = True
        if not self.mask.any():
            raise ValueError("kernel leaves no valid image interior")

    def convolve(self, x, transpose=False):
        result = torch.fft.irfft2(
            torch.fft.rfft2(x, s=self.fft_shape) * self.spectra[int(transpose)], s=self.fft_shape
        )
        ry, rx = self.radius
        return result[:, ry : ry + self.shape[0], rx : rx + self.shape[1]]

    def forward(self, x):
        return self.convolve(x) * self.mask

    def adjoint(self, x):
        return self.convolve(x * self.mask, True)
