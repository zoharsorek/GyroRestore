import cv2
import numpy as np

coeff = np.float32([0.2126, 0.7152, 0.0722])


def maps_from_poses(poses, weights, shape):
    h, w = shape
    gy, gx = np.mgrid[0:h:32j, 0:w:40j]
    gx *= (w - 1) / w
    gy *= (h - 1) / h
    proj = np.asarray(poses) @ np.stack((gx, gy, np.ones_like(gx))).reshape(3, -1)
    path = proj[:, :2] / proj[:, 2:]
    mass = np.asarray(weights).reshape(-1, 1, 1)
    d = path - (path * mass).sum(0)
    xx, yy = (d * d * mass).sum(0)
    xy = (d[:, 0] * d[:, 1] * mass[:, 0]).sum(0)

    def dense(v):
        return cv2.resize(v.reshape(gx.shape).astype("f"), (w, h), interpolation=cv2.INTER_LINEAR)

    theta = 0.5 * np.arctan2(dense(2 * xy), dense(xx - yy))
    y, x = np.indices(shape, dtype="f")
    return [(x + sign * np.cos(theta) * 1.5, y + sign * np.sin(theta) * 1.5) for sign in [-1, 1]]


def apply(rgb, maps):
    """Sharpen display luminance twice along the local gyro direction."""
    v = rgb.astype("f")
    start = v @ coeff
    luminance = start.copy()
    for _ in range(2):
        line = 0.5 * sum(
            cv2.remap(luminance, x, y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
            for x, y in maps
        )
        broad = cv2.GaussianBlur(luminance, (0, 0), 1.25)
        strength = np.clip(
            (cv2.GaussianBlur(np.abs(luminance - broad), (0, 0), 1.2) - 0.6) / 3, 0, 1
        )
        luminance += 0.5 * (strength * (luminance - line))
    change = np.clip(luminance - start, -6, 6).clip(-v.min(2), 255 - v.max(2))
    return (rgb + np.rint(change).astype("int16")[:, :, None]).astype("uint8")
