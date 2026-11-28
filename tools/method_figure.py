"""Render registered, native-resolution RGB crops from the measured hybrid trace."""

import argparse
from pathlib import Path

import numpy as np
from PIL import Image

# Image tiles share the same display gamma. Signed RGB tiles center zero at
# neutral gray and show the stated positive and negative linear intensities.
TILES = {
    "observed": ("y", None),
    "initializer": ("x0", None),
    "reblur": ("hx0", None),
    "residual": ("r", 0.10),
    "correction": ("s", 0.02),
    "core": ("pre_tree", None),
}


def render(trace, destination):
    with np.load(trace, allow_pickle=False) as data:
        left, top, width, height = map(int, data["crop_xywh"])
        if int(data["frame_id"].item()) != 117 or (left, top, width, height) != (
            448,
            136,
            192,
            144,
        ):
            raise ValueError(
                "Expected the documented observation-selected crop on source frame 117"
            )
        arrays = {}
        for name, _ in TILES.values():
            array = data[name]
            if array.shape == (720, 1280, 3):
                array = array[top : top + height, left : left + width]
            if array.shape != (height, width, 3) or array.dtype != np.float32:
                raise ValueError(f"Expected a native linear float32 RGB trace for {name}")
            if not np.isfinite(array).all():
                raise ValueError(f"Nonfinite trace in {name}")
            arrays[name] = array
    np.testing.assert_allclose(arrays["r"], arrays["y"] - arrays["hx0"], rtol=0, atol=1e-7)
    destination.mkdir(parents=True, exist_ok=True)
    for filename, (name, limit) in TILES.items():
        values = arrays[name]
        if limit is None:
            display = values.clip(0, 1) ** (1 / 2.2)
        else:
            display = (1 + (values / limit).clip(-1, 1)) / 2
            print(f"{name}: ±{limit:g}, {np.mean(abs(values) > limit):.2%} of channels clipped")
        pixels = np.rint(255 * display).astype(np.uint8)
        Image.fromarray(pixels).save(destination / (filename + ".png"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace", type=Path, help="frame-000117.npz from method_trace.py")
    parser.add_argument("destination", type=Path, help="Directory for the six native PNG tiles")
    args = parser.parse_args()
    render(args.trace, args.destination)
