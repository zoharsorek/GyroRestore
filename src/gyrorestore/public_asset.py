"""Atomic, validated retrieval of public benchmark assets from observed release URLs."""

from pathlib import Path
from time import sleep
from urllib.error import HTTPError
from urllib.request import urlopen

import numpy as np
from PIL import Image

from gyrorestore.intake import sha256


def fetch(url, destination, *, kind):
    """Reuse verified files; never promote an HTML error or malformed asset into the dataset."""
    if kind not in {"png", "npy"}:
        raise ValueError("asset kind must be png or npy")
    path = Path(destination)
    path.parent.mkdir(parents=True, exist_ok=True)
    candidate = path if path.exists() else path.with_suffix(path.suffix + ".part")
    if candidate != path:
        attempt = 0
        while True:
            try:
                with urlopen(url, timeout=60) as response, candidate.open("wb") as output:
                    while block := response.read(1024 * 1024):
                        output.write(block)
                break
            except (HTTPError, TimeoutError) as error:
                transient = isinstance(error, TimeoutError) or error.code in {500, 502, 503, 504}
                if not transient or attempt == 2:
                    raise
                sleep(2**attempt)
                attempt += 1
    if kind == "png":
        with Image.open(candidate) as image:
            if image.format != "PNG":
                raise ValueError("expected PNG asset")
            shape = list(image.size)
            image.verify()
    else:
        array = np.load(candidate, allow_pickle=False)
        if (
            array.dtype != np.float32
            or array.ndim != 3
            or array.shape[-1] != 16
            or not np.isfinite(array).all()
        ):
            raise ValueError("expected finite float32 camera-motion field")
        shape = list(array.shape)
    digest = sha256(candidate)
    if candidate != path:
        candidate.replace(path)
    return {
        "path": str(path.resolve()),
        "sha256": digest,
        "bytes": path.stat().st_size,
        "shape": shape,
    }
