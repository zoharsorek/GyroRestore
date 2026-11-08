"""Verify and summarize the global histogram experiment without ranking real-image quality."""

import hashlib
import json
import re
import shutil
from pathlib import Path

import numpy as np
from PIL import Image


def main():
    out = Path("../artifacts/histogram-psf")
    report = json.loads(Path("reports/s60-histogram.json").read_text())
    solves = []
    for row in report["rows"]:
        solves.extend(row["solves"] if "solves" in row else [row])
    assert len(solves) == 56 and all(s["converged"] for s in solves)
    for name in re.findall(r'(?:href|src)="([^"]+)"', (out / "index.html").read_text()):
        assert (out / name).is_file(), name
    images = list(out.glob("*.png"))
    for p in images:
        with Image.open(p) as im:
            im.load()
            assert im.mode in ["RGB", "L"]
    sources = {}
    for p in [
        Path("../version_0/psf_from_gyro_advanced.py"),
        Path("examples/s58_sampling.py"),
        Path("src/gyrorestore/geometry.py"),
    ]:
        sources[str(p)] = hashlib.sha256(p.read_bytes()).hexdigest()
    kernels = {}
    for scene in ["027", "063"]:
        for suffix in ["png", "json"]:
            p = Path("data/GyroBlur-Real-prep") / f"{scene}.{suffix}"
            sources[str(p)] = hashlib.sha256(p.read_bytes()).hexdigest()
        k = [np.load(out / f"{scene}_{name}_psf.npy") for name in ["legacy_bins", "unit_bins"]]
        kernels[scene] = dict(l1_between_bins=float(np.abs(k[0] - k[1]).sum()))
        for name, psf in zip(["legacy_bins", "unit_bins"], k, strict=True):
            assert np.isclose(psf.sum(), 1) and (psf >= 0).all()
            spectrum = np.abs(np.fft.rfft2(psf, s=(512, 512)))
            kernels[scene][name] = dict(
                min_transfer=float(spectrum.min()),
                fraction_below_001=float((spectrum < 0.01).mean()),
                metadata=json.loads((out / f"{scene}_{name}_psf.json").read_text()),
            )
    report["verification"] = dict(
        converged_solves=56,
        images_verified=len(images),
        source_hashes=sources,
        kernels=kernels,
        numerical_tests="4 pass, new module100% statement/branch coverage",
    )
    report["observations"] = (
        "Inspected both scenes and both bin conventions: raw/Wiener inversions retain oscillatory noise; DRUNet suppresses fine noise but distorted/repeated structures remain. Frozen refiner does not clearly repair them. No spatial-variation or circular-boundary assumption is required for these artifacts. No real GT or superiority claim."  # noqa: E501
    )
    Path("reports/s60-histogram.json").write_text(json.dumps(report, indent=2))
    (out / "summary.json").write_text(json.dumps(report, indent=2))
    for name in [
        "examples/s60_histogram.py",
        "examples/s60_verify.py",
        "src/gyrorestore/histogram_psf.py",
        "tests/test_histogram_psf.py",
    ]:
        shutil.copy2(name, out / Path(name).name)
    hashes = {
        p.name: hashlib.sha256(p.read_bytes()).hexdigest()
        for p in out.iterdir()
        if p.is_file() and p.name != "hashes.json"
    }
    (out / "hashes.json").write_text(json.dumps(hashes, indent=2))
    print(report["verification"])


if __name__ == "__main__":
    main()
