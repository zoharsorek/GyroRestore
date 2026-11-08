"""Validate the matched ringing comparison and retain source provenance."""

import hashlib
import json
import re
from pathlib import Path

import numpy as np
from PIL import Image


def main():
    root = Path("../artifacts/ringing-operator-comparison")
    report_path = Path("reports/s61-ringing-operators.json")
    report = json.loads(report_path.read_text())
    assert len(report["rows"]) == 63
    solves = [s for r in report["rows"] for s in r.get("solves", [r])]
    assert len(solves) == 126 and all(s["converged"] for s in solves)
    for name in re.findall(r'(?:href|src)="([^"]+)"', (root / "index.html").read_text()):
        assert (root / name).is_file(), name
    images = list(root.rglob("*.png"))
    for path in images:
        with Image.open(path) as im:
            im.load()
            assert im.mode == "RGB"
    sources = [
        Path(p)
        for p in [
            "examples/s61_ringing.py",
            "examples/s61_verify.py",
            "examples/s58_sampling.py",
            "src/gyrorestore/operator.py",
            "src/gyrorestore/histogram_psf.py",
            "src/gyrorestore/wiener.py",
            "tests/test_s61.py",
        ]
    ]
    reproduction = {}
    old = Path("/Volumes/PortableSSD/Zohar Research/benchmarks/r20-gallery")
    for scene in report["plan"]["regions_yx"]:
        sources += [Path("data/GyroBlur-Real-prep") / f"{scene}.{s}" for s in ["png", "json"]]
        sources += [old / f"{scene}_{s}.png" for s in ["ours", "b6"]]
        a = np.asarray(Image.open(root / scene / "old_ours.png"), dtype=float)
        b = np.asarray(Image.open(root / scene / "spatial_dpir8.png"), dtype=float)
        reproduction[scene] = float(np.abs(a - b).mean())
        kernel = np.load(root / scene / "psf.npy")
        assert (kernel >= 0).all() and np.isclose(kernel.sum(), 1)
    report["verification"] = dict(
        converged_solves=len(solves),
        images_verified=len(images),
        source_hashes={str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in sources},
        original_vs_crop_encoded_mae=reproduction,
        mae_note="Context/reproduction diagnostic only; not a quality metric.",
    )
    report["observations"] = {
        "002": "Repeated curved bands persist under all three operators.",
        "053": "Strong horizontal bands persist under all three operators, including raw solves.",
        "089": "Strong oscillating halos around lettering persist under all three operators.",
        "interpretation": "Spatial variation is not necessary for these failures. Artifacts also occur before DRUNet/refiner. This does not rule out shared gyro-model mismatch or ill-conditioned inversion; no real sharp ground truth.",  # noqa: E501
    }
    report_path.write_text(json.dumps(report, indent=2))
    (root / "summary.json").write_text(json.dumps(report, indent=2))
    hashes = {
        str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in root.rglob("*")
        if p.is_file() and p.name != "hashes.json"
    }
    (root / "hashes.json").write_text(json.dumps(hashes, indent=2))
    print(report["verification"])


if __name__ == "__main__":
    main()
