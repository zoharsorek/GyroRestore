"""Portable, read-only artifact verification; --seal writes the initial checksum index."""

import argparse
import hashlib
import json
from pathlib import Path

import torch
from PIL import Image


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--root", type=Path, default=Path("../artifacts/fixed-h-stage-comparison-v1")
    )
    parser.add_argument("--seal", action="store_true")
    args = parser.parse_args()
    root = args.root
    if args.seal:
        assert not (root / "hashes.json").exists(), (
            "sealed bundle exists; verification is read-only"
        )
    else:
        hashes = json.loads((root / "hashes.json").read_text())
        assert all(digest(root / path) == value for path, value in hashes.items())
    torch.set_num_threads(4)
    summary = json.loads((root / "summary.json").read_text())
    count, nonconverged = 0, 0
    for report in summary["reports"]:
        folder = root / str(report["case"])
        assert digest(folder / "inputs.pt") == report["inputs_sha256"]
        for record in report["arms"].values():
            assert digest(folder / record["tensor_file"]) == record["sha256"]
            data = torch.load(folder / record["tensor_file"], weights_only=True, mmap=True)
            assert torch.equal(data["output"], data["stages"][-1]["denoised"])
            count += len(data["stages"])
            nonconverged += sum(not s["solve"]["converged"] for s in data["stages"])
    cpu = json.loads((root / "cpu-check.json").read_text())
    assert digest(root / "source/s68_cpu_check.executed.py") == cpu["plan"]["source_sha256"]
    for record in cpu["rows"]:
        folder = root / str(record["case"])
        data = torch.load(folder / f"{record['kind']}_cpu-double-first-step.pt", weights_only=True)
        original = torch.load(folder / f"{record['kind']}_eight_continuation.pt", weights_only=True)
        inputs = torch.load(folder / "inputs.pt", weights_only=True)
        assert torch.equal(
            data["corrected_first_solve"] - original["stages"][0]["solved"].double(),
            data["correction"],
        )
        rms = float(data["correction"][:, inputs["scopes"]["score"]].square().mean().sqrt())
        assert abs(rms - record["score_correction_rms"]) < 1e-12
        assert record["numerical_screen"] == (record["converged"] and rms <= 0.001)
    for path, value in summary["plan"]["source_sha256"].items():
        assert digest(root / "source" / Path(path).name) == value
    pngs = list(root.rglob("*.png"))
    for path in pngs:
        Image.open(path).verify()
    import re

    links = re.findall(r'(?:href|src)="([^"]+)"', (root / "index.html").read_text())
    assert all((root / link).is_file() for link in links)
    assert not re.findall(r"<script[^>]*\ssrc=", (root / "stage-curves.html").read_text())
    result = dict(
        primary_conditions=len(summary["reports"]),
        primary_stages=count,
        primary_nonconverged=nonconverged,
        pngs_verified=len(pngs),
        gallery_links_verified=len(links),
        offline_plot=True,
        primary_tensor_hashes=True,
        source_snapshots=True,
        secondary_checks=len(cpu["rows"]),
        secondary_screens_failed=sum(not r["numerical_screen"] for r in cpu["rows"]),
    )
    assert result["primary_conditions"] == 16 and count == 224 and nonconverged == 0
    if args.seal:
        (root / "verification.json").write_text(json.dumps(result, indent=2) + "\n")
        hashes = {
            str(p.relative_to(root)): digest(p)
            for p in root.rglob("*")
            if p.is_file() and p.name != "hashes.json"
        }
        (root / "hashes.json").write_text(json.dumps(hashes, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
