"""Portable verification/sealing of fixed-H regularization and real-monitor evidence."""

import argparse
import hashlib
import json
import re
from pathlib import Path

import numpy as np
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
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--seal", action="store_true")
    args = parser.parse_args()
    root = args.root
    if args.seal:
        assert not (root / "hashes.json").exists(), "existing seal; verification is read-only"
    else:
        hashes = json.loads((root / "hashes.json").read_text())
        assert all(digest(root / p) == h for p, h in hashes.items())
    summary = json.loads((root / "summary.json").read_text())
    plan = summary["plan"]
    computed = {}

    def hashed(path):
        if str(path) not in computed:
            computed[str(path)] = digest(path)
        return computed[str(path)]

    for p, h in plan["source_sha256"].items():
        assert hashed(root / "source" / Path(p).name) == h
    torch.set_num_threads(4)
    total, failed = 0, 0
    if "records" in summary:
        for r in summary["records"]:
            folder = root / str(r["case"])
            assert hashed(folder / r["tensor_file"]) == r["sha256"]
            assert hashed(folder / "inputs.pt") == r["inputs_sha256"]
            assert hashed(folder / "fixed-stencils.pt") == r["stencils_sha256"]
            d = torch.load(folder / r["tensor_file"], weights_only=True, mmap=True)
            assert torch.equal(d["output"], d["stages"][-1]["denoised"])
            total += len(d["stages"])
            failed += sum(not s["solve"]["converged"] for s in d["stages"])
        for r in summary["cpu_precision"]["rows"]:
            folder = root / str(r["case"])
            x = torch.load(folder / f"{r['kind']}_fixed-matrix-cpu.pt", weights_only=True)
            inputs = torch.load(folder / "inputs.pt", weights_only=True)
            for label, file in [("tight", "tight"), ("loose", "s68")]:
                d = torch.load(folder / f"{r['kind']}_{file}.pt", weights_only=True)
                delta = x["reference_first_solve"] - d["stages"][0]["solved"].double()
                rms = float(delta[:, inputs["scopes"]["score"]].square().mean().sqrt())
                assert abs(rms - r["errors"][label]["score_rms"]) < 1e-12
            assert r["screen"] == (
                r["converged"]
                and r["errors"]["tight"]["score_rms"] <= 0.001
                and r["errors"]["tight"]["score_rms"] <= r["errors"]["loose"]["score_rms"]
            )
        assert total == 136
    else:
        assert len(summary["rows"]) == 20
        correction = json.loads((root / "metric-correction.json").read_text())
        assert correction == summary["metric_correction"]
        assert digest(root / "source/s70_metric_correction.py") == correction["source_sha256"]
        assert [r["scene"] for r in summary["rows"]] == plan["scenes"]
        for r in summary["rows"]:
            folder = root / r["scene"]
            stats = r["restoration"]
            corrected = json.loads((folder / "scores-corrected.json").read_text())["arms"]
            original = json.loads((folder / "scores.json").read_text())["arms"]
            assert corrected == r["metrics"]
            for arm in plan["arms"]:
                assert corrected[arm]["topiq"] == original[arm]["topiq"]
                assert corrected[arm]["sha256"] == original[arm]["sha256"]
            assert hashed(folder / "outputs.pt") == stats["outputs_sha256"]
            assert hashed(folder / "inputs.pt") == stats["inputs_sha256"]
            d = torch.load(folder / "outputs.pt", weights_only=True, mmap=True)
            assert torch.equal(d["one_tight"], d["stages"][0]["denoised"])
            assert torch.equal(d["eight_tight"], d["stages"][-1]["denoised"])
            for arm, record in r["metrics"].items():
                assert hashed(folder / f"{arm}.png") == record["sha256"]
            for arm in ["one_tight", "eight_tight"]:
                pixels = (
                    ((d[arm].clamp(0, 1) ** (1 / 2.2)) * 255)
                    .to(torch.uint8)
                    .permute(1, 2, 0)
                    .numpy()
                )
                assert np.array_equal(pixels, np.array(Image.open(folder / f"{arm}.png")))
            total += len(stats["solves"])
            failed += sum(not s["converged"] for s in stats["solves"])
        assert total == 160
    assert failed == 0
    pngs = list(root.rglob("*.png"))
    for p in pngs:
        Image.open(p).verify()
    links = re.findall(r'(?:href|src)="([^"]+)"', (root / "index.html").read_text())
    assert all((root / link).is_file() for link in links)
    result = dict(
        tensor_hashes=True,
        source_snapshots=True,
        primary_solves=total,
        primary_nonconverged=failed,
        pngs_verified=len(pngs),
        links_verified=len(links),
    )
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
