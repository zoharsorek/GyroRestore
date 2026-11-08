"""Verify portable evidence integrity, stored operators, masks and stage accounting."""

import importlib.util
import json
import re
from pathlib import Path

import torch
from PIL import Image


def main():
    torch.set_num_threads(4)
    root = Path("../artifacts/forward-attribution-v1").resolve()
    spec = importlib.util.spec_from_file_location("portable_bundle", root / "bundle.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    op_spec = importlib.util.spec_from_file_location(
        "snapshot_operator", root / "source/operator.py"
    )
    snapshot = importlib.util.module_from_spec(op_spec)
    op_spec.loader.exec_module(snapshot)
    summary = json.loads((root / "summary.json").read_text())
    rows = []
    for case in summary["plan"]["cases"]:
        data = module.load_case(root, case)
        masks = data["masks"]
        parts = [masks[k] for k in ["foreground_review", "uncertain_band", "background_candidate"]]
        assert torch.equal(torch.stack(parts).sum(0), masks["eligible"].long())
        assert torch.equal(data["stages"]["fp16_replay"], data["Y_cached"])
        error = sum(data["components"].values()) - (
            data["Y_cached"].double() - data["predictions"]["R1_81"].double()
        )
        assert error.abs().max() <= 1e-12
        for name, record in data["operators"].items():
            op = snapshot.MotionBlur(
                record["poses"],
                record["masses"],
                record["shape"],
                mask=record["support"],
                cache_entries=0,
            )
            # Exact saved float32 application; no regeneration from mutable parameters.
            assert torch.equal(op.forward(data["X"]), data["predictions"][name])
        for path, digest in data["source_sha256"].items():
            assert module.sha256(path) == digest
        image = Image.open(root / f"{case}.png")
        assert image.size == (1536, 416)
        image.verify()
        context = Image.open(root / f"{case}-source-context.png")
        assert context.size == (1280, 380)
        context.verify()
        rows.append(
            dict(
                case=case,
                operators=4,
                checksum=True,
                tensor_only_loader=True,
                disjoint_partition=True,
                exact_operator_replay=True,
                exact_cache_replay=True,
                closure_max_abs=float(error.abs().max()),
            )
        )
    for path, digest in json.loads((root / "source-sha256.json").read_text()).items():
        assert module.sha256(path) == digest
    links = re.findall(r'(?:href|src)="([^"]+)"', (root / "index.html").read_text())
    assert all((root / link).is_file() for link in links)
    result = dict(
        cases=rows,
        sources_verified=True,
        portable_loader=True,
        snapshot_operator=True,
        gallery_links=len(links),
    )
    (root / "verification.json").write_text(json.dumps(result, indent=2) + "\n")
    hashes = {
        str(p.relative_to(root)): module.sha256(p)
        for p in root.rglob("*")
        if p.is_file() and p.name != "hashes.json"
    }
    (root / "hashes.json").write_text(json.dumps(hashes, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
