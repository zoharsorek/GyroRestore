"""Frozen-ID, streaming evaluation of the unmodified published GyroDeblurNet."""

import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from PIL import Image

from gyrorestore.benchmark import score_predictions
from gyrorestore.data import listing
from gyrorestore.gyrodeblur import CHECKPOINT_SHA256, REVISION, load_network, predict
from gyrorestore.intake import sha256


def run(manifest, checkpoint, output, *, device="cpu", resume=False):
    """Manifest paths are relative to its parent; hashes bind every input and reference.

    The evaluator reads references only after prediction. Failed predictions retain
    their IDs and return the blurred input; asset errors abort instead of changing IDs.
    """
    path, output = Path(manifest), Path(output)
    spec = json.loads(path.read_text())
    ids = [r["id"] for r in spec["samples"]]
    if not ids or len(set(ids)) != len(ids):
        raise ValueError("manifest requires nonempty unique sample IDs")
    model = load_network(checkpoint, device=device)
    binding = {
        "manifest_sha256": sha256(path),
        "checkpoint_sha256": CHECKPOINT_SHA256,
        "device": device,
        "sources": {
            name: sha256(Path(__file__).with_name(name))
            for name in ("published_run.py", "gyrodeblur.py", "benchmark.py")
        },
    }
    output.mkdir(parents=True, exist_ok=resume)
    state_path = output / "binding.json"
    rows = []
    if resume:
        if json.loads(state_path.read_text()) != binding:
            raise ValueError("resume binding differs from the original run")
        for index, record in enumerate(sorted(listing(output.glob("case-*.json")))):
            row = json.loads(record.read_text())
            if (
                index >= len(ids)
                or row["id"] != ids[index]
                or sha256(output / f"{index:06d}.npy") != row["prediction_sha256"]
            ):
                raise ValueError("resume records or predictions differ")
            rows.append(row)
    else:
        state_path.write_text(json.dumps(binding, indent=2) + "\n")

    def asset(record):
        source = (path.parent / record["path"]).resolve()
        if sha256(source) != record["sha256"]:
            raise ValueError(f"asset checksum mismatch: {source.name}")
        return source

    for index, sample in enumerate(spec["samples"]):
        if index < len(rows):
            # Revalidate the original assets even when the prediction is retained.
            for kind in ("blur", "field", "sharp"):
                asset(sample[kind])
            continue
        image_path, field_path = asset(sample["blur"]), asset(sample["field"])
        with Image.open(image_path) as image_file:
            if image_file.mode != "RGB":
                raise ValueError("official evaluator requires stored RGB images")
            image = (
                torch.from_numpy(np.array(image_file.convert("RGB"))).permute(2, 0, 1).float() / 255
            )
        field = torch.from_numpy(np.load(field_path, allow_pickle=False)).permute(2, 0, 1)
        failure = None
        started = perf_counter()
        try:
            prediction = predict(model, image.to(device), field.to(device)).cpu()
        except (RuntimeError, ValueError) as error:
            prediction, failure = image, f"{type(error).__name__}: {error}"
        elapsed = perf_counter() - started
        # CPU transfer synchronizes device work before recording elapsed wall time.
        with Image.open(asset(sample["sharp"])) as reference_file:
            if reference_file.mode != "RGB":
                raise ValueError("official evaluator requires stored RGB references")
            reference = np.array(reference_file.convert("RGB"))
        row = score_predictions(
            {sample["id"]: image},
            {sample["id"]: reference},
            {} if failure else {sample["id"]: prediction},
        )[0]
        row.update(inference_error=failure, wall_seconds=elapsed)
        np.save(output / f"{index:06d}.npy", prediction.numpy())
        row["prediction_sha256"] = sha256(output / f"{index:06d}.npy")
        temporary = output / "case.tmp"
        temporary.write_text(json.dumps(row, allow_nan=False) + "\n")
        temporary.replace(output / f"case-{index:06d}.json")
        rows.append(row)
        print(json.dumps({"completed": len(rows), "total": len(ids)}), flush=True)
    (output / "scores.jsonl").write_text(
        "".join(json.dumps(row, allow_nan=False) + "\n" for row in rows)
    )
    report = {
        "status": "complete",
        "source_revision": REVISION,
        "checkpoint_sha256": CHECKPOINT_SHA256,
        "manifest_sha256": sha256(path),
        "device": device,
        "samples": len(rows),
        "failures": sum(r["used_input_fallback"] for r in rows),
        "mean_psnr_db": None
        if any(r["metrics"]["psnr_db"] is None for r in rows)
        else float(np.mean([r["metrics"]["psnr_db"] for r in rows])),
        "mean_ssim": float(np.mean([r["metrics"]["ssim"] for r in rows])),
        "benchmark_claim": "requires independently audited official split and reproduction gates",
        "timing": "includes transfer and inference; no warmup; excludes model loading and file IO",
    }
    (output / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    return report


def prepare(root, output, *, expected_count=640):
    """Freeze matching official PNG/NPY stems, hashes and split cardinality before a run.

    Use the released precomputed CMFs for published evaluation. Cardinality alone does
    not establish split identity; archive the downloaded source and acquisition record.
    """
    root, output = Path(root).resolve(), Path(output).resolve()
    groups = {
        "blur": {
            p.stem: p
            for p in listing((root / "avg_blur").glob("*.png"))
            if not p.name.startswith(".")
        },
        "sharp": {
            p.stem: p for p in listing((root / "sharp").glob("*.png")) if not p.name.startswith(".")
        },
        "field": {
            p.stem: p
            for p in listing((root / "camera_motion_field").glob("*.npy"))
            if not p.name.startswith(".")
        },
    }
    ids = set(groups["blur"])
    if (
        expected_count < 1
        or len(ids) != expected_count
        or any(set(g) != ids for g in groups.values())
    ):
        raise ValueError("exact matching image/field IDs and expected split count required")
    samples = [
        {
            "id": key,
            **{
                kind: {"path": str(paths[key]), "sha256": sha256(paths[key])}
                for kind, paths in groups.items()
            },
        }
        for key in sorted(ids)
    ]
    spec = {
        "dataset": "GyroBlur-Synth",
        "split": "test",
        "expected_count": expected_count,
        "scope": "candidate full split" if expected_count == 640 else "subset smoke only",
        "samples": samples,
    }
    with output.open("x") as stream:
        stream.write(json.dumps(spec, indent=2, allow_nan=False) + "\n")
    return {"status": "prepared", "samples": len(samples), "manifest_sha256": sha256(output)}
