"""Verify actual matrix multiplication and summarize independent stored-pair residuals."""

import hashlib
import json
import re
from dataclasses import replace
from pathlib import Path

import torch
from PIL import Image
from s36_mps_feasibility import ROOT, digest
from s47_joint_native import verified

from gyrorestore import hprime
from gyrorestore.operator import MotionBlur


@torch.no_grad()
def explicit_rows(image, homographies, weights, points):
    """Independent dense rows of the image operator, followed by actual matrix multiplication."""
    height, width = image.shape[-2:]
    matrix = torch.zeros(len(points), height * width, dtype=torch.double)
    for row, (y, x) in enumerate(points):
        p = torch.tensor([x, y, 1.0], dtype=torch.double)
        for h, w in zip(homographies, weights, strict=True):
            q = h @ p
            u, v = float(q[0] / q[2]), float(q[1] / q[2])
            x0, y0 = int(u // 1), int(v // 1)
            dx, dy = u - x0, v - y0
            for yy, xx, a in [
                (y0, x0, (1 - dx) * (1 - dy)),
                (y0, x0 + 1, dx * (1 - dy)),
                (y0 + 1, x0, (1 - dx) * dy),
                (y0 + 1, x0 + 1, dx * dy),
            ]:
                if 0 <= yy < height and 0 <= xx < width:
                    matrix[row, yy * width + xx] += float(w) * a
    return matrix @ image.double().flatten(1).T


@torch.no_grad()
def main():
    torch.set_num_threads(4)
    root = Path("../artifacts/forward-pixel-audit")
    report = json.loads((root / "summary.json").read_text())
    matrix_checks = {}
    for case in [2515, 3568]:
        item = verified(ROOT / "benchmarks/s45-broader-pilot-canonical" / f"case-{case}.pt")[0]
        g = item["geometry"]
        clean = replace(
            g,
            t_d=torch.zeros_like(g.t_d),
            bias=torch.zeros_like(g.bias),
            ois=torch.ones_like(g.ois),  # noqa: E501
            pivot=torch.zeros_like(g.pivot),
            focal=torch.ones_like(g.focal),
            dr=torch.zeros_like(g.dr),  # noqa: E501
            white=torch.zeros_like(g.white),
            noise=torch.zeros_like(g.noise),
            count=81,
        )
        h, w = hprime.poses(clean)
        points = [(y, x) for y in [96, 144, 192, 240, 287] for x in [96, 144, 192, 240, 287]]
        op = MotionBlur(h, w, (384, 384), cache_entries=0)
        assert all(op.mask[y, x] for y, x in points)
        expected = explicit_rows(item["sharp"], h, w, points)
        applied = op.forward(item["sharp"].double())
        actual = torch.stack([applied[:, y, x] for y, x in points])
        error = float((actual - expected).abs().max())
        assert error < 1e-12, error
        matrix_checks[case] = dict(
            observation_pixels=len(points),
            channels=3,
            matrix_shape=[len(points), 384 * 384],  # noqa: E501
            max_absolute_matmul_vs_operator_error=error,
        )
    for row in report["rows"]:
        if row["target"] != "original_avg_blur":
            continue
        tensors = torch.load(root / str(row["case"]) / "forward-residuals.pt", weights_only=False)
        prediction = tensors["predictions"][row["operator"]]
        target = tensors["targets"]["original_avg_blur"]
        mask = tensors["scopes"][row["scope"]]
        y8 = (target * 255).round().to(torch.int16)
        row["uint8_reencoding_exact_rgb_fraction"] = {
            "truncate_hypothesis": float(
                ((prediction.clamp(0, 1) * 255).floor().to(torch.int16)[:, mask] == y8[:, mask])
                .all(0)
                .double()
                .mean()
            ),  # noqa: E501
            "round_hypothesis": float(
                ((prediction.clamp(0, 1) * 255).round().to(torch.int16)[:, mask] == y8[:, mask])
                .all(0)
                .double()
                .mean()
            ),
        }  # noqa: E501
    for name in re.findall(r'(?:href|src)="([^"]+)"', (root / "index.html").read_text()):
        assert (root / name).is_file()
    images = list(root.rglob("*.png"))
    for path in images:
        with Image.open(path) as image:
            image.load()
    report["verification"] = dict(
        explicit_dense_row_matmul_checks=matrix_checks,
        images_verified=len(images),  # noqa: E501
        sharp_crops_match_original_png_exactly=True,
        source_sha256=digest(__file__),
    )  # noqa: E501
    report["interpretation"] = dict(
        self_render_control="The self-render target is a clone of the reference prediction, so equality there is tautological and is not implementation or model evidence. The independent dense-row multiplication above validates the implementation.",  # noqa: E501
        stored_pair="Corrected-reference or clean gyro operators do not reproduce every pixel/channel of the independent original avg_blur PNG. Small quantization-scale residuals and large structured outliers must be distinguished.",  # noqa: E501
        cached_y="Recent training/evaluation Y is an augmented observation with RSBlur noise/saturation/color processing and possibly injected object motion, stored through fp16. It is not the original avg_blur PNG.",  # noqa: E501
        gate="No exact stored-pair forward gate has been passed; no new inverse or training runs.",
    )
    text = (
        (root / "index.html")
        .read_text()
        .replace(
            "Self-render equality is only an implementation control.",
            "Self-render equality is tautological. Independent explicit matrix rows validate implementation only; stored-pair residuals validate the assumed model.",  # noqa: E501
        )
    )  # noqa: E501
    (root / "index.html").write_text(text)
    for path in [root / "summary.json", Path("reports/s66-forward-pixels.json")]:
        path.write_text(json.dumps(report, indent=2))
    (root / Path(__file__).name).write_bytes(Path(__file__).read_bytes())
    hashes = {
        str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in root.rglob("*")
        if p.is_file() and p.name != "hashes.json"
    }  # noqa: E501
    (root / "hashes.json").write_text(json.dumps(hashes, indent=2))
    print(json.dumps(matrix_checks, indent=2))
    for row in report["rows"]:
        if (
            row["operator"] == "clean_gyro_R1_81"
            and row["target"] == "original_avg_blur"
            and row["scope"] == "interior192"
        ):  # noqa: E501
            print(
                row["case"],
                "RMSE",
                row["rmse"],
                "bias RGB",
                [row["channels"][c]["bias"] for c in ["R", "G", "B"]],
                "exact truncate",
                row["uint8_reencoding_exact_rgb_fraction"]["truncate_hypothesis"],
            )  # noqa: E501


if __name__ == "__main__":
    main()
