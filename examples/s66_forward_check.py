"""Per-pixel/channel HX-Y audit on independent stored pairs and cached observations."""

import hashlib
import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw
from r_gyroblur_real import encode
from s36_mps_feasibility import ROOT, digest
from s37_recipe_isolation import save_json
from s47_joint_native import verified
from s56_dual_pma import loss_mask
from s64_direct_operator import CASES, DirectCorrection

from gyrorestore import hprime
from gyrorestore.operator import MotionBlur


def statistics(residual, mask):
    values = residual[:, mask].double()
    absolute = values.abs()
    per_channel = {}
    for index, name in enumerate(["R", "G", "B"]):
        a = absolute[index]
        per_channel[name] = dict(
            mae=float(a.mean()),
            rmse=float(values[index].square().mean().sqrt()),
            bias=float(values[index].mean()),
            max_abs=float(a.max()),
            p95_abs=float(torch.quantile(a, 0.95)),
            p99_abs=float(torch.quantile(a, 0.99)),
        )  # noqa: E501
    return dict(
        pixels=int(mask.sum()),
        channels=per_channel,
        mae=float(absolute.mean()),
        rmse=float(values.square().mean().sqrt()),
        max_abs=float(absolute.max()),  # noqa: E501
        all_rgb_within={
            str(t): float((absolute <= t).all(0).double().mean()) for t in [1e-6, 1 / 255, 5 / 255]
        },
    )  # noqa: E501


@torch.no_grad()
def main():
    torch.set_num_threads(4)
    root = Path("../artifacts/forward-pixel-audit")
    root.mkdir(parents=True, exist_ok=False)
    plan = dict(
        cases=CASES,
        targets=["original_avg_blur", "cached_augmented_y", "self_render_control"],
        operators=[
            "clean_gyro_R1",
            "clean_gyro_R1_81",
            "label_corrected_reference",
            "fitted_observed_pixel",
        ],  # noqa: E501
        evaluation="same per-channel linear working RGB; no fitted gain, registration or gamma; no inversion/training",  # noqa: E501
        scopes=["common_geometric_support", "interior192", "existing_screened_fit192"],
        tolerances=[1e-6, 1 / 255, 5 / 255],
        caveat="Original dataset renderer unreleased; quantization, moving objects and non-camera effects may prevent camera-only HX equality. Cached Y additionally has RSBlur synthesis and fp16 storage.",  # noqa: E501
        source_sha256=digest(__file__),
    )
    save_json(root / "plan.json", plan)
    save_json(Path("reports/s66-forward-plan.json"), plan)
    (root / Path(__file__).name).write_bytes(Path(__file__).read_bytes())
    rows = []
    html = '<meta charset="utf-8"><title>Forward audit: HX vs stored Y</title><style>body{font:16px system-ui;background:#171a20;color:#eee;margin:24px}img{max-width:100%}a{color:#9cf}</style><h1>Per-channel, per-pixel forward audit</h1><p>Original dataset avg_blur and augmented cached Y are independent targets. Self-render equality is only an implementation control. Residual magnitudes are in linear working RGB; displayed panels use gallery gamma. Absolute-error display uses a fixed 0.05 full scale across every scene/operator/target. Full residual tensors and support masks are retained.</p>'  # noqa: E501
    data = ROOT / "repo-data/GyroBlur-Synth"
    for case in CASES:
        folder = root / str(case)
        folder.mkdir()
        source = ROOT / "benchmarks/s45-broader-pilot-canonical" / f"case-{case}.pt"
        item = verified(source)[0]
        top, left = map(int, item["box"])
        files = {name: data / f"train/{name}/{case:06d}.png" for name in ["sharp", "avg_blur"]}
        images = {
            name: torch.from_numpy(
                np.array(Image.open(path).convert("RGB"), dtype=np.float32)
            ).permute(2, 0, 1)
            / 255
            for name, path in files.items()
        }  # noqa: E501
        sharp = images["sharp"][:, top : top + 384, left : left + 384].contiguous()
        stored = images["avg_blur"][:, top : top + 384, left : left + 384].contiguous()
        assert torch.equal(sharp, item["sharp"]), "cached X differs from original sharp PNG"
        g = item["geometry"]
        clean = replace(
            g,
            t_d=torch.zeros_like(g.t_d),
            bias=torch.zeros_like(g.bias),
            ois=torch.ones_like(g.ois),
            pivot=torch.zeros_like(g.pivot),
            focal=torch.ones_like(g.focal),
            dr=torch.zeros_like(g.dr),
            white=torch.zeros_like(g.white),
            noise=torch.zeros_like(g.noise),
        )
        geometries = dict(
            clean_gyro_R1=hprime.poses(clean),
            clean_gyro_R1_81=hprime.poses(replace(clean, count=81)),
            label_corrected_reference=hprime.poses(g, item["recipe"]),
        )
        fitted_path = (
            Path("../artifacts/direct-operator-fit") / str(case) / "observed_recipe_pixel.pt"
        )
        fitted = DirectCorrection(g.count)
        fitted.load_state_dict(
            torch.load(fitted_path, weights_only=False, map_location="cpu")["state_dict"]
        )  # noqa: E501
        geometries["fitted_observed_pixel"] = hprime.poses(g, fitted())
        predictions = {}
        masks = {}
        for name, (h, w) in geometries.items():
            op = MotionBlur(h.float(), w.float(), (384, 384), cache_entries=0)
            predictions[name] = op.forward(sharp)
            masks[name] = op.mask
        common = torch.stack(list(masks.values())).all(0)
        interior = torch.zeros_like(common)
        interior[96:288, 96:288] = True
        screened = common & interior & loss_mask(item) & ~item["light"][0].bool()
        scopes = dict(
            common_geometric_support=common,
            interior192=common & interior,
            existing_screened_fit192=screened,
        )  # noqa: E501
        assert all(m.any() for m in scopes.values())
        targets = dict(
            original_avg_blur=stored,
            cached_augmented_y=item["y"],
            self_render_control=predictions["label_corrected_reference"].clone(),
        )
        torch.save(
            dict(
                sharp=sharp,
                targets=targets,
                predictions=predictions,
                scopes=scopes,
                residuals={
                    name: {t: pred - y for t, y in targets.items()}
                    for name, pred in predictions.items()
                },
            ),
            folder / "forward-residuals.pt",
        )  # noqa: E501
        save_json(
            folder / "sources.json",
            dict(
                crop_yx=[top, left],
                files={str(p): digest(p) for p in [source, fitted_path, *files.values()]},
            ),
        )  # noqa: E501
        for name, predicted in predictions.items():
            for target, y in targets.items():
                residual = predicted - y
                for scope, mask in scopes.items():
                    rows.append(
                        dict(
                            case=case,
                            operator=name,
                            target=target,
                            scope=scope,
                            **statistics(residual, mask),
                        )
                    )
                if target == "self_render_control":
                    continue

                def crop(x):
                    return x[:, 96:288, 96:288]

                panels = [
                    ("X", encode(crop(sharp))),
                    ("stored Y", encode(crop(y))),
                    ("H X", encode(crop(predicted))),
                    (
                        "abs error / 0.05",
                        (
                            crop(residual).abs().clamp(0, 0.05).permute(1, 2, 0).numpy()
                            / 0.05
                            * 255
                        ).astype(np.uint8),
                    ),
                ]  # noqa: E501
                sheet = Image.new("RGB", (192 * 4, 224), "white")
                draw = ImageDraw.Draw(sheet)
                for i, (label, array) in enumerate(panels):
                    sheet.paste(Image.fromarray(array), (i * 192, 32))
                    draw.text((i * 192 + 4, 8), label, fill="black")  # noqa: E501
                label = f"{name}_{target}"
                sheet.save(folder / f"{label}.png")
                html += f'<h2>{case}: {name} / {target}</h2><a href="{case}/{label}.png"><img src="{case}/{label}.png"></a>'  # noqa: E501
        print("AUDITED", case, flush=True)
        save_json(root / "rows.json", rows)
    r = dict(plan=plan, rows=rows)
    save_json(root / "summary.json", r)
    save_json(Path("reports/s66-forward-pixels.json"), r)
    (root / "index.html").write_text(html)
    hashes = {
        str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in root.rglob("*")
        if p.is_file() and p.name != "hashes.json"
    }  # noqa: E501
    (root / "hashes.json").write_text(json.dumps(hashes, indent=2))


if __name__ == "__main__":
    main()
