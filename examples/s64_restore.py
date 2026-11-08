"""Evaluate frozen one-stage restoration with directly fitted per-record operators."""

import argparse
import hashlib
import json
import math
import statistics
from pathlib import Path

import torch
from PIL import Image, ImageDraw
from r_gyroblur_real import encode
from s36_mps_feasibility import CHAIN, ROOT, digest
from s37_recipe_isolation import save_json
from s47_joint_native import verified
from s56_dual_pma import check_stats, loss_mask
from s62_operator_spectrum import fresh
from s64_direct_operator import ARMS, CASES, DirectCorrection


class FixedRecipe(torch.nn.Module):
    def __init__(self, prediction):
        super().__init__()
        self.value = torch.nn.Parameter(prediction.float().to("mps"), requires_grad=False)

    def forward(self, inputs, *_):
        return self.value[None].expand(len(inputs), -1)


class FixedExposure(torch.nn.Module):
    def __init__(self, logits):
        super().__init__()
        self.logits = torch.nn.Parameter(logits.float().cpu(), requires_grad=False)

    def forward(self, poses, masses, image, grid):
        scores = math.log(2) * self.logits.tanh()
        alpha = masses.to(scores) * scores.exp()
        alpha = (alpha / alpha.sum())[:, None, None].expand(-1, *image.shape[-2:])
        return alpha, scores


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--case", type=int, choices=CASES)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(4)
    root = Path("../artifacts/direct-operator-fit")
    source = json.loads((root / "summary.json").read_text())
    model = fresh().eval().requires_grad_(False)
    frozen = {
        k: v.detach().cpu().clone()
        for k, v in model.state_dict().items()
        if not (k.startswith("chain.recipe.") or k.startswith("reweighter."))
    }
    base_predict = model.chain.predict_params
    saved_rows = root / "restoration.json"
    if saved_rows.exists() and not args.resume:
        raise RuntimeError("existing restoration rows; use --resume")
    rows = json.loads(saved_rows.read_text()) if args.resume else []
    completed = {(r["case"], r["arm"]) for r in rows}
    html = '<meta charset="utf-8"><title>Direct operator fit: synthetic diagnostic</title><style>body{font:16px system-ui;background:#171a20;color:#eee;margin:24px}a{color:#9cf}img{max-width:100%}</style><h1>Direct operator fitting: paired synthetic diagnostic</h1><p>Sharp ground truth is used for operator fitting. These fits are not a real-image calibration method. Frozen original one-stage chain; predictor, DRUNet and refiner weights unchanged. Predictor outputs are fixed at nominal zero-correction values per case. Matched fits use exact-render targets; observed fits use the dataset blur. No sealed or CBSD68 data.</p>'  # noqa: E501
    for case in [args.case] if args.case else CASES:
        item = verified(ROOT / "benchmarks/s45-broader-pilot-canonical" / f"case-{case}.pt")[0]
        with torch.no_grad():
            ls, lc = base_predict(
                item["inputs_h"][None].to("mps"),
                item["sigma_n"][None].to("mps"),
                torch.zeros(1, 10, device="mps"),
            )
        model.chain.predict_params = lambda *_, ls=ls, lc=lc: (ls, lc)
        folder = root / str(case)
        Image.fromarray(encode(item["y"][:, 96:288, 96:288])).save(folder / "input.png")
        Image.fromarray(encode(item["sharp"][:, 96:288, 96:288])).save(folder / "sharp.png")
        settings = [
            ("initial", torch.zeros(10), torch.zeros(item["geometry"].count)),
            ("oracle", item["recipe"], torch.zeros(item["geometry"].count)),
        ]
        for target in ["matched", "observed"]:
            for arm in ARMS:
                saved = torch.load(
                    folder / f"{target}_{arm}.pt", weights_only=False, map_location="cpu"
                )
                direct = DirectCorrection(
                    item["geometry"].count,
                    wide=arm == "wide_pivot_pixel",
                    exposure=arm == "recipe_exposure_psd",
                )
                direct.load_state_dict(saved["state_dict"])
                settings.append((f"{target}_{arm}", direct().detach(), direct.logits.detach()))
        for arm, prediction, logits in settings:
            if (case, arm) in completed:
                assert (folder / f"{arm}.png").is_file()
                assert (folder / f"{arm}-restored.pt").is_file()
                continue
            model.chain.recipe = FixedRecipe(prediction)
            model.reweighter = FixedExposure(logits)
            result = model(item)
            check_stats(result["stats"])
            mask = loss_mask(item)
            assert result["valid"].cpu()[mask].all()
            mse = ((result["final"][0].clamp(0, 1) - item["sharp"]).square() * mask).sum() / (
                3 * mask.sum()
            )
            row = dict(case=case, arm=arm, psnr=float(-10 * mse.log10()), stats=result["stats"])
            rows.append(row)
            Image.fromarray(encode(result["final"][0, :, 96:288, 96:288])).save(
                folder / f"{arm}.png"
            )
            torch.save(result["final"].cpu(), folder / f"{arm}-restored.pt")
            save_json(root / "restoration.json", rows)
            print("RESTORED", row, flush=True)
        for target in ["matched", "observed"]:
            labels = ["input", "sharp", "initial", "oracle"] + [f"{target}_{arm}" for arm in ARMS]
            sheet = Image.new("RGB", (192 * 4, 224 * 2), "white")
            draw = ImageDraw.Draw(sheet)
            for i, label in enumerate(labels):
                x, y = (i % 4) * 192, (i // 4) * 224
                sheet.paste(Image.open(folder / f"{label}.png"), (x, y + 32))
                draw.text((x + 4, y + 6), label, fill="black")
            sheet.save(folder / f"panel_{target}.png")
            html += f'<h2>Case {case} — {target}</h2><a href="{case}/panel_{target}.png"><img src="{case}/panel_{target}.png"></a>'  # noqa: E501
        if args.case is None:
            (root / "index.html").write_text(html)
    assert all(
        torch.equal(v.detach().cpu(), frozen[k])
        for k, v in model.state_dict().items()
        if k in frozen
    )
    if len(rows) != 80:
        print("PARTIAL", len(rows), "/80; resume remaining cases", flush=True)
        return
    if args.case is not None:
        # Rebuild the complete gallery from the per-case panels after the last resume.
        for case in CASES:
            for target in ["matched", "observed"]:
                html += f'<h2>Case {case} — {target}</h2><a href="{case}/panel_{target}.png"><img src="{case}/panel_{target}.png"></a>'  # noqa: E501
        (root / "index.html").write_text(html)
    summary = {
        arm: statistics.mean(r["psnr"] for r in rows if r["arm"] == arm)
        for arm in ["initial", "oracle"]
        + [f"{t}_{a}" for t in ["matched", "observed"] for a in ARMS]
    }
    source["restoration"] = rows
    source["restoration_psnr"] = summary
    source["restoration_provenance"] = dict(
        checkpoint_sha256=digest(CHAIN),
        frozen_weights_verified=True,
        source_sha256=digest(__file__),
    )
    save_json(Path("reports/s64-direct-operator.json"), source)
    save_json(root / "summary.json", source)
    print("PSNR", summary, flush=True)
    hashes = {
        str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in root.rglob("*")
        if p.is_file() and p.name != "hashes.json"
    }
    (root / "hashes.json").write_text(json.dumps(hashes, indent=2))


if __name__ == "__main__":
    main()
