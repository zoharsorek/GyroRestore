"""019 §32 condition 7: run 1 (the Lightning warm-up configs) reproduces the pre-§32 trainers.

Same data, seed and index stream; after N CPU steps the parameters (max relative Δ ≤ 1e-6) and the
per-step losses (≤ 1e-7) must match the old trainers for all three heads.
"""

from __future__ import annotations

import random
import sys
import types
from argparse import Namespace
from dataclasses import asdict
from pathlib import Path

import lightning as L
import pytest
import torch

sys.path.insert(0, str(Path(__file__).parents[1] / "examples"))
import head_cache  # noqa: E402
import r27_refiner as r27  # noqa: E402
import s30_predictor  # noqa: E402
import s31_recipe  # noqa: E402

from gyrorestore import perturb  # noqa: E402
from gyrorestore.training.config import apply_overrides, load_config  # noqa: E402
from gyrorestore.training.runners import training_runner  # noqa: E402

N, BATCH = 20, 4
TINY_DRUNET = "model.drunet={'widths': (4, 8, 8, 8), 'blocks': 2}"
PARAM_RTOL, LOSS_TOL = 1e-6, 1e-7
_S32 = "gyrorestore.training.configs.s32"


class LossRecorder(L.Callback):
    """Per-step training losses of the new run."""

    seen: list[float] = []

    def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx) -> None:  # noqa: ANN001
        LossRecorder.seen.append(float(outputs["loss"]))


def table_rows(n: int, seed: int) -> list[dict]:
    g = torch.Generator().manual_seed(seed)
    rows = []
    for i in range(n):
        p = perturb.sample(random.Random(seed * 1000 + i), 1280, 720, clean=False, dr=True)
        rows.append(
            {
                "case": seed * 1000 + i,
                "draw": 0,
                "k": float(torch.rand(1, generator=g)) * 1.5,
                "perturbation": asdict(p),
                "inputs": torch.rand(9, 24, 32, generator=g).half(),
                "sigma_n": 0.01 + 0.02 * float(torch.rand(1, generator=g)),
                "gyro": torch.randn(3, 64, generator=g) * 0.1,
                "table_l1": torch.rand(9, 7, generator=g),
                "table_psnr": torch.rand(9, 7, generator=g),
                "box": (0, 0, 384, 384),
            }
        )
    return rows


def chain_rows(n: int, seed: int, h: int = 264, w: int = 280) -> list[dict]:
    g = torch.Generator().manual_seed(seed)
    return [
        {
            "s1": torch.rand(3, h, w, generator=g).half(),
            "z1": torch.rand(3, h, w, generator=g).half(),
            "r1": (torch.randn(3, h, w, generator=g) * 0.01).half(),
            "light": torch.rand(h, w, generator=g) > 0.9,
            "valid": torch.rand(h, w, generator=g) > 0.05,
            "sharp": (torch.rand(h, w, 3, generator=g) * 255).to(torch.uint8),
            "sigma_u": 0.1,
            "clean": i % 2 == 0,
            "base_psnr": 20.0,
        }
        for i in range(n)
    ]


def new_run(config: str, tmp: Path, overrides: list[str]) -> dict[str, torch.Tensor]:
    cfg = apply_overrides(load_config(config), [TINY_DRUNET, "training.max_epochs=1", *overrides])
    cfg.callbacks.append({"cls": f"{__name__}:LossRecorder"})
    cfg.eval = []
    LossRecorder.seen = []
    rec = training_runner.run(cfg, tmp / "new", device="cpu")
    last = rec["selection"]["last_path"]
    return torch.load(last, map_location="cpu", weights_only=False)["state_dict"]


def compare(
    old: dict[str, torch.Tensor], new: dict[str, torch.Tensor], old_losses: list[float]
) -> dict:
    worst = max(float(((new[k] - v).abs() / v.abs().clamp_min(1e-12)).max()) if v.numel() else 0.0
                for k, v in old.items())  # fmt: skip
    absolute = max(float((new[k] - v).abs().max()) for k, v in old.items() if v.numel())
    dl = max(abs(a - b) for a, b in zip(old_losses, LossRecorder.seen, strict=True))
    assert len(old_losses) == len(LossRecorder.seen) == N
    return {"param_rel": worst, "param_abs": absolute, "loss": dl}


def test_recipe_head_matches_the_old_trainer(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    data = tmp_path / "d"
    data.mkdir()
    head_cache.write(table_rows(6, 1), data / "train_000.pt")
    head_cache.write(table_rows(6, 2), data / "train_inputs_000.pt")
    head_cache.write(table_rows(4, 3), data / "val_000.pt")
    outs, targets = [], []
    orig_batch = s31_recipe.batch

    def batch(rows):  # noqa: ANN001, ANN202
        b = orig_batch(rows)
        if torch.is_grad_enabled():
            targets.append(b[3])
        return b

    class Recording(s31_recipe.RecipeHead):
        def forward(self, *a):  # noqa: ANN002, ANN202
            out = super().forward(*a)
            if torch.is_grad_enabled():
                outs.append(out.detach())
            return out

    monkeypatch.setattr(s31_recipe, "batch", batch)
    monkeypatch.setattr(s31_recipe, "RecipeHead", Recording)
    s31_recipe.train(Namespace(data=data, out=tmp_path / "old", steps=N, batch=BATCH, lr=1e-3))
    old_losses = [float((o - t).square().mean()) for o, t in zip(outs, targets, strict=True)]
    old = torch.load(tmp_path / "old" / "recipe.pt", weights_only=True)
    state = new_run(f"{_S32}.warmup_recipe", tmp_path, [
        f"paths.tables={data}", f"data.train.batches_per_epoch={N}",
        f"data.train.batch_sampler.steps={N}", f"data.train.batch_sampler.batch={BATCH}",
        f"data.train.batch_size={BATCH}"])  # fmt: skip
    new = {k[len("model.recipe.") :]: v for k, v in state.items() if k.startswith("model.recipe.")}
    res = compare(old, new, old_losses)
    print("EQUIV recipe", res)
    assert res["param_rel"] <= PARAM_RTOL and res["loss"] <= LOSS_TOL


def test_predictor_head_matches_the_old_trainer(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    data = tmp_path / "d"
    data.mkdir()
    head_cache.write(table_rows(10, 4), data / "train_000.pt")
    head_cache.write(table_rows(4, 5), data / "val_000.pt")
    head_cache.write(table_rows(4, 6), data / "held_000.pt")
    old_losses = []
    orig = s30_predictor.interp_table

    def interp(*a):  # noqa: ANN002, ANN202
        out = orig(*a)
        if a[1].requires_grad:  # the training step, not the logging pass
            old_losses.append(float(out.mean()))
        return out

    monkeypatch.setattr(s30_predictor, "interp_table", interp)
    s30_predictor.train(
        Namespace(data=data, fold="none", steps=N, batch=BATCH, out=tmp_path / "old")
    )
    old = torch.load(tmp_path / "old" / "predictor.pt", weights_only=True)
    state = new_run(f"{_S32}.warmup_predictor", tmp_path, [
        f"paths.tables={data}", f"data.train.batches_per_epoch={N}",
        f"data.train.batch_sampler.steps={N}", f"data.train.batch_sampler.batch={BATCH}",
        f"data.train.batch_size={BATCH}"])  # fmt: skip
    new = {k[len("model.predictor."):]: v for k, v in state.items()
           if k.startswith("model.predictor.")}  # fmt: skip
    res = compare(old, new, old_losses)
    print("EQUIV predictor", res)
    assert res["param_rel"] <= PARAM_RTOL and res["loss"] <= LOSS_TOL


@pytest.mark.slow  # 20 refiner steps on 264×280 crops through both trainers: ~4 min on CPU
def test_refiner_head_matches_the_old_trainer(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    data = tmp_path / "c"
    data.mkdir()
    head_cache.write(chain_rows(5, 7), data / "train_000.pt")
    head_cache.write(chain_rows(2, 8), data / "val_000.pt")
    head_cache.write(chain_rows(2, 9), data / "held_000.pt")
    old_losses = []
    proxy = types.SimpleNamespace(
        **{k: getattr(r27.F, k) for k in dir(r27.F) if not k.startswith("__")}
    )

    def l1(a, b):  # noqa: ANN001, ANN202
        out = torch.nn.functional.l1_loss(a, b)
        if torch.is_grad_enabled():
            old_losses.append(float(out))
        return out

    proxy.l1_loss = l1
    monkeypatch.setattr(r27, "F", proxy)
    r27.train_e1(Namespace(data=data, steps=N, out=tmp_path / "old", arm="refiner", base="e1",
                           log_every=N, device="cpu"))  # fmt: skip
    old = torch.load(tmp_path / "old" / "last.pt", weights_only=False)["state"]
    old = {k[len("head.") :]: v for k, v in old.items()}
    state = new_run(f"{_S32}.warmup_refiner", tmp_path, [
        f"paths.chain={data}", f"data.train.batches_per_epoch={N}",
        f"data.train.batch_sampler.steps={N}", "data.train.batch_sampler.height=264",
        "data.train.batch_sampler.width=280"])  # fmt: skip
    new = {k[len("model.refiner."):]: v for k, v in state.items()
           if k.startswith("model.refiner.")}  # fmt: skip
    res = compare(old, new, old_losses)
    print("EQUIV refiner", res)
    assert res["param_rel"] <= PARAM_RTOL and res["loss"] <= LOSS_TOL
