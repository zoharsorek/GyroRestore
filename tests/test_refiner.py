"""019 §16: the x_K-only refiner, its cache dataset, the LightningModule, runner and trigger."""

import inspect
import os
import sys
from pathlib import Path

import lightning as L
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "examples"))
sys.path.insert(0, str(Path(__file__).parent))
from test_unrolled import shift_operator, tiny_prior  # noqa: E402

from gyrorestore.refine import Refiner  # noqa: E402
from gyrorestore.training.callbacks import phase2_trigger  # noqa: E402
from gyrorestore.training.configs.refiner_phase1 import get_config  # noqa: E402
from gyrorestore.training.data import RefinerCache  # noqa: E402
from gyrorestore.training.refiner import RefinerLightningModule  # noqa: E402
from gyrorestore.unrolled import Unrolled  # noqa: E402

TINY = {"width": 4, "encoder": (1, 1, 1), "decoder": (1, 1, 1), "middle": 1}
DRUNET = Path(os.environ.get("R1_DRUNET", Path.home() / "thesis/weights/drunet_color.pth"))


def test_refiner_is_identity_at_init_sees_only_x_and_rebuilds_from_keys():
    r = Refiner(**TINY)
    x = torch.rand(3, 21, 30)
    assert torch.equal(r(x), x) and torch.equal(r(x[None]), x[None])
    assert list(inspect.signature(r.forward).parameters) == ["x"]  # no y, no y-derived input
    torch.nn.init.normal_(r.outro.weight, std=0.1)
    state = {f"refiner.{k}": v for k, v in r.state_dict().items()}
    again = Refiner.from_state(state)
    again.load_state_dict({k[len("refiner.") :]: v for k, v in state.items()})
    assert torch.equal(again(x), r(x)) and not torch.equal(r(x), x)


def test_unrolled_with_refiner_equals_backbone_at_init():
    y = torch.rand(3, 32, 32, dtype=torch.float64)
    op = shift_operator((32, 32))
    mask = op.mask.expand(3, -1, -1)
    base = Unrolled(tiny_prior(), iterations=2, cg_steps=2).double()
    model = Unrolled(tiny_prior(), iterations=2, cg_steps=2, refiner=Refiner(**TINY)).double()
    torch.testing.assert_close(
        model(y, 0.02, op, mask)[0], base(y, 0.02, op, mask)[0], rtol=0, atol=0
    )


def shards(folder, n=24, size=32):
    folder.mkdir(parents=True, exist_ok=True)
    g = torch.Generator().manual_seed(0)
    rows = []
    for i in range(n):
        x = torch.rand(3, size, size, generator=g)
        rows.append({"case": i, "x_k": (x + 0.05 * torch.randn(3, size, size, generator=g)).half(),
                     "x": (x * 255).round().to(torch.uint8), "support": x[0] > 0.3})  # fmt: skip
    torch.save(rows, folder / "ref_0000.pt")


def test_dihedral_moves_xk_x_and_support_together(tmp_path):
    folder = tmp_path / "c"
    folder.mkdir()
    x = torch.rand(3, 16, 16)
    torch.save([{"case": 1, "x_k": x.half(), "x": (x * 255).round().to(torch.uint8),
                 "support": (x * 255).round()[0] > 128}], folder / "ref_0000.pt")  # fmt: skip
    data = RefinerCache(folder, val=False, augment=True)
    for epoch in range(8):  # several draws of the transform
        item = data[epoch * len(data)]
        assert torch.equal(item["support"], (item["x"] * 255).round()[0] > 128)
        torch.testing.assert_close(item["x_k"], item["x"], atol=3e-3, rtol=0)  # fp16 vs uint8
    assert len(RefinerCache(folder, val=True, augment=False)) == 0  # case 1 is not held out


def tiny_config(tmp_path, **training):
    cfg = get_config()
    cfg.model = TINY
    defaults = dict(max_steps=6, batch=4, workers=0, pace_start=0,
                    accelerator="cpu",
                    pace_window=2)  # fmt: skip
    cfg.training.update(defaults | training)
    cfg.training.scheduler.warmup = 2
    cfg.data.cache = str(tmp_path / "c")
    cfg.export.out = str(tmp_path / "out")
    return cfg


def test_module_fast_dev_run(tmp_path):
    shards(tmp_path / "c")
    import refiner_run

    cfg = tiny_config(tmp_path)
    train, val = refiner_run.loaders(cfg)
    trainer = L.Trainer(fast_dev_run=2, accelerator="cpu", logger=False, enable_checkpointing=False,
                        enable_progress_bar=False)  # fmt: skip
    trainer.fit(RefinerLightningModule(cfg), train, val)


def test_kill_and_resume_equals_straight_run(tmp_path):
    import refiner_run

    for name in ("straight", "killed"):
        shards(tmp_path / name / "c")
    straight = tiny_config(tmp_path / "straight", max_steps=10)
    refiner_run.run(straight)
    killed = tiny_config(tmp_path / "killed", max_steps=10, stop_epochs=1)
    refiner_run.run(killed)  # stops after epoch 1 with last.ckpt
    killed.training.stop_epochs = None
    refiner_run.run(killed)  # resumes from last.ckpt
    a = torch.load(tmp_path / "straight/out/refiner.pt")
    b = torch.load(tmp_path / "killed/out/refiner.pt")
    assert all(torch.allclose(a[k], b[k], atol=1e-6) for k in a)
    assert (tmp_path / "killed/out/val_curve.jsonl").exists()


def test_pace_gate_exits_3(tmp_path):
    import refiner_run

    shards(tmp_path / "c")
    with pytest.raises(SystemExit) as stop:
        refiner_run.run(tiny_config(tmp_path, budget_hours=1e-9))
    assert stop.value.code == 3 and (tmp_path / "out/last.ckpt").exists()


def test_phase2_trigger():
    rising = [(s, 20 + 0.001 * s) for s in range(0, 30_001, 500)]
    flat = [(s, 20 + 0.01 * ((s // 500) % 2)) for s in range(0, 30_001, 500)]
    assert phase2_trigger(rising)["trigger"]
    assert not phase2_trigger(flat)["trigger"]
    assert not phase2_trigger(rising[:2])["trigger"]


@pytest.mark.skipif(not DRUNET.exists(), reason="needs DRUNet")
def test_eval_loader_builds_the_refiner_from_a_merged_checkpoint(tmp_path):
    import u018_pilot
    from recipe_e2e import restorer

    r = Refiner(**TINY)
    torch.nn.init.normal_(r.outro.weight, std=0.1)
    model, _ = u018_pilot.build_model(str(DRUNET), "denoiser", 8, 10, torch.device("cpu"))
    merged = model.state_dict() | {f"refiner.{k}": v for k, v in r.state_dict().items()}
    torch.save(merged, tmp_path / "merged.pt")
    loaded = restorer(str(DRUNET), tmp_path / "merged.pt", torch.device("cpu"))
    assert loaded.refiner is not None
    assert torch.equal(loaded.refiner.outro.weight, r.outro.weight)


def test_crash_after_an_epoch_resumes_exactly(tmp_path, monkeypatch):
    """A preemption (the process dies after an epoch-end last.ckpt) resumes bit-for-bit."""
    import refiner_run

    class Crash(L.Callback):
        on = True

        def on_train_epoch_start(self, trainer, *_):
            if trainer.current_epoch == 1 and Crash.on:
                raise RuntimeError("preempted")

    init = L.Trainer.__init__
    monkeypatch.setattr(
        L.Trainer,
        "__init__",
        lambda self, *a, callbacks=(), **k: init(self, *a, callbacks=[Crash(), *callbacks], **k),
    )
    for name in ("straight", "crashed"):
        shards(tmp_path / name / "c")
    Crash.on = False
    refiner_run.run(tiny_config(tmp_path / "straight", max_steps=10))
    Crash.on = True
    crashed = tiny_config(tmp_path / "crashed", max_steps=10)
    with pytest.raises(RuntimeError):
        refiner_run.run(crashed)
    assert (tmp_path / "crashed/out/last.ckpt").exists()  # written at the epoch end
    Crash.on = False
    refiner_run.run(crashed)
    a = torch.load(tmp_path / "straight/out/refiner.pt")
    b = torch.load(tmp_path / "crashed/out/refiner.pt")
    assert all(torch.equal(a[k], b[k]) for k in a)


def test_n_fixed_formula():
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "examples"))
    from refiner_run import n_fixed

    assert (
        n_fixed(0.3, 3.3) == 30_000 and n_fixed(0.6, 3.3) == 19_800 and n_fixed(0.5, 3.3) == 23_760
    )


def test_phase1_path_unchanged_vs_cleared_commit(tmp_path, monkeypatch):
    """§16 smoke (auditor): with no `monitor` key the runner equals the cleared 6ea8cb0 runner:
    identical per-step losses, val curve and final weights (no extra callback, no RNG change)."""
    import importlib.util
    import subprocess

    import refiner_run

    from gyrorestore.training import refiner as module

    source = subprocess.run(["git", "show", "6ea8cb0:examples/refiner_run.py"], cwd=ROOT,
                            capture_output=True, text=True, check=True).stdout  # fmt: skip
    old_path = ROOT / "examples" / "_refiner_run_6ea8cb0.py"
    old_path.write_text(source)
    try:
        spec = importlib.util.spec_from_file_location("refiner_run_old", old_path)
        old = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(old)
    finally:
        old_path.unlink()
    step = module.RefinerLightningModule.training_step
    out = {}
    for name, runner in (("old", old), ("new", refiner_run)):
        losses = []

        def record(self, batch, i, losses=losses):
            value = step(self, batch, i)
            losses.append(float(value))
            return value

        monkeypatch.setattr(module.RefinerLightningModule, "training_step", record)
        shards(tmp_path / name / "c")
        runner.run(tiny_config(tmp_path / name, max_steps=10))
        weights = torch.load(tmp_path / name / "out/refiner.pt")
        curve = (tmp_path / name / "out/val_curve.jsonl").read_text()
        out[name] = (losses, weights, curve)
    assert out["old"][0] == out["new"][0] and len(out["new"][0]) == 10
    assert all(torch.equal(out["old"][1][k], out["new"][1][k]) for k in out["old"][1])
    assert out["old"][2] == out["new"][2]


def test_require_prefix_rejects_paths_off_the_ssd(tmp_path):
    import refiner_run

    shards(tmp_path / "c")
    cfg = tiny_config(tmp_path)
    cfg.require_prefix = "/Volumes/PortableSSD"
    with pytest.raises(AssertionError):
        refiner_run.run(cfg)


def test_psnr_loss_ignores_empty_mask_crops():
    """§16 smoke bug: a crop with an empty support made the batch loss NaN."""
    from gyrorestore.training.refiner import MaskedPSNRLoss

    pred, target = torch.rand(2, 3, 8, 8), torch.rand(2, 3, 8, 8)
    mask = torch.zeros(2, 8, 8, dtype=torch.bool)
    mask[0] = True
    loss = MaskedPSNRLoss()(pred, target, mask)
    assert torch.isfinite(loss) and torch.allclose(
        loss, MaskedPSNRLoss()(pred[:1], target[:1], mask[:1])
    )
    assert MaskedPSNRLoss()(pred, target, torch.zeros_like(mask)) == 0
