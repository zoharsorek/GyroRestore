"""019 §17: MonitorEval logs S (psnr/ssim) and R (reblur) monitor scores from tiny caches."""

import sys
from pathlib import Path

import lightning as L
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "examples"))
from test_refiner import shards, tiny_config  # noqa: E402

from gyrorestore.training.callbacks import MonitorEval  # noqa: E402
from gyrorestore.training.refiner import RefinerLightningModule  # noqa: E402


def test_monitor_eval_logs_s_and_r(tmp_path):
    import refiner_run

    shards(tmp_path / "c")
    g = torch.Generator().manual_seed(0)
    s = [{"x_k": torch.rand(3, 32, 32, generator=g).half(),
          "x": (np.random.default_rng(i).random((32, 32, 3)) * 255).astype(np.uint8),
          "support": torch.ones(32, 32, dtype=torch.bool)} for i in range(2)]  # fmt: skip
    r = [{"x_k": torch.rand(3, 32, 32, generator=g).half(), "y": torch.rand(3, 32, 32, generator=g),
          "h": torch.eye(3).repeat(3, 1, 1), "w": torch.full((3,), 1 / 3),
          "support": torch.ones(32, 32, dtype=torch.bool)}]  # fmt: skip
    torch.save(s, tmp_path / "s.pt")
    torch.save(r, tmp_path / "r.pt")
    cfg = tiny_config(tmp_path)
    train, val = refiner_run.loaders(cfg)
    monitor = MonitorEval(tmp_path / "s.pt", tmp_path / "r.pt", every_n_epochs=1)
    monitor.iqa, monitor.iqa_device = {}, torch.device("cpu")  # NR metrics need real-size images
    trainer = L.Trainer(fast_dev_run=1, accelerator="cpu", logger=False, enable_checkpointing=False,
                        enable_progress_bar=False, callbacks=[monitor])  # fmt: skip
    trainer.fit(RefinerLightningModule(cfg), train, val)
    m = trainer.callback_metrics
    assert {"monitor_s/psnr", "monitor_s/ssim", "monitor_r/reblur"} <= set(m)
    # one training step from the zero-init (identity) refiner: S psnr stays near x_K's own score
    from gyrorestore.benchmark import gyroblur_metrics

    base = np.mean([gyroblur_metrics(c["x_k"].float(), c["x"])["psnr_db"] for c in s])
    assert abs(float(m["monitor_s/psnr"]) - base) < 1.0
