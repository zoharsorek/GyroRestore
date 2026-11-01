"""019 §32 task-level run: whole-frame records with patches drawn at load time, the inner-box loss
mask, the per-frame image loss, the predictor's σ cap and init, and the non-finite skip rules."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import lightning as L
import pytest
import torch
from torch import nn

from gyrorestore import hprime
from gyrorestore.operator import valid_mask
from gyrorestore.predictor import ParamPredictor, sigma_map
from gyrorestore.training.datasets import frames as fr
from gyrorestore.training.datasets.chain import GEOMETRY_TOL_PX
from gyrorestore.training.losses.chain import masked_l1

RECORD = Path(
    "/Volumes/PortableSSD/Zohar Research/benchmarks/s32-dev-r1/frames/train_frames_0000.pt"
)
GYRO = Path(__file__).parents[1] / "data/GyroBlur-Synth"
needs_data = pytest.mark.skipif(
    not RECORD.exists() or not (GYRO / "gyro_train.txt").exists(),
    reason="needs a whole-frame record (SSD s32-dev-r1, case 4577) and the S gyro stream",
)


@pytest.fixture(scope="module")
def frames(tmp_path_factory) -> fr.FramePatches:
    """One train record (case 4577) laid out as s30_table --whole writes it."""
    root = tmp_path_factory.mktemp("frames")
    row = torch.load(RECORD, weights_only=False)[0]
    torch.save([row], root / "train_frames_0000.pt")
    return fr.FramePatches(str(root), "train", gyro_root=str(GYRO))


@needs_data
@pytest.mark.parametrize("seed", [None, 7, 2**40 + 3])
def test_patch_operator_matches_the_live_geometry(frames, seed):
    """The window's poses (full-frame H conjugated by the window offset) equal hprime's rebuilt
    uncorrected operator for that box (≤ GEOMETRY_TOL_PX), centred and seeded windows alike."""
    item = frames[0 if seed is None else (0, seed)]
    built = hprime.sampled(hprime.poses(item["geometry"])[0])
    stored = hprime.sampled(item["poses"][0].double())
    assert float((built - stored).abs().max()) <= GEOMETRY_TOL_PX
    top, left = item["box"].tolist()
    assert 0 <= top <= 720 - fr.WINDOW and 0 <= left <= 1280 - fr.WINDOW
    assert item["y"].shape == item["sharp"].shape == (3, fr.WINDOW, fr.WINDOW)


@needs_data
def test_windows_are_seeded_and_the_sampler_replays_an_epoch(frames):
    assert frames[(0, 11)]["box"].tolist() == frames[(0, 11)]["box"].tolist()
    centred = frames[0]["box"].tolist()
    assert centred == [(720 - fr.WINDOW) // 2, (1280 - fr.WINDOW) // 2]
    a, b = fr.PatchSampler(5, 4, 3, seed=1), fr.PatchSampler(5, 4, 3, seed=1)
    a.set_epoch(2)
    b.set_epoch(2)
    assert list(a) == list(b)
    b.set_epoch(3)
    assert list(a) != list(b)


@needs_data
def test_a_record_on_the_wrong_side_of_the_val_split_fails(frames, tmp_path):
    row = torch.load(RECORD, weights_only=False)[0]
    torch.save([row], tmp_path / "val_frames_0000.pt")
    with pytest.raises(ValueError, match="wrong side"):
        fr.FramePatches(str(tmp_path), "val", gyro_root=str(GYRO))[0]


@needs_data
def test_loss_mask_is_inner_box_and_live_support_and_keeps_light(frames):
    """Auditor: mask = inner box ∧ live support inside the window; light pixels in the inner box
    ARE in the loss; the support term ignores light; with a RecipeNet-shifted H′ the mask still
    excludes every pixel whose support leaves the window."""
    from test_training_chain_module import config

    from gyrorestore.training.lightning_modules.chain_module import ChainLightningModule

    cfg = config("full_joint", ("drunet",))
    cfg.model.predictor = {**cfg.model.predictor, "recipe_dim": 10}
    cfg.chain.inner = fr.INNER
    torch.manual_seed(0)
    m = ChainLightningModule(cfg)
    item = frames[(0, 5)]
    item["light"][0, 150:200, 150:200] = 1.0  # a light block inside the inner box
    batch = fr.FramePatches.collate_fn([item]).to("cpu")
    recipe = torch.randn(1, 10) * 2  # a shifted H′
    _, poses, support, valid, _ = m._live_operators(batch, recipe)
    box = fr.inner_box()
    mask = (valid[0, 0] > 0) & box
    live = valid_mask(poses[0].detach(), batch.poses[0][1], (fr.WINDOW, fr.WINDOW))
    assert torch.equal(valid[0, 0] > 0, live)  # support from the live H′ alone (no light term)
    assert not (mask & ~live).any() and not (mask & ~box).any()
    assert (mask & (batch.light[0, 0] > 0)).any()  # light inside the inner box is scored
    assert not (support[0] & (batch.light[0, 0] > 0)).any()  # light leaves the CG data term only


def test_masked_l1_pools_pixels_over_the_batch():
    x, t = torch.zeros(2, 3, 4, 4), torch.zeros(2, 3, 4, 4)
    x[0] += 1.0  # frame 0 off by 1 everywhere, frame 1 exact
    mask = torch.zeros(2, 1, 4, 4)
    mask[0, :, :1, :1] = 1  # 1 pixel of frame 0 ...
    mask[1] = 1  # ... vs all 16 of frame 1: the pooled mean weighs frame 0 by its 1 pixel
    assert float(masked_l1(x, t, mask)) == pytest.approx(1 / 17)


def test_predictor_cap_and_init_cell():
    p = ParamPredictor(recipe_dim=10, sigma_max=140, init=(25, 0.35))
    log_s, log_c = p(torch.rand(2, 9, 36, 64), torch.rand(2), torch.rand(2, 10))
    assert torch.allclose(log_s.exp(), torch.tensor(25.0)) and torch.allclose(
        log_c.exp(), torch.tensor(0.35)
    )
    ends = sigma_map(torch.tensor([1e3, -1e3]), 140).exp()
    assert torch.allclose(ends, torch.tensor([140.0, 10.0]))


class _Toy(L.LightningModule):
    def __init__(self, bad: set[int]) -> None:
        super().__init__()
        self.lin, self.bad, self.seen = nn.Linear(1, 1), bad, {}

    def training_step(self, batch, batch_idx):  # noqa: ANN001, ANN201
        self.seen[batch_idx] = (self.lin.weight.detach().clone(), self.state_opt())
        loss = (self.lin(batch[0]) - 1).square().mean()
        return None if batch_idx in self.bad else loss

    def state_opt(self) -> float:
        st = self.trainer.optimizers[0].state.get(self.lin.weight, {})
        return float(st["step"]) if "step" in st else 0.0

    def configure_optimizers(self):  # noqa: ANN201
        return torch.optim.AdamW(self.parameters(), lr=0.1)


def test_a_skipped_step_changes_no_parameter_or_optimizer_state():
    """Returning None from training_step (the non-finite skip) runs no backward and no optimizer
    step: the weights and AdamW's step count after the skipped batch equal those before it."""
    data = torch.utils.data.DataLoader(torch.utils.data.TensorDataset(torch.ones(6, 1)))
    toy = _Toy(bad={2})
    L.Trainer(max_epochs=1, logger=False, enable_checkpointing=False, enable_progress_bar=False,
              enable_model_summary=False).fit(toy, data)  # fmt: skip
    w2, s2 = toy.seen[2]
    w3, s3 = toy.seen[3]
    assert torch.equal(w2, w3) and s2 == s3
    w1, s1 = toy.seen[1]
    assert not torch.equal(w1, w2) and s2 == s1 + 1


def _skipper(tmp_path: Path, step: int, accumulate: int = 1):
    from test_training_chain_module import config

    from gyrorestore.training.lightning_modules.chain_module import ChainLightningModule

    m = ChainLightningModule(config("full_joint", ("drunet",)))
    m._trainer = SimpleNamespace(global_step=step, current_epoch=0, default_root_dir=str(tmp_path),
                                 accumulate_grad_batches=accumulate,
                                 sanity_checking=False)  # fmt: skip
    m.log = lambda *a, **k: None
    m._step = lambda batch, stage: (torch.tensor(float("nan")), {})
    return m


def test_nonfinite_skip_rules(tmp_path):
    from gyrorestore.training.lightning_modules.chain_module import NonFiniteError

    batch = SimpleNamespace(case=torch.tensor([4577]), draw=torch.tensor([0]),
                            box=torch.tensor([[1, 2]]), __len__=lambda: 1)  # fmt: skip
    batch = type("B", (), {"case": batch.case, "draw": batch.draw, "box": batch.box,
                           "__len__": lambda self: 1})()  # fmt: skip
    with pytest.raises(NonFiniteError, match="step 10"):  # within the first 50 steps
        _skipper(tmp_path, 10).training_step(batch, 0)
    m = _skipper(tmp_path, 100)
    assert m.training_step(batch, 0) is None and m.training_step(batch, 1) is None
    with pytest.raises(NonFiniteError, match="3 in a row"):
        m.training_step(batch, 2)
    flags = [json.loads(x) for x in (tmp_path / "flags.jsonl").read_text().splitlines()]
    assert flags[-1]["samples"] == [[4577, 0, [1, 2]]]
    with pytest.raises(NonFiniteError, match="accumulation"):
        _skipper(tmp_path, 100, accumulate=2).training_step(batch, 0)
    m = _skipper(tmp_path, 100)
    m.training_step(batch, 0)
    m.train_steps = 50  # 1 of 50 > 1 %
    with pytest.raises(NonFiniteError, match="1/50"):
        m._log_metrics = m._check_empty_support = m._report = lambda *_: None
        m.on_train_epoch_end()


def _shifts(shifts, size=16):
    from gyrorestore.operator import MotionBlur

    h = torch.eye(3, dtype=torch.float64).repeat(len(shifts), 1, 1)
    for i, (dx, dy) in enumerate(shifts):
        h[i, 0, 2], h[i, 1, 2] = dx, dy
    w = torch.full((len(shifts),), 1 / len(shifts), dtype=torch.float64)
    return MotionBlur(h, w, (size, size))


def test_normal_diagonal_is_exact_for_non_overlapping_poses():
    from gyrorestore.chain import normal_diagonal

    op = _shifts([(0, 0), (2, 0), (4, 1)])
    support = op.mask.clone()
    support[3:5, 3:9] = False  # a hole in M
    n = 16 * 16
    dense = torch.stack([op.forward(e.view(1, 16, 16))[0].flatten() for e in torch.eye(n,
                         dtype=torch.float64)], 1)  # fmt: skip
    m = support.flatten().to(dense)
    exact = (dense.square() * m[:, None]).sum(0).view(16, 16)
    own = (dense.diagonal() * m).view(16, 16)  # diag(HᵀM)
    d, a = normal_diagonal(op, support)
    assert torch.allclose(d, exact) and torch.allclose(a, own)
    overlap = _shifts([(0, 0), (0.5, 0), (0.5, 0.25)])  # poses sharing pixels: the cross terms
    dense = torch.stack([overlap.forward(e.view(1, 16, 16))[0].flatten() for e in torch.eye(n,
                         dtype=torch.float64)], 1)  # fmt: skip
    m = overlap.mask.flatten().to(dense)
    d, a = normal_diagonal(overlap, overlap.mask)
    assert torch.allclose(d.flatten(), (dense.square() * m[:, None]).sum(0))
    assert torch.allclose(a.flatten(), dense.diagonal() * m)


def test_noise_map_is_one_for_uniform_blur_and_follows_blur_length():
    from gyrorestore.chain import noise_factor

    c, rho = torch.tensor(0.35), torch.tensor(0.05)
    op = _shifts([(0, 0)], size=32)  # identity: d uniform on the support
    full = torch.ones(32, 32, dtype=torch.bool)
    assert torch.allclose(noise_factor(op, full, c, rho), torch.ones(32, 32, dtype=torch.float64))
    # a rotation about the left edge: blur length grows to the right
    from gyrorestore.operator import MotionBlur

    poses = []
    for a in torch.linspace(-0.04, 0.04, 9, dtype=torch.float64):
        h = torch.eye(3, dtype=torch.float64)
        h[:2, :2] = torch.tensor([[a.cos(), -a.sin()], [a.sin(), a.cos()]])
        h[1, 2] = 16 - 16 * a.cos()  # pivot at (0, 16)
        h[0, 2] = 16 * a.sin()
        poses.append(h)
    rot = MotionBlur(torch.stack(poses), torch.full((9,), 1 / 9, dtype=torch.float64), (32, 32))
    f = noise_factor(rot, rot.mask, c, rho)
    left, right = f[8:24, 2:8][rot.mask[8:24, 2:8]], f[8:24, 22:28][rot.mask[8:24, 22:28]]
    assert right.mean() > left.mean()  # longer trails → more noise in the solve → larger σ_u


def test_no_table_config_fails_closed_on_a_table_batch():
    from types import SimpleNamespace as NS

    from gyrorestore.training.losses.chain import ChainLoss

    loss = ChainLoss({"image_l1": 1.0, "recipe_mse": 0.0, "table_l1": 0.0}, tables=False)
    out = {"params_h": (torch.zeros(1), torch.zeros(1)), "x_hat": torch.zeros(1, 3, 4, 4)}
    clean = NS(sharp=torch.zeros(1, 3, 4, 4), table_l1=None, recipe=None)
    assert set(loss(out, clean)) == {"image_l1"}  # no table term built
    with pytest.raises(ValueError, match="no table term"):
        loss(out, NS(sharp=clean.sharp, table_l1=torch.zeros(1, 9, 7), recipe=None))


def test_per_frame_sampler_visits_every_frame_exactly_twice_per_epoch():
    s = fr.PatchSampler(5, 2, 5, seed=3, per_frame=2)
    s.set_epoch(1)
    batches = list(s)
    frames = sorted(f for b in batches for f, _ in b)
    assert frames == sorted(list(range(5)) * 2) and len(batches) == 5
    assert len({seed for b in batches for _, seed in b}) == 10  # fresh window seeds
    s.set_epoch(2)
    assert list(s) != batches
    with pytest.raises(ValueError, match="frames"):
        fr.PatchSampler(5, 2, 4, per_frame=2)


def boxes(batch):
    return [item["box"].tolist() for item in batch]


@needs_data
def test_loader_workers_draw_the_same_windows_as_the_main_process(frames):
    """e2e:fast loads with FAST_WORKERS workers: the seeded windows must not depend on it."""
    from torch.utils.data import DataLoader

    def run(workers):
        sampler = fr.PatchSampler(1, 1, 2, seed=5, per_frame=2)
        sampler.set_epoch(0)
        return list(DataLoader(frames, batch_sampler=sampler, collate_fn=boxes,
                               num_workers=workers))  # fmt: skip

    assert run(0) == run(2)


@needs_data
def test_a_partial_pass_before_training_leaves_the_epoch_whole(frames):
    """Lightning opens the epoch's iterator, then AuxWeightCalibration reads a few batches from the
    loader; with persistent workers both share one iterator and the epoch lost batches (1 Nov)."""
    from gyrorestore.training.dataloaders import build_dataloaders

    sampler = {"cls": "gyrorestore.training.datasets.frames:PatchSampler", "batch": 1, "steps": 4,
               "per_frame": 4}  # fmt: skip
    data = {"num_workers": 2, "train": {"batch_sampler": sampler}}
    loader = build_dataloaders({"train": frames}, data, seed=0)["train"]
    epoch = iter(loader)
    next(iter(loader))
    assert len(list(epoch)) == 4
