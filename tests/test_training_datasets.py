"""§32 data: ChainBatch/collate, the record readers, fold bands, legacy-order samplers, val split,
--crops records and H′ companions."""

from __future__ import annotations

import json
import sys
from dataclasses import asdict
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).parents[1] / "examples"))
import r27_refiner as r27  # noqa: E402
import s30_predictor as sp  # noqa: E402

from gyrorestore import perturb  # noqa: E402
from gyrorestore.drunet import sigma_u_from_quantiles  # noqa: E402
from gyrorestore.operator import MotionBlur  # noqa: E402
from gyrorestore.training.dataloaders import build_dataloaders  # noqa: E402
from gyrorestore.training.datasets.chain import (  # noqa: E402
    BANDS,
    ChainBatch,
    InputsShards,
    RandintBatchSampler,
    RefinerCrops,
    RefinerLegacySampler,
    TableShards,
    collate,
    on_side,
)

SSD = Path("/Volumes/PortableSSD/Zohar Research/benchmarks")
S = 32


def _record(case: int, k: float, crops: bool = True, table: bool = True) -> dict:
    g = torch.Generator().manual_seed(case)
    hom = torch.eye(3).repeat(3, 1, 1)
    hom[:, 0, 2] = torch.tensor([-1.0, 0.0, 1.0])
    r = {"case": case, "draw": 0, "k": k, "perturbation": asdict(perturb.Perturbation()),
         "inputs": torch.rand(9, 8, 8, generator=g).half(), "sigma_n": 0.01,
         "gyro": torch.rand(3, 64, generator=g), "box": (0, 0, S, S)}  # fmt: skip
    if table:
        r["table_l1"] = torch.rand(9, 7, generator=g)
    if crops:
        r |= {"y_crop": torch.rand(3, S, S, generator=g).half(),
              "sharp_crop": torch.randint(0, 256, (S, S, 3), generator=g, dtype=torch.uint8),
              "support_crop": torch.ones(S, S, dtype=torch.bool),
              "light_crop": torch.zeros(S, S, dtype=torch.bool), "crop_homographies": hom,
              "crop_weights": torch.full((3,), 1 / 3), "crop_shape": (S, S),
              "sigma_u_q": torch.linspace(1, 2, 256)}  # fmt: skip
    return r


def _shards(tmp_path: Path) -> Path:
    rows = [_record(c, k) for c, k in ((1, 0.05), (2, 0.7), (3, 1.4), (4, 0.9))]
    torch.save(rows[:2], tmp_path / "train_000.pt")
    torch.save(rows[2:], tmp_path / "train_001.pt")
    torch.save([_record(9, 0.3, crops=False, table=False)], tmp_path / "train_inputs_000.pt")
    hp = [{"case": r["case"], "draw": 0, "inputs_hp": r["inputs"].float() + 1, "sigma_n_hp": 0.02,
           "crop_homographies_hp": r["crop_homographies"], "crop_weights_hp": r["crop_weights"],
           "support_crop_hp": r["support_crop"], "sigma_u_q_hp": r["sigma_u_q"] * 2}
          for r in rows]  # fmt: skip
    torch.save(hp[:2], tmp_path / "train_000_hp.pt")
    torch.save(hp[2:], tmp_path / "train_001_hp.pt")
    return tmp_path


def test_table_shards_collate_and_device_move(tmp_path: Path):
    ds = TableShards(str(_shards(tmp_path)), "train", inputs="hp", image=True)
    assert len(ds) == 4 and [r["case"] for r in ds.rows] == [1, 2, 3, 4]
    b = collate([ds[0], ds[1]])
    assert b.inputs_h.shape == (2, 9, 8, 8) and torch.equal(b.inputs_hp, b.inputs_h + 1)
    assert b.recipe.shape == (2, 10) and b.table_l1.shape == (2, 9, 7) and len(b) == 2
    assert b.sharp.max() <= 1 and b.y.shape == (2, 3, S, S) and b.ops is None
    assert torch.equal(b.sigma_u_q, ds.hps[0]["sigma_u_q_hp"].expand(2, -1) * 1)  # H′ quantiles
    moved = b.to("cpu")
    assert len(moved.ops) == 2 and moved.valid.shape == (2, 1, S, S) and moved.valid.any()


def test_fold_sides_match_the_gate1_bands(tmp_path: Path):
    rows = [{"k": k} for k in (0.0, 0.1, 0.149, 0.15, 0.7, 1.25, 1.26, 1.5)]
    for fold in BANDS:
        for side, inside in (("outside", False), ("inside", True)):
            assert [r for r in rows if on_side(r["k"], fold, side)] == sp.in_band(
                rows, fold, inside
            )
    root = _shards(tmp_path)
    assert [r["case"] for r in TableShards(str(root), "train", "a").rows] == [2, 3, 4]
    assert [r["case"] for r in TableShards(str(root), "train", "b", "inside").rows] == [3]


def test_inputs_shards_mix_tables_and_inputs_only(tmp_path: Path):
    ds = InputsShards(str(_shards(tmp_path)), "train")
    assert [r["case"] for r in ds.rows] == [1, 2, 3, 4, 9]  # tables, then inputs-only, no _hp
    b = collate([ds[0], ds[4]])
    assert b.table_l1 is None and b.recipe.shape == (2, 10)
    with pytest.raises(ValueError, match="missing"):
        collate([{"y": torch.zeros(1)}, {"z1": torch.zeros(1)}])


def test_randint_sampler_replays_the_old_trainers_stream():
    gen = torch.Generator().manual_seed(0)
    old = [torch.randint(7, (min(4, 7),), generator=gen).tolist() for _ in range(5)]
    assert list(RandintBatchSampler(7, 4, 5)) == old
    s = RandintBatchSampler(7, 4, 2)
    assert list(s) + list(s) == old[:4]  # epochs continue one stream


def test_refiner_sampler_replays_crops_e1(monkeypatch: pytest.MonkeyPatch):
    rows = [{"s1": torch.zeros(3, 300, 400)} for _ in range(5)]

    def capture(rows: list, idx: list, window: list, device: str) -> list:
        return list(zip(idx, window, strict=True))

    monkeypatch.setattr(r27, "batch_e1", capture)
    gen = torch.Generator().manual_seed(0)
    old = [[(i, r, c) for i, (r, c, _) in r27.crops_e1(rows, gen, "cpu")] for _ in range(3)]
    new = list(RefinerLegacySampler(5, r27.BATCH, 3, 300, 400, r27.CROP))
    assert new == old


def test_refiner_crops_and_declared_batch_sampler(tmp_path: Path):
    g = torch.Generator().manual_seed(0)
    row = {k: torch.rand(3, 40, 50, generator=g) for k in ("s1", "z1", "r1")}
    sharp = torch.randint(0, 256, (40, 50, 3), generator=g, dtype=torch.uint8)
    row |= {"light": torch.zeros(40, 50), "valid": torch.ones(40, 50), "sharp": sharp}
    torch.save([row, row], tmp_path / "train_000.pt")
    ds = RefinerCrops(str(tmp_path), "train", crop=16)
    item = ds[(1, 3, 5)]
    assert torch.equal(item["z1"], row["z1"][:, 3:19, 5:21]) and item["light"].shape == (1, 16, 16)
    sampler = {
        "cls": "gyrorestore.training.datasets.chain:RefinerLegacySampler",
        "batch": 2,
        "steps": 3,
        "height": 40,
        "width": 50,
        "crop": 16,
    }
    spec = {"batch_sampler": sampler}
    loader = build_dataloaders({"train": ds}, {"train": spec}, seed=0)["train"]
    batches = list(loader)
    assert len(batches) == 3 and isinstance(batches[0], ChainBatch)
    assert batches[0].z1.shape == (2, 3, 16, 16)


@pytest.mark.skipif(not SSD.exists(), reason="needs the S train data (SSD)")
def test_val_split_is_committed_disjoint_and_reproducible():
    import s30_table as tab
    import s32_val_split

    record = json.loads(s32_val_split.OUT.read_text())
    assert s32_val_split.make() == record
    val, train = tab.table_ids("val"), tab.table_ids("train")
    assert val == record["val_ids"] and not set(val) & set(train)
    assert len(train) == record["n_train"] and len(train) + len(val) == len(tab.p2_ids("train"))


@pytest.mark.slow  # ~8 min on CPU
@pytest.mark.skipif(not SSD.exists(), reason="needs the S train data (SSD); slow on CPU")
def test_crops_record_and_identity_hprime_on_a_real_crop():
    import s30_table as tab
    import s32_hprime
    from s_fair_eval import stream
    from s_solver_check import ROOT

    from gyrorestore import rsblur

    device = torch.device("cpu")
    dru, (starts, st), mats = tab.drunet_on(device), stream(ROOT), rsblur.matrices()
    case = tab.table_ids("train")[0]
    rec = tab.make_sample(case, 0, dru, starts, st, mats, device, crops=True)
    yc, cop, cs, sc, *_ = tab.crop_case(case, 0, dru, starts, st, mats, device, box=rec["box"])
    b = collate([TableShards.__getitem__(_fake(rec), 0)]).to(device)
    assert torch.equal(b.ops[0].homographies, cop.homographies)
    assert torch.equal(b.ops[0].weights, cop.weights) and torch.equal(b.ops[0].mask, cop.mask)
    assert torch.equal(rec["y_crop"], yc.half()) and torch.equal(b.support[0], torch.from_numpy(cs))
    sigma_u = float(sigma_u_from_quantiles(rec["sigma_u_q"], torch.tensor(49 / 255)))
    assert abs(sigma_u / rec["sigma_u_e1"] - 1) < 1e-3
    hp = s32_hprime.hprime_record(rec, perturb.no_correction(), dru, (starts, st, mats), device)
    assert torch.equal(hp["inputs_hp"], rec["inputs"]) and hp["sigma_n_hp"] == rec["sigma_n"]
    assert torch.equal(hp["crop_homographies_hp"], rec["crop_homographies"])
    assert torch.equal(hp["sigma_u_q_hp"], rec["sigma_u_q"])


def _fake(rec: dict) -> TableShards:
    ds = TableShards.__new__(TableShards)
    ds.rows, ds.hps, ds.image, ds.geometry = [rec], None, True, None
    return ds


TIMING_CROPS = Path("/Volumes/PortableSSD/Zohar Research/benchmarks/s32-l4-timing/crops.pt")


def _cache_vs_stream(h: torch.Tensor, w: torch.Tensor, seed: int) -> None:
    from gyrorestore.training.datasets.chain import CROP_CACHE_ENTRIES

    g = torch.Generator().manual_seed(seed)
    x, y = (torch.rand(3, 384, 384, generator=g) for _ in range(2))
    cached = MotionBlur(h, w, (384, 384), cache_entries=CROP_CACHE_ENTRIES)
    streamed = MotionBlur(h, w, (384, 384), cache_entries=0)
    hx, hty = cached.forward(x), cached.adjoint(y)
    assert cached._cache is not None and streamed._cache is None
    for a, b in ((hx, streamed.forward(x)), (hty, streamed.adjoint(y))):
        assert ((a - b).abs().max() / b.abs().max()).item() <= 1e-5
    lhs, rhs = (hx.double() * y).sum(), (x.double() * hty).sum()
    assert (abs(lhs - rhs) / abs(lhs)).item() <= 1e-5  # adjoint identity
    cached.drop_cache()
    assert cached._cache is None and torch.equal(cached.forward(x), hx)  # rebuilt identically
    # the deterministic gather adjoint (training crop operators, 019 §32 item 1)
    gather = MotionBlur(h, w, (384, 384), cache_entries=CROP_CACHE_ENTRIES, gather_adjoint=True)
    hty_g = gather.adjoint(y)
    assert ((hty_g - hty).abs().max() / hty.abs().max()).item() <= 1e-5
    lhs, rhs = (gather.forward(x).double() * y).sum(), (x.double() * hty_g).sum()
    assert (abs(lhs - rhs) / abs(lhs)).item() <= 1e-5
    gather.drop_cache()
    assert gather._transpose is None and torch.equal(
        gather.adjoint(y), hty_g
    )  # rebuilt identically


@pytest.mark.slow  # ~20 s
@pytest.mark.skipif(not TIMING_CROPS.exists(), reason="needs the §32 timing crops (SSD)")
def test_crop_cache_equals_streaming_on_the_timing_crops():
    """Auditor (019 §32 operator): cached vs streamed forward/adjoint ≤ 1e-5 relative, adjoint
    identity ≤ 1e-5, the gather adjoint ≡ the scatter adjoint ≤ 1e-5, on the tail (P 195), p95
    (P 87) and median (P 37) crops."""
    items = torch.load(TIMING_CROPS, weights_only=False)["items"]
    for i, band in enumerate(("median", "p95", "tail")):
        _cache_vs_stream(*items[band]["poses"], seed=i)


@pytest.mark.slow  # 20 real crops: ~1.5 min
@pytest.mark.skipif(not r27.ROOT.exists(), reason="needs the S train data (SSD)")
def test_crop_cache_equals_streaming_on_20_random_train_crops():
    import random

    import s30_table as tab

    starts, st = tab.stream(tab.ROOT)
    ids = random.Random("s32-cache").sample(tab.table_ids("train"), 40)
    done = 0
    for case in ids:
        k, p, rng = tab.draw_of(case, 0)
        got = tab.crop_of(r27.operator(case, p, starts, st, 0, torch.device("cpu")), rng)
        if got is None:
            continue
        _cache_vs_stream(got[2].homographies, got[2].weights, seed=case)
        done += 1
        if done == 20:
            break
    assert done == 20


@pytest.mark.skipif(not TIMING_CROPS.exists(), reason="needs the §32 timing crops (SSD)")
def test_chainbatch_valid_mask_is_the_operator_mask():
    """019 §32 item 6: ChainBatch.to builds the mask with valid_mask, bit for bit the default."""
    from gyrorestore.training.datasets.chain import ChainBatch

    items = torch.load(TIMING_CROPS, weights_only=False)["items"]
    poses = [items[b]["poses"] for b in ("median", "p95", "tail")]
    ops = ChainBatch(poses=poses, support=torch.ones(3, 384, 384, dtype=torch.bool)).to("cpu").ops
    for op, (h, w) in zip(ops, poses, strict=True):
        assert torch.equal(op.mask, MotionBlur(h, w, (384, 384)).mask)


def test_gate_paths_never_get_the_crop_cache_limit():
    """Auditor: the pinned gate/eval closures never build crop operators with CROP_CACHE_ENTRIES
    (they keep their own, pinned, cache settings), so the gates stay ≡ the pinned scripts."""
    root = Path(__file__).parents[1]
    pins = json.loads((root / "src/gyrorestore/training/evaluation/pins.json").read_text())
    files = {f for closure in pins["closures"].values() for f in closure}
    assert files and "src/gyrorestore/training/datasets/chain.py" not in files
    assert not [f for f in files if "CROP_CACHE_ENTRIES" in (root / f).read_text()]


def test_crop_operators_use_the_gather_adjoint_and_it_runs_under_strict_determinism():
    from gyrorestore.training.datasets.chain import ChainBatch

    poses = [(torch.eye(3).repeat(3, 1, 1), torch.full((3,), 1 / 3))]
    poses[0][0][:, 0, 2] = torch.tensor([-1.5, 0.0, 1.5])
    op = ChainBatch(poses=poses, support=torch.ones(1, 24, 24, dtype=torch.bool)).to("cpu").ops[0]
    assert op.gather_adjoint
    previous = torch.are_deterministic_algorithms_enabled()
    torch.use_deterministic_algorithms(True, warn_only=False)
    try:
        op.adjoint(torch.rand(3, 24, 24))  # must not hit a nondeterministic op
    finally:
        torch.use_deterministic_algorithms(previous)
