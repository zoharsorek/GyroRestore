import json
import sys
from argparse import Namespace
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).parents[1] / "examples"))
sys.path.insert(0, str(Path(__file__).parent))
import r27_refiner as r27  # noqa: E402
import s31_chain  # noqa: E402
from test_s30_table import _toy  # noqa: E402

from gyrorestore.predictor import ParamPredictor  # noqa: E402
from gyrorestore.recipe_head import RecipeHead  # noqa: E402


def test_blocks_off_is_the_1_step_early_stop_bit_for_bit():
    y, op, support, dru = _toy(3)
    light = ~support & op.mask.numpy()
    out, info = s31_chain.chain(y, light, lambda corr: op, torch.zeros(3, 64), dru)
    want, _, _, _ = r27.e1_solve(y, op, op.mask.numpy() & ~light, dru)
    assert torch.equal(out["e1"], want) and torch.equal(out["predictor"], want)
    assert info["corr"] is None and (info["sigma255"], info["c"]) == (49, 1.0)


def test_zero_init_blocks_start_at_the_1_step_early_stop():
    y, op, support, dru = _toy(4)
    light = ~support & op.mask.numpy()
    seen = []

    def build(corr):
        seen.append(corr)
        return op

    torch.manual_seed(0)
    refiner = r27.Refiner1().eval()
    out, info = s31_chain.chain(y, light, build, torch.randn(3, 64), dru, RecipeHead().eval(),
                                ParamPredictor().eval(), refiner=refiner)  # fmt: skip
    assert seen[0] is None and all(abs(v) < 1e-12 for v in seen[1]["bias"])
    assert abs(info["sigma255"] - 49) < 1e-4 and abs(info["c"] - 1) < 1e-6
    torch.testing.assert_close(out["predictor"], out["e1"], atol=1e-5, rtol=0)
    assert torch.equal(out["full"], out["predictor"])  # zero-init refiner adds exactly 0


_DATA = pytest.mark.skipif(not (r27.ROOT / "train").exists(), reason="needs the S train data (SSD)")


@pytest.fixture(scope="module")
def chain_shard(tmp_path_factory):
    """One train case, draw 0, dr forced 0: the chain record (no models, fixed (49, 1)) and the e1
    record, written as a train and a held shard."""
    from head_cache import write
    from s_fair_eval import stream

    from gyrorestore import perturb, rsblur

    case = r27.committed_ids("train")[0]
    starts, st = stream(r27.ROOT)
    mats, dev = rsblur.matrices(), torch.device("cpu")
    dru = r27.load_drunet(r27.DRUNET, expected_sha256=r27.COLOR_CHECKPOINT_SHA256, channels=3,
                          device=dev)  # fmt: skip
    keep = perturb.draw_dr
    perturb.draw_dr = lambda rng: (0.0, 0.0, 0.0)
    try:
        got = s31_chain.make_sample_chain(case, 0, dru, starts, st, mats, dev)
    finally:
        perturb.draw_dr = keep
    want = r27.make_sample_e1(case, 0, dru, starts, st, mats, dev)
    folder = tmp_path_factory.mktemp("chain")
    write([got], folder / "train_000.pt")
    write([got], folder / "held_000.pt")
    return got, want, folder


@pytest.mark.slow  # the chain_shard fixture solves real frames: ~3.5 min on CPU
@_DATA
def test_chain_sample_with_blocks_off_is_the_e1_sample(chain_shard):
    got, want, _ = chain_shard
    for k in ("s1", "z1", "r1", "y", "light", "valid", "sharp"):
        assert torch.equal(got[k], want[k]), k
    for k in ("sigma_u", "base_psnr", "clean", "perturbation", "case", "draw"):
        assert got[k] == want[k], k
    assert (got["sigma255"], got["c"], got["corr"]) == (49, 1.0, None)


@pytest.mark.slow  # shares the chain_shard fixture
@_DATA
def test_refiner_trains_and_gates_on_chain_shards(chain_shard, tmp_path):
    _, _, folder = chain_shard
    out = tmp_path / "ref"
    args = Namespace(data=folder, steps=1, out=out, log_every=1, base="e1", arm="refiner",
                     device="cpu")  # fmt: skip
    r27.train_e1(args)
    rec = r27.gate(Namespace(data=folder, ckpt=out / "last.pt", record=tmp_path / "g.json",
                             device="cpu"))  # fmt: skip
    assert rec["n"] == 1 and json.loads((tmp_path / "g.json").read_text())["n"] == 1


def test_chain_sample_ids_are_committed_and_disjoint_from_selection_and_gate_frames():
    import s32_chain_ids

    record = json.loads(s32_chain_ids.OUT.read_text())
    assert record["ids"] == s32_chain_ids.lists()
    assert record["draws_note"] == s32_chain_ids.draws_note(r27.DRAWS)
    assert record["sha256"] == s32_chain_ids.sha(record["ids"], record["draws_note"])
    used = [i for split in ("train", "val", "held") for i in record["ids"][split]]
    assert len(used) == len(set(used)) == 210  # no frame in two splits
    assert not set(used) & s32_chain_ids.banned()  # val, P2 fit, P2 held
    assert s31_chain.chain_ids("val") == record["ids"]["val"]


def test_recipe_conditioned_predictor_reads_the_h_maps_and_recipe_outputs(monkeypatch):
    """019 §32 fully joint (user choice (a)): at eval a predictor with a recipe input gets the maps
    on H and RecipeNet's raw outputs, as in training; a default predictor keeps the H′ maps."""
    from types import SimpleNamespace

    import s31_chain

    from gyrorestore.predictor import ParamPredictor

    maps = {None: torch.full((1, 9, 4, 4), 1.0)}
    calls = []

    def frame(y, light, op, dru):
        key = None if op is None else "hp"
        m = maps.get(key, torch.full((1, 9, 4, 4), 2.0))
        f = SimpleNamespace(op=SimpleNamespace(mask=torch.ones(4, 4, dtype=torch.bool)),
                            support=None)  # fmt: skip
        return f, torch.zeros(3, 4, 4), m, torch.tensor([0.02 if key is None else 0.03])

    monkeypatch.setattr(s31_chain, "frame", frame)
    monkeypatch.setattr(s31_chain.r27, "e1_solve", lambda *a, **k: (a[0], 0, a[0], 1.0))
    monkeypatch.setattr(s31_chain.r27, "scalar_sigma_u", lambda *a: 1.0)
    monkeypatch.setattr(s31_chain, "to_correction", lambda raw: "corr")
    recipe = lambda m, s, g: torch.arange(10.0)[None]  # noqa: E731

    class Spy(ParamPredictor):
        def forward(self, inputs, sigma, recipe=None):
            calls.append((float(inputs.mean()), float(sigma), recipe))
            return torch.zeros(1), torch.zeros(1)

    build = lambda corr: None if corr is None else "H′"  # noqa: E731
    y, light = torch.zeros(3, 4, 4), torch.zeros(4, 4, dtype=torch.bool).numpy()
    s31_chain.chain(y, light, build, torch.zeros(3, 64), None, recipe, Spy(recipe_dim=10))
    s31_chain.chain(y, light, build, torch.zeros(3, 64), None, recipe, Spy())
    (m1, s1, r1), (m2, s2, r2) = calls
    assert (m1, s1) == (1.0, pytest.approx(0.02)) and torch.equal(r1, torch.arange(10.0)[None])
    assert (m2, s2, r2) == (2.0, pytest.approx(0.03), None)
    with pytest.raises(ValueError, match="needs RecipeNet"):
        s31_chain.chain(y, light, build, torch.zeros(3, 64), None, None, Spy(recipe_dim=10))


def test_predictor_from_state_rebuilds_either_kind():
    from gyrorestore.predictor import ParamPredictor

    for dim in (0, 10):
        state = ParamPredictor(recipe_dim=dim).state_dict()
        loaded = ParamPredictor.from_state(state)
        assert (loaded.recipe is None) == (dim == 0)
        assert all(torch.equal(v, loaded.state_dict()[k]) for k, v in state.items())
