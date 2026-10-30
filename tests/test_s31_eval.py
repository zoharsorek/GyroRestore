import json
import os
import sys
from argparse import Namespace
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).parents[1] / "examples"))
import s31_eval as ev  # noqa: E402

SLOW = os.environ.get("S31_SLOW") == "1"


def _rows(path, frames, arms, gain):
    path.parent.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)
    with path.open("w") as f:
        for i in range(frames):
            base = 30 + rng.normal()
            for arm in arms:
                row = {"frame": str(i), "arm": arm, "psnr_db": base + gain.get(arm, 0.0),
                       "grad_energy": 1.0 + gain.get(arm, 0.0)}  # fmt: skip
                if arm in ev.CHAIN:
                    row |= {"sigma255": 255.0 if i == 3 else 40.0, "c": 0.02 if i < 2 else 0.5}
                f.write(json.dumps(row) + "\n")


def test_gates_no_harm_and_flags(tmp_path):
    arms = ("e1", "recipe", "predictor", "full", "refit", "smooth")
    for ds in ("s50", "v1"):
        _rows(tmp_path / ds / "rows.jsonl", 20, arms, {"full": 0.3, "smooth": -0.5})
    rec_path = tmp_path / "gates.json"
    ev.gates(Namespace(out=tmp_path, record=rec_path))
    rec = json.loads(rec_path.read_text())
    assert rec["gate2_no_harm"] and rec["s50"]["chain_arm"] == "full"
    assert abs(rec["s50"]["full_minus_e1"]["mean_db"] - 0.3) < 1e-9
    assert rec["v1"]["smooth_minus_e1"]["ci95"][1] < 0
    f = rec["s50"]["flags"]
    assert f["max_sigma_frame"] == "3" and f["share_c_below_0.05"] == 0.1
    assert f["clamp_share"]["sigma_high"] == 0.05 and f["clamp_share"]["c_low"] == 0.1
    assert abs(f["grad_energy_ratio_vs_e1_mean"] - 1.3) < 1e-9


def test_gates_harm_fails(tmp_path):
    for ds in ("s50", "v1"):
        _rows(tmp_path / ds / "rows.jsonl", 20, ("e1", "predictor"), {"predictor": -0.2})
    ev.gates(Namespace(out=tmp_path, record=tmp_path / "g.json"))
    rec = json.loads((tmp_path / "g.json").read_text())
    assert rec["s50"]["chain_arm"] == "predictor" and not rec["gate2_no_harm"]


def test_gallery_blind_key_and_unblinded_split(tmp_path, monkeypatch):
    crops = tmp_path / "crops.json"
    crops.write_text(
        json.dumps({"size": 8, "yx": {"002": {"random": [0, 0]}, "005": {"r": [4, 4]}}})
    )
    monkeypatch.setattr(ev, "CROPS", crops)
    gal, runs = tmp_path / "gal", tmp_path / "out" / "r20"
    gal.mkdir()
    runs.mkdir(parents=True)
    img = Image.new("RGB", (16, 16))
    for s in ("002", "005"):
        img.save(gal / f"{s}_blurry.png")
        img.save(gal / f"{s}_b6.png")
        for a in (*ev.BLIND, "recipe", "predictor"):
            img.save(runs / f"{s}_{a}.png")
    with (runs / "rows.jsonl").open("w") as f:
        for s, sig in (("002", 30.0), ("005", 200.0)):
            f.write(json.dumps({"frame": s, "arm": "e1", "sigma255": sig, "c": 0.5}) + "\n")
    ev.gallery(Namespace(out=tmp_path / "out", gallery=gal, chain_arm="full"))
    key = json.loads((runs / "blind_key_s31.json").read_text())
    assert set(key) == {"002", "005"} and all(
        sorted(v.values()) == sorted(ev.BLIND) for v in key.values()
    )
    items = json.loads((tmp_path / "out/gallery_site/items.json").read_text())
    assert [i["max_sigma_scene"] for i in items] == [False, True]
    assert all("full" not in json.dumps(i) for i in items)  # the blind page never names an arm
    later = json.loads((tmp_path / "out/gallery_unblinded/items.json").read_text())
    assert later[0]["panels"] == ["blurry", "e1", "recipe", "predictor", "full"]


@pytest.mark.skipif(not SLOW, reason="S31_SLOW=1: one real frame per dataset on CPU (minutes)")
@pytest.mark.parametrize("dataset", ["s50", "v1", "r20"])
def test_run_one_frame_zero_init(tmp_path, dataset):
    import torch
    from r27_refiner import Refiner1

    from gyrorestore.predictor import ParamPredictor
    from gyrorestore.recipe_head import RecipeHead

    torch.manual_seed(0)
    paths = {n: tmp_path / f"{n}.pt" for n in ("recipe", "predictor", "refiner")}
    torch.save(RecipeHead().state_dict(), paths["recipe"])
    torch.save(ParamPredictor().state_dict(), paths["predictor"])
    torch.save({"state": Refiner1().state_dict()}, paths["refiner"])
    (tmp_path / "refit.json").write_text('{"sigma_star_255": 70.0, "c": 0.35}')
    args = Namespace(dataset=dataset, out=tmp_path / "o", recipe=str(paths["recipe"]),
                     predictor=str(paths["predictor"]), refiner=str(paths["refiner"]),
                     refit=str(tmp_path / "refit.json"), fixed="49,1", device="cpu", limit=1,
                     root=ev.V1_ROOT)  # fmt: skip
    ev.run(args)
    rows = [
        json.loads(x) for x in (tmp_path / "o" / dataset / "rows.jsonl").read_text().splitlines()
    ]
    t = {r["arm"]: r for r in rows}
    assert set(t) == {"e1", "recipe", "predictor", "full", "refit", "smooth"}
    key = "psnr_db" if dataset != "r20" else "grad_energy"
    assert abs(t["full"][key] - t["e1"][key]) <= 1e-3 * max(
        1.0, abs(t["e1"][key])
    )  # zero-init ≈ e1


@pytest.mark.skipif(not Path("/Volumes/PortableSSD/Zohar Research/benchmarks").exists(),
                    reason="needs the R20 data (SSD)")  # fmt: skip
def test_r20_zero_correction_raw_stream_matches_the_frozen_operator():
    from r_factorial import AXES
    from r_gyroblur_real import load
    from r_gyroblur_real import operator as own_operator
    from r_t1 import PREP

    from gyrorestore import perturb

    meta, _ = load(PREP, "002", torch.device("cpu"))
    from r_eval import SHAPE

    want = own_operator(meta, AXES, SHAPE, "cpu")[0]
    got = ev.raw_corrected("002", meta, perturb.no_correction(), torch.device("cpu"))
    torch.testing.assert_close(got.homographies, want.homographies, atol=1e-5, rtol=0)
    torch.testing.assert_close(got.weights, want.weights, atol=1e-6, rtol=0)
    big = perturb.no_correction() | {"t_d": 0.02}  # past B6's 11 samples: must still build
    assert ev.raw_corrected("002", meta, big, torch.device("cpu")).homographies.shape[0] > 0


def test_phase_shift_and_display_alignment():
    rng = np.random.default_rng(0)
    base = Image.fromarray((rng.random((64, 80, 3)) * 255).astype(np.uint8))
    moved = Image.fromarray(np.roll(np.asarray(base), (3, -5), (0, 1)))
    assert ev.phase_shift(moved, base) == (3, -5)
    shown, rec = ev.align(moved, base, 2)
    assert rec == {"dy": 3, "dx": -5, "applied": True} and ev.phase_shift(shown, base) == (0, 0)
    same, rec = ev.align(base, base, 2)
    assert same is base and not rec["applied"]


@pytest.mark.skipif(not Path("/Volumes/PortableSSD/Zohar Research/benchmarks").exists(),
                    reason="needs the R20 data (SSD)")  # fmt: skip
def test_corrected_r20_operator_keeps_the_reference_pose():
    """Auditor (28 Oct): H′ must not move the latent's reference pose (blinding, crops)."""
    from r_factorial import AXES
    from r_gyroblur_real import load
    from r_gyroblur_real import operator as own_operator
    from r_t1 import PREP

    from gyrorestore import perturb

    meta, _ = load(PREP, "002", torch.device("cpu"))
    base = own_operator(meta, AXES, ev_shape(), "cpu")[0]
    move = {"t_d": 0.010, "bias": (0.01, -0.01, 0.005), "dr": (0.008, 0.0, -0.008)}
    move["pivot"] = (40.0, -30.0)
    corr = perturb.no_correction() | move
    hp = ev.raw_corrected("002", meta, corr, torch.device("cpu"))
    for op in (base, hp):
        dev = [float((h / h[2, 2] - torch.eye(3)).abs().max()) for h in op.homographies]
        assert min(dev) < 1e-9 and dev.index(min(dev)) == len(dev) // 2  # identity at mid-exposure


def ev_shape():
    from r_eval import SHAPE

    return SHAPE


@pytest.mark.parametrize("dataset", ["s50", "v1"])
def test_eval_pairs_are_uint8_and_leave_the_rows_byte_identical(tmp_path, monkeypatch, dataset):
    """The clean/blurred/deblurred PNGs (each set's metric encoding) add files only: rows.jsonl
    is the same byte for byte with and without the PNG writes (auditor, 30 Oct)."""
    g = torch.Generator().manual_seed(0)
    h, w = 6, 8
    clean = (torch.rand(h, w, 3, generator=g) * 255).to(torch.uint8).numpy()
    pair = ev.s50_pair(clean) if dataset == "s50" else ev.v1_pair(clean)
    arms = {a: torch.rand(3, h, w, generator=g) for a in ("e1", "recipe", "predictor", "full")}
    y = torch.rand(3, h, w, generator=g)

    def frames(*_):
        op = Namespace(mask=torch.ones(h, w, dtype=torch.bool))
        score = lambda x: {"psnr_db": float(x.mean())}  # noqa: E731
        yield "f0", y, np.zeros((h, w), bool), lambda _: op, None, score, pair

    info = {"corr": None, "sigma255": 40.0, "c": 0.5, "sigma_n": 0.01}
    monkeypatch.setattr(ev, "frames", frames)
    monkeypatch.setattr(ev, "drunet_on", lambda _: None)
    monkeypatch.setattr(ev, "load_models", lambda *_: {k: None for k in
                        ("recipe", "predictor", "fixed", "refiner", "refit")})  # fmt: skip
    monkeypatch.setattr(ev.s31_chain, "chain", lambda *_: (dict(arms), info))
    monkeypatch.setattr(ev.gamma_wrap, "dpir", lambda *_, **__: (arms["e1"] * 0.5,))
    monkeypatch.setattr(ev.time, "perf_counter", lambda: 0.0)
    args = Namespace(dataset=dataset, limit=1, root=None, device="cpu")
    ev.run(Namespace(**vars(args), out=tmp_path / "with"))
    out = tmp_path / "with" / dataset
    for arm in (*arms, "smooth", "clean", "blurred"):
        png = np.asarray(Image.open(out / f"f0_{arm}.png"))
        assert png.dtype == np.uint8 and png.shape == (h, w, 3)
    assert (np.asarray(Image.open(out / "f0_clean.png")) == clean).all()
    assert (np.asarray(Image.open(out / "f0_full.png")) == pair(arms["full"])[1]).all()
    assert (np.asarray(Image.open(out / "f0_blurred.png")) == pair(y)[1]).all()

    class NoWrite:
        @staticmethod
        def fromarray(_):
            return Namespace(save=lambda _: None)

    monkeypatch.setattr(ev, "Image", NoWrite)
    ev.run(Namespace(**vars(args), out=tmp_path / "without"))
    rows = (tmp_path / "without" / dataset / "rows.jsonl").read_bytes()
    assert rows == (out / "rows.jsonl").read_bytes()
    assert not list((tmp_path / "without" / dataset).glob("*.png"))
