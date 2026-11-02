"""019 §32 chain records: typed batches, readers for the Phase A shards, legacy-order samplers.

Readers only: the records are produced by examples/s30_table.py (tables, inputs-only, --crops),
examples/s32_hprime.py (the frozen RecipeNet's H′ companions) and examples/r27_refiner.py samples
(the refiner's cached chain outputs).
"""

from __future__ import annotations

from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass, fields, replace
from pathlib import Path
from typing import Any

import torch
from torch import Tensor
from torch.utils.data import Dataset, Sampler

from gyrorestore.operator import MotionBlur, valid_mask
from gyrorestore.recipe_head import labels

# gate-1 k bands (examples/s30_predictor.BANDS): a fold trains outside its band, tests in it
BANDS: dict[str, Callable[[float], bool]] = {
    "a": lambda k: k < 0.15,
    "b": lambda k: k > 1.25,
    "none": lambda k: False,
}
MIXED_OK = ("table_l1",)  # inputs-only and table records share RecipeNet batches
# Crop operators cache their stencils up to P ≈ 254 poses at 384² (≈ 1.8 GB): the per-pose
# streaming path recomputes every stencil on every call, 5-6× slower at P 87-195 and 30 % GPU
# utilisation on the L4 (019 §32 timing). chain.ChainModel drops each cache after use.
CROP_CACHE_ENTRIES = 150_000_000


@dataclass
class ChainBatch:
    """One batch of §32 records; a field a dataset does not provide is None.

    inputs_h / inputs_hp: ×4 maps on H / on H′ (B×9×h×w); sigma_n / sigma_n_hp: blind noise σ;
    gyro: B×3×64; recipe: B×10 SD-normalised labels; table_l1: B×9×7; k, case, draw: B;
    y, sharp: B×3×S×S linear [0, 1]; support: B×S×S bool; light, valid: B×1×S×S float;
    poses: per-sample (homographies, weights) of the crop operator; ops: MotionBlur per sample
    (built by .to); sigma_u_q: B×Q quantiles of the σ_u factor; s1, z1, r1: refiner cache.
    """

    inputs_h: Tensor | None = None
    inputs_hp: Tensor | None = None
    sigma_n: Tensor | None = None
    sigma_n_hp: Tensor | None = None
    gyro: Tensor | None = None
    recipe: Tensor | None = None
    table_l1: Tensor | None = None
    k: Tensor | None = None
    case: Tensor | None = None
    draw: Tensor | None = None
    y: Tensor | None = None
    sharp: Tensor | None = None
    support: Tensor | None = None
    light: Tensor | None = None
    valid: Tensor | None = None
    poses: list[tuple[Tensor, Tensor]] | None = None
    geometry: list[Any] | None = None  # hprime.Geometry per sample (fully joint: live H′)
    ops: list[MotionBlur] | None = None
    sigma_u_q: Tensor | None = None
    s1: Tensor | None = None
    z1: Tensor | None = None
    r1: Tensor | None = None
    psf_mean: Tensor | None = None  # B: mean PSF length (px) over the window (val strata)
    box: Tensor | None = None  # B×2: the window's (top, left) in the frame (datasets.frames)
    tile_ok: Tensor | None = None  # B×S×S bool: GT-side tile mask (datasets.frames; loss only)
    field: Tensor | None = None  # B×16×S/2×S/2: GyroDeblurNet's B6-fair field (019 §33 arm B)
    alpha: Tensor | None = None  # B: curriculum strength of the input-gyro corruption (019 §33)

    def __len__(self) -> int:
        return next(len(v) for v in vars(self).values() if v is not None)

    def to(self, device: torch.device | str) -> ChainBatch:
        """Tensors to `device`; crop operators (and their valid masks) built there from poses.

        device: target device.
        Returns: a new batch.
        """
        moved = {f.name: getattr(self, f.name) for f in fields(self)}
        for name, value in moved.items():
            if isinstance(value, Tensor):
                moved[name] = value.to(device)
        if self.poses is not None:
            size = tuple(self.support.shape[-2:]) if self.support is not None else None
            ops = [
                MotionBlur(
                    h,
                    w,
                    size,
                    mask=valid_mask(h, w, size),
                    cache_entries=CROP_CACHE_ENTRIES,
                    gather_adjoint=True,
                )
                for h, w in ((h.to(device), w.to(device)) for h, w in self.poses)
            ]
            moved["ops"] = ops
            moved["valid"] = torch.stack([op.mask[None].float() for op in ops])
        return replace(self, **moved)


def collate(items: Sequence[dict[str, Any]]) -> ChainBatch:
    """Dataset items (dicts keyed by ChainBatch field names) → one ChainBatch.

    items: per-sample dicts.
    Returns: the batch; a key present in only some items is an error unless in MIXED_OK (→ None).
    """
    out: dict[str, Any] = {}
    for f in fields(ChainBatch):
        present = [f.name in it for it in items]
        if not any(present):
            continue
        if not all(present):
            if f.name in MIXED_OK:
                continue
            raise ValueError(f"field {f.name!r} missing from some items")
        values = [it[f.name] for it in items]
        out[f.name] = (
            values
            if f.name in ("poses", "geometry")
            else torch.stack([torch.as_tensor(v) for v in values])
        )
    return ChainBatch(**out)


def shard_paths(root: Path, split: str, tag: str = "") -> list[Path]:
    """Sorted `{split}{tag}_NNN.pt` shards (no _hp, _quant or other variants).

    root: shard directory.
    split: "train", "val" or "held".
    tag: "" (tables), "_inputs" or "_full".
    Returns: shard paths.
    """
    return sorted(Path(root).glob(f"{split}{tag}_[0-9][0-9][0-9].pt"))


def load_rows(paths: Sequence[Path]) -> list[dict[str, Any]]:
    """Every record of the shards, in order.

    paths: shard paths.
    Returns: records.
    """
    return [r for p in paths for r in torch.load(p, weights_only=False)]


def on_side(k: float, fold: str, side: str) -> bool:
    """Whether a record with error strength k belongs to this side of the fold's gate-1 band.

    k: the record's gyro-error strength.
    fold: "a", "b" or "none".
    side: "outside" (training side), "inside" (gate 1's band) or "all".
    Returns: membership.
    """
    if side == "all":
        return True
    return bool(BANDS[fold](k)) == (side == "inside")


def base_item(row: dict[str, Any]) -> dict[str, Any]:
    """The fields every Phase A record carries.

    row: a Phase A record.
    Returns: item dict.
    """
    item = {"inputs_h": torch.as_tensor(row["inputs"]).float(),
            "sigma_n": torch.tensor(float(row["sigma_n"])),
            "gyro": torch.as_tensor(row["gyro"]).float(), "recipe": labels(row["perturbation"]),
            "k": torch.tensor(float(row["k"])), "case": torch.tensor(int(row["case"])),
            "draw": torch.tensor(int(row["draw"]))}  # fmt: skip
    if "table_l1" in row:
        item["table_l1"] = torch.as_tensor(row["table_l1"]).float()
    return item


VAL_SPLIT = Path(__file__).parents[4] / "reports/s32/val_split.json"
GEOMETRY_TOL_PX = 5e-3  # torch H′ (exact centre shift) vs the stored numpy operator (auditor)


def build_geometry(rows: Sequence[dict[str, Any]], split: str, gyro_root: str) -> list[Any]:
    """Each record's hprime.Geometry; fails unless the split is train/val, the record ids sit on
    the right side of the committed val split, and the rebuilt uncorrected crop operator matches
    the stored one (sampled coordinates ≤ GEOMETRY_TOL_PX).

    rows: Phase A records with crops; split: "train" or "val"; gyro_root: GyroBlur-Synth dir.
    Returns: one Geometry per row.
    """
    import json

    from gyrorestore import hprime
    from gyrorestore.benchmark import K

    if split not in ("train", "val"):
        raise ValueError(f"fully joint geometry is for train/val records only, not {split!r}")
    val = set(json.loads(VAL_SPLIT.read_text())["val_ids"])
    wrong = [r["case"] for r in rows if (int(r["case"]) in val) != (split == "val")]
    if wrong:
        raise ValueError(f"{split} records outside the committed val split rule: {wrong[:5]}")
    starts, st = hprime.stream(gyro_root)
    out = []
    for r in rows:
        g = hprime.geometry(int(r["case"]), int(r["draw"]), r["perturbation"], r["box"],
                            len(r["crop_weights"]), starts, st, K)  # fmt: skip
        built = hprime.sampled(hprime.poses(g)[0])
        stored = hprime.sampled(torch.as_tensor(r["crop_homographies"]).double())
        gap = float((built - stored).abs().max())
        if gap > GEOMETRY_TOL_PX:
            raise ValueError(f"case {r['case']} draw {r['draw']}: rebuilt H off by {gap:.2e} px")
        out.append(g)
    return out


class TableShards(Dataset):
    """Phase A table records (one 384² crop each), optionally with crops and H′ companions."""

    collate_fn = staticmethod(collate)

    def __init__(self, root: str, split: str, fold: str = "none", side: str = "outside",
                 inputs: str = "h", image: bool = False,
                 gyro_root: str | None = None) -> None:  # fmt: skip
        """root: shard directory; split: "train", "val" or "held"; fold, side: the gate-1 band
        (see on_side); inputs: "h" or "hp" (also load `_hp` companions); image: crop fields;
        gyro_root: the GyroBlur-Synth directory → each item carries its hprime.Geometry (fully
        joint, train/val only; checked at init against the committed val split and the stored
        crop operator, ≤ GEOMETRY_TOL_PX)."""
        paths = shard_paths(Path(root), split)
        rows = load_rows(paths)
        hps = load_rows([p.with_name(p.stem + "_hp.pt") for p in paths]) if inputs == "hp" else None
        if hps is not None:
            for r, h in zip(rows, hps, strict=True):
                if (r["case"], r["draw"]) != (h["case"], h["draw"]):
                    raise ValueError("H′ companion out of order")
        keep = [i for i, r in enumerate(rows) if on_side(float(r["k"]), fold, side)]
        self.rows, self.hps = (
            [rows[i] for i in keep],
            None if hps is None else [hps[i] for i in keep],
        )
        self.image = image
        if image and any("y_crop" not in r for r in self.rows):
            raise ValueError("image=True needs records written with s30_table --crops")
        self.geometry = None if gyro_root is None else build_geometry(self.rows, split, gyro_root)

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, i: int) -> dict[str, Any]:
        row, hp = self.rows[i], None if self.hps is None else self.hps[i]
        item = base_item(row)
        if hp is not None:
            item |= {"inputs_hp": hp["inputs_hp"].float(),
                     "sigma_n_hp": torch.tensor(float(hp["sigma_n_hp"]))}  # fmt: skip
        if self.image:
            src = row if hp is None else {**row, "crop_homographies": hp["crop_homographies_hp"],
                                          "crop_weights": hp["crop_weights_hp"],
                                          "support_crop": hp["support_crop_hp"],
                                          "sigma_u_q": hp["sigma_u_q_hp"]}  # fmt: skip
            item |= {"y": row["y_crop"].float(),
                     "sharp": row["sharp_crop"].permute(2, 0, 1).float() / 255,
                     "support": src["support_crop"].bool(),
                     "light": row["light_crop"][None].float(),
                     "poses": (src["crop_homographies"], src["crop_weights"]),
                     "sigma_u_q": src["sigma_u_q"].float()}  # fmt: skip
        if self.geometry is not None:
            item["geometry"] = self.geometry[i]
        return item


class InputsShards(Dataset):
    """RecipeNet's records: every `{split}*.pt` table and inputs-only shard (examples/s31_recipe
    order), labels only."""

    collate_fn = staticmethod(collate)

    def __init__(self, root: str, split: str) -> None:
        """root: shard directory; split: "train", "val" or "held"."""
        paths = sorted(p for p in Path(root).glob(f"{split}*.pt")
                       if "quant" not in p.name and not p.stem.endswith("_hp"))  # fmt: skip
        self.rows = load_rows(paths)

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, i: int) -> dict[str, Any]:
        return base_item(self.rows[i])


class RefinerCrops(Dataset):
    """§27 refiner samples (r27_refiner samples: s1, z1, r1, light, valid, sharp; full frames);
    an index is (row, top, left) so the crop comes from the sampler (RefinerLegacySampler), or a
    plain row index for the full frame (held-out evaluation)."""

    collate_fn = staticmethod(collate)

    def __init__(self, root: str, split: str, crop: int = 256) -> None:
        """root: sample directory; split: "train" or "held"; crop: crop side."""
        self.rows = load_rows(sorted(Path(root).glob(f"{split}_*.pt")))
        self.crop = crop

    def __len__(self) -> int:
        return len(self.rows)

    def frame_shape(self) -> tuple[int, int]:
        h, w = self.rows[0]["s1"].shape[1:]
        return int(h), int(w)

    def __getitem__(self, index: int | tuple[int, int, int]) -> dict[str, Any]:
        i, top, left = index if isinstance(index, tuple) else (index, 0, 0)
        row, n = self.rows[i], self.crop if isinstance(index, tuple) else None
        cut = (slice(None), slice(top, top + n), slice(left, left + n)) if n else (slice(None),) * 3

        def take(key: str) -> Tensor:
            t = row[key] if row[key].dim() == 3 else row[key][None]
            return t[cut].float()

        return {"s1": take("s1"), "z1": take("z1"), "r1": take("r1"), "light": take("light"),
                "valid": take("valid"),
                "sharp": row["sharp"].permute(2, 0, 1)[cut].float() / 255}  # fmt: skip


class RandintBatchSampler(Sampler[list[int]]):
    """The pre-§32 trainers' index stream: per step torch.randint(n, (min(batch, n),)) from one
    generator seeded once (examples/s31_recipe.py, s30_predictor.py train)."""

    def __init__(self, n: int, batch: int, steps: int, seed: int = 0) -> None:
        """n: dataset size; batch: batch size; steps: batches per epoch; seed: generator seed."""
        self.n, self.batch, self.steps = n, batch, steps
        self.gen = torch.Generator().manual_seed(seed)

    def __len__(self) -> int:
        return self.steps

    def __iter__(self) -> Iterator[list[int]]:
        # the generator persists across epochs, as the old single loop drew without restarting
        for _ in range(self.steps):
            yield torch.randint(self.n, (min(self.batch, self.n),), generator=self.gen).tolist()


class RefinerLegacySampler(Sampler[list[tuple[int, int, int]]]):
    """examples/r27_refiner.py crops_e1's stream: per sample the row, then the top, then the left,
    all from one generator; yields (row, top, left) indices for RefinerCrops."""

    def __init__(self, n: int, batch: int, steps: int, height: int, width: int, crop: int = 256,
                 seed: int = 0) -> None:  # fmt: skip
        """n: rows; batch: samples per step; steps: steps per epoch; height, width: frame size;
        crop: crop side; seed: generator seed."""
        self.n, self.batch, self.steps, self.crop = n, batch, steps, crop
        self.height, self.width = height, width
        self.gen = torch.Generator().manual_seed(seed)

    def __len__(self) -> int:
        return self.steps

    def __iter__(self) -> Iterator[list[tuple[int, int, int]]]:
        for _ in range(self.steps):
            out = []
            for i in torch.randint(self.n, (self.batch,), generator=self.gen).tolist():
                top = int(torch.randint(self.height - self.crop + 1, (1,), generator=self.gen))
                left = int(torch.randint(self.width - self.crop + 1, (1,), generator=self.gen))
                out.append((i, top, left))
            yield out
