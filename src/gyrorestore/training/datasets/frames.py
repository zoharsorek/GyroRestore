"""019 §32 task-level run: whole-frame records (examples/s30_table.py --whole), patches drawn at
load time (auditor-approved 30 Oct; the convention of GyroDeblurNet and GyroDVD).

A sample is a WINDOW² solve window; the image loss covers its central INNER² box (where the
live operator's support stays inside the window, chain_module). Train: a seeded random window
per (frame, sample seed) from PatchSampler; val: the fixed centred window of each frame.
"""

from __future__ import annotations

import json
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import torch
from torch import Tensor
from torch.utils.data import Dataset, Sampler

from gyrorestore.operator import valid_mask
from gyrorestore.recipe_head import labels
from gyrorestore.tiles import tile_ok
from gyrorestore.training.datasets.chain import VAL_SPLIT, collate

WINDOW, INNER = 384, 256
MARGIN = (WINDOW - INNER) // 2
REDRAWS = 20  # train: window positions tried until the inner box has a valid pixel
SHAPE = (720, 1280)


def frame_paths(root: str, split: str) -> list[Path]:
    """Sorted `{split}_frames_NNNN.pt` records (one frame each)."""
    return sorted(Path(root).glob(f"{split}_frames_[0-9][0-9][0-9][0-9].pt"))


def translate(dx: float, dy: float) -> Tensor:
    t = torch.eye(3, dtype=torch.float64)
    t[0, 2], t[1, 2] = dx, dy
    return t


def crop_homographies(h: Tensor, left: int, top: int) -> Tensor:
    """r1_train.crop_homographies: the full-frame poses seen from a window at (left, top)."""
    return translate(-left, -top) @ h.double() @ translate(left, top)


def inner_box(size: int = WINDOW, inner: int = INNER) -> Tensor:
    """size×size bool: the central inner×inner box (the loss region before the support term)."""
    m = (size - inner) // 2
    box = torch.zeros(size, size, dtype=torch.bool)
    box[m : m + inner, m : m + inner] = True
    return box


def psf_length_mean(h: Tensor, size: int = WINDOW, grid: int = 9) -> float:
    """Mean PSF arc length (px) over a grid×grid sample of window pixels (s26 psf_length)."""
    t = torch.linspace(0, size - 1, grid, dtype=torch.float64)
    yy, xx = torch.meshgrid(t, t, indexing="ij")
    p = torch.stack((xx.flatten(), yy.flatten(), torch.ones(grid * grid, dtype=torch.float64)))
    q = h.double() @ p
    xy = q[:, :2] / q[:, 2:]
    return float((xy[1:] - xy[:-1]).norm(dim=1).sum(0).mean())


class FramePatches(Dataset):
    """Whole-frame records → WINDOW² patches (image=True) or the frame's RecipeNet fields alone.

    An index is a frame number (val: the fixed centred window) or (frame, seed) (train: a seeded
    random window, REDRAWS tries). Records are memory-mapped, so a patch reads only its rows.
    """

    collate_fn = staticmethod(collate)

    def __init__(self, root: str, split: str, gyro_root: str | None = None, image: bool = True,
                 frames: int | None = None, cases: str | None = None,
                 field: bool = False) -> None:  # fmt: skip
        """root: record directory; split: "train" or "val"; gyro_root: GyroBlur-Synth directory
        (each patch carries its hprime.Geometry, image=True); image: patch fields; frames: the
        first N records only (the dev loop); cases: a json file whose "ids" keep only those
        frames (the fixed val monitor subset; every id must be present); field: also GyroDeblurNet's
        B6-fair field on the window (019 §33 arm B; windows then start on even pixels)."""
        if split not in ("train", "val"):
            raise ValueError(f"split {split!r} not in (train, val)")
        self.split, self.image, self.field = split, image, field
        self.paths = frame_paths(root, split)[:frames]
        if not self.paths:
            raise ValueError(f"no {split}_frames_NNNN.pt records under {root}")
        if cases is not None:
            want = set(json.loads(Path(cases).read_text())["ids"])
            by_case = {int(self.record_at(p)["case"]): p for p in self.paths}
            if missing := want - set(by_case):
                raise ValueError(
                    f"{len(missing)} monitor frames have no record, e.g. {sorted(missing)[:5]}"
                )
            self.paths = [by_case[c] for c in sorted(want)]
        self.val = set(json.loads(VAL_SPLIT.read_text())["val_ids"])
        self.stream = None
        if image:
            if gyro_root is None:
                raise ValueError("image=True needs gyro_root (the live H′ geometry)")
            from gyrorestore import hprime

            self.stream = hprime.stream(gyro_root)

    def __len__(self) -> int:
        return len(self.paths)

    @staticmethod
    def record_at(path: Path) -> dict[str, Any]:
        (row,) = torch.load(path, weights_only=False, mmap=True)
        return row

    def record(self, i: int) -> dict[str, Any]:
        row = self.record_at(self.paths[i])
        if (int(row["case"]) in self.val) != (self.split == "val"):  # fail closed on leakage
            raise ValueError(f"case {row['case']} is on the wrong side of the val split")
        return row

    def window(self, h: Tensor, w: Tensor, seed: int | None) -> tuple[int, int]:
        """(top, left): centred (seed None), else the first of REDRAWS seeded draws whose inner box
        holds a valid pixel (the last draw if none does: the loss-pixel monitor counts it)."""
        if seed is None:
            return (SHAPE[0] - WINDOW) // 2, (SHAPE[1] - WINDOW) // 2
        gen = torch.Generator().manual_seed(seed)
        box = inner_box()
        for _ in range(REDRAWS):
            top = int(torch.randint(SHAPE[0] - WINDOW + 1, (1,), generator=gen))
            left = int(torch.randint(SHAPE[1] - WINDOW + 1, (1,), generator=gen))
            if valid_mask(crop_homographies(h, left, top).float(), w, (WINDOW, WINDOW))[box].any():
                break
        return top, left

    def __getitem__(self, index: int | tuple[int, int]) -> dict[str, Any]:
        i, seed, alpha = (*index, 1.0)[:3] if isinstance(index, tuple) else (index, None, 1.0)
        row = self.record(i)
        item = {"alpha": torch.tensor(float(alpha)),
                "inputs_h": row["inputs"].float(), "sigma_n": torch.tensor(float(row["sigma_n"])),
                "gyro": torch.as_tensor(row["gyro"]).float(), "recipe": labels(row["perturbation"]),
                "k": torch.tensor(float(row["k"])), "case": torch.tensor(int(row["case"])),
                "draw": torch.tensor(int(row["draw"]))}  # fmt: skip
        if not self.image:
            return item
        from gyrorestore import hprime
        from gyrorestore.benchmark import K

        h, w = row["homographies"], row["weights"].float()
        top, left = self.window(h, w, seed)
        if self.field:  # the released field sits on even pixels
            top, left = top - top % 2, left - left % 2
        rows, cols = slice(top, top + WINDOW), slice(left, left + WINDOW)
        hc = crop_homographies(h, left, top).float()
        light = row["light"][rows, cols].clone()
        valid = valid_mask(hc, w, (WINDOW, WINDOW))
        g = hprime.geometry(int(row["case"]), int(row["draw"]), row["perturbation"], (top, left),
                            len(w), *self.stream, K)  # fmt: skip
        if row.get("tile_operator") != hprime.OPERATOR:  # fail closed: map from another H′
            raise ValueError(f"case {row['case']}: tile map from operator "
                             f"{row.get('tile_operator')!r}, not {hprime.OPERATOR!r}")  # fmt: skip
        if self.field:
            from gyrorestore.kernel_set import fair_field

            item["field"] = fair_field(g, int(row["case"]), top, left, WINDOW)
            if alpha != 1.0:  # 019 §33 curriculum: α·fair + (1 − α)·clean (GyroDeblurNet's blend)
                from gyrorestore.kernel_set import clean_field

                item["field"] = alpha * item["field"] + (1 - alpha) * clean_field(
                    g, top, left, WINDOW
                )
        # 019 §33 loss mask: valid under the TRUE-corrected crop operator (label side; the record's
        # "homographies" are the uncorrected model H). The chain path's .to() overwrites "valid"
        # with its operators' masks, so the §32 chain is unchanged.
        true_h, true_w = hprime.poses(g, item["recipe"].double())
        return item | {
            "valid": valid_mask(true_h.float(), true_w.float(), (WINDOW, WINDOW))[None].float(),
            "y": row["y"][:, rows, cols].float(),
            "sharp": row["sharp"][rows, cols].permute(2, 0, 1).float() / 255,
            "light": light[None].float(),
            "support": valid & ~light,
            "poses": (hc, w),
            "geometry": g,
            "sigma_u_q": row["sigma_u_q"].float(),
            "psf_mean": torch.tensor(psf_length_mean(hc)),
            "box": torch.tensor((top, left)),
            "tile_ok": tile_ok(row["tile_rms"].float(), top, left),
        }


class PatchSampler(Sampler[list[tuple[int, int]]]):
    """Train batches of (frame, window seed): frames uniform with replacement, each with a fresh
    window seed, from a generator seeded by (seed, epoch), so a resumed epoch replays exactly."""

    def __init__(self, n: int, batch: int, steps: int, seed: int = 0, per_frame: int = 0,
                 ramp: int = 0) -> None:  # fmt: skip
        """n: frames; batch: samples per step; steps: steps per epoch; seed: run seed; per_frame
        > 0 (fast iteration, user 1 Nov): each epoch visits every frame exactly per_frame times in
        a shuffled order (steps must equal n·per_frame / batch), each with a fresh window seed;
        ramp > 0 (019 §33 curriculum): each index also carries α = min(1, global step / ramp)."""
        if per_frame and n * per_frame != steps * batch:
            raise ValueError(f"{n} frames × {per_frame} ≠ {steps} steps × batch {batch}")
        self.n, self.batch, self.steps, self.seed, self.epoch = n, batch, steps, seed, 0
        self.per_frame, self.ramp = per_frame, ramp

    def set_epoch(self, epoch: int) -> None:
        self.epoch = epoch

    @property
    def sampler(self) -> PatchSampler:
        """Lightning calls set_epoch on dataloader.sampler and batch_sampler.sampler only, never on
        the batch sampler itself (fabric _set_sampler_epoch): without this the epoch stayed 0, so
        every epoch replayed epoch 0's windows (found by the 019 §33 smoke, 2 Nov)."""
        return self

    def __len__(self) -> int:
        return self.steps

    def __iter__(self) -> Iterator[list[tuple[int, int]]]:
        gen = torch.Generator().manual_seed(self.seed * 1_000_003 + self.epoch)
        order = None
        if self.per_frame:
            order = (
                torch.arange(self.n)
                .repeat(self.per_frame)[torch.randperm(self.n * self.per_frame, generator=gen)]
                .tolist()
            )
        for step in range(self.steps):
            if order is None:
                frames = torch.randint(self.n, (self.batch,), generator=gen).tolist()
            else:
                frames = order[step * self.batch : (step + 1) * self.batch]
            seeds = torch.randint(2**62, (self.batch,), generator=gen).tolist()
            if not self.ramp:
                yield list(zip(frames, seeds, strict=True))
                continue
            alpha = min(1.0, (self.epoch * self.steps + step) / self.ramp)
            yield [(f, s, alpha) for f, s in zip(frames, seeds, strict=True)]
