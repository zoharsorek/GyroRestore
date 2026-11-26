"""Read-only, checksummed acquisition intake with explicit calibration eligibility."""

import hashlib
import json
import re
import subprocess
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import tifffile

from gyrorestore.data import ClockMap, listing, read_camera, read_yost


def sha256(path: str | Path) -> str:
    """Hash in bounded memory, including large raw frames and checkpoints."""
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def provenance(path: str | Path) -> dict:
    """Whether `path` was committed when it ran, and at which revision.

    A source hash says which version ran. It cannot say whether that version was in
    the history, which is the distinction that matters when a rule is edited between
    runs: the rule is fixed in advance only if the edit was committed before the run
    started.

    `git diff --quiet HEAD -- <path>` is NOT sufficient. An untracked path has no
    diff against HEAD, so it exits 0 and a never-committed file reports as committed
    -- the exact case the field exists to catch, and the case every new script is in.
    `git status --porcelain` reports untracked, modified and staged-not-committed
    alike, so any output at all means not committed.

    Never raises. A provenance record that can destroy the run it documents is worse
    than no record, and a missing git binary raises FileNotFoundError rather than
    returning a code.
    """
    path = Path(path)
    if not path.is_file():
        # An absent path has no status output either, which would read as committed.
        return {"revision": None, "committed": None, "note": "no such file"}
    try:
        revision = subprocess.run(
            ("git", "rev-parse", "HEAD"),
            capture_output=True,
            text=True,
            cwd=path.parent,
        )
        if revision.returncode != 0:
            return {"revision": None, "committed": None, "note": "not a git checkout"}
        status = subprocess.run(
            ("git", "status", "--porcelain", "--", path.name),
            capture_output=True,
            text=True,
            cwd=path.parent,
        )
        if status.returncode != 0:
            return {"revision": None, "committed": None, "note": "git status failed"}
    except OSError as error:
        return {"revision": None, "committed": None, "note": f"git unavailable: {error}"}
    return {"revision": revision.stdout.strip(), "committed": not status.stdout.strip()}


def read_raw(path: str | Path) -> np.ndarray:
    """Preserve integer samples; reject stacks, palettes and undeclared orientation."""
    with tifffile.TiffFile(path) as file:
        page = file.pages[0]
        orientation = page.tags.get("Orientation")
        if orientation is not None and orientation.value != 1:
            raise ValueError("raw orientation must be explicitly transformed to top-left")
        raw = file.asarray()
        if (
            len(file.pages) != 1
            or raw.dtype not in (np.dtype("uint8"), np.dtype("uint16"))
            or not (raw.ndim == 2 or (raw.ndim == 3 and raw.shape[-1] == 3))
            or int(page.photometric) not in (1, 2)
        ):
            raise ValueError("raw input must be one unsigned mono/RGB TIFF image")
    return raw


@dataclass(frozen=True)
class Calibration:
    """Declared calibration, not an estimator or proof of physical validation.

    Clocks map into the same physical seconds. Radiometry is linear without clipping.
    Distorted/rolling-shutter images require a different validated forward model.
    """

    version: str
    evidence: str
    shape: tuple[int, int]
    intrinsics: tuple[tuple[float, ...], ...]
    camera_from_imu: tuple[tuple[float, ...], ...]
    bias_rad_s: tuple[float, float, float]
    camera_clock: ClockMap
    imu_clock: ClockMap
    timestamp_event: str
    black_level: float
    white_level: float
    read_variance: float
    max_imu_gap_s: float
    image_domain: str
    shutter: str

    def __post_init__(self):
        k, r, bias = map(np.asarray, (self.intrinsics, self.camera_from_imu, self.bias_rad_s))
        if not self.version or not self.evidence or len(self.shape) != 2 or min(self.shape) < 2:
            raise ValueError("calibration needs version, evidence and image shape")
        if k.shape != (3, 3) or not np.isfinite(k).all() or abs(np.linalg.det(k)) < 1e-12:
            raise ValueError("intrinsics must be finite and invertible")
        if (
            r.shape != (3, 3)
            or not np.allclose(r.T @ r, np.eye(3), atol=1e-6)
            or not np.isclose(np.linalg.det(r), 1)
        ):
            raise ValueError("camera_from_imu must be a proper rotation")
        if bias.shape != (3,) or not np.isfinite(bias).all():
            raise ValueError("bias must have three finite rad/s entries")
        values = [self.black_level, self.white_level, self.read_variance, self.max_imu_gap_s]
        if (
            not np.isfinite(values).all()
            or self.white_level <= self.black_level
            or min(values[2:]) <= 0
        ):
            raise ValueError("radiometry and gap threshold must be finite and ordered/positive")
        if self.timestamp_event not in {"start", "end"}:
            raise ValueError("timestamp_event must be start or end")
        if self.image_domain != "linear_undistorted" or self.shutter != "global":
            raise ValueError(
                "current forward model requires linear undistorted global-shutter data"
            )

    def normalize(self, raw: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        if tuple(raw.shape[:2]) != tuple(self.shape):
            raise ValueError("raw shape differs from calibrated shape")
        raw = raw[None] if raw.ndim == 2 else raw.transpose(2, 0, 1)
        image = (raw.astype(np.float32) - self.black_level) / (self.white_level - self.black_level)
        return image, (raw > self.black_level) & (raw < self.white_level)


def load_calibration(path: str | Path) -> Calibration:
    return calibration_from_dict(json.loads(Path(path).read_text()))


def calibration_from_dict(record: dict) -> Calibration:
    fields = dict(record)
    for key in ("camera_clock", "imu_clock"):
        fields[key] = ClockMap(**fields[key])
    for key in ("shape", "bias_rad_s"):
        fields[key] = tuple(fields[key])
    for key in ("intrinsics", "camera_from_imu"):
        fields[key] = tuple(map(tuple, fields[key]))
    return Calibration(**fields)


def inventory(root: str | Path, *, identity: dict, calibration: Calibration | None = None) -> dict:
    """Join exact frame IDs; inspect one image at a time without modifying raw data.

    Identity carries caller-declared dataset/version, scene/session/mount groups,
    split, inspection history and permission evidence; absent fields remain unknown.
    Eligibility here means usable input to the implemented model, not G2/G7 passed.
    IMU slices use Python's half-open indexing and include the exposure endpoints.
    """
    root = Path(root)
    camera_path, imu_path = root / "camera_timestamps.csv", root / "imu_yost.csv"
    camera, imu = read_camera(camera_path), read_yost(imu_path)
    images = {}
    for path in sorted(listing(root.iterdir())):
        match = re.fullmatch(r"frame_(\d+)\.tiff?", path.name)
        if match:
            frame_id = int(match[1])
            if frame_id in images:
                raise ValueError(f"duplicate raw image for frame {frame_id}")
            images[frame_id] = path
    times = None if calibration is None else calibration.imu_clock(imu.ticks)
    rows = []
    for frame in camera:
        row = {**asdict(frame), "image": None, "imu_slice": None, "interval_s": None}
        reasons = []
        path = images.get(frame.frame_id)
        if path is None:
            reasons.append("missing_image")
        else:
            row["image"] = {"path": path.name, "sha256": sha256(path)}
            try:
                raw = read_raw(path)
                row["image"].update(
                    shape=list(raw.shape),
                    dtype=str(raw.dtype),
                    minimum=int(raw.min()),
                    maximum=int(raw.max()),
                )
                if calibration is not None and tuple(raw.shape[:2]) != tuple(calibration.shape):
                    reasons.append("shape_mismatch")
            except (ValueError, OSError) as error:
                reasons.append(f"unreadable_image:{type(error).__name__}")
        if calibration is None:
            reasons.append("calibration_unknown")
        else:
            start, end = frame.interval(
                calibration.camera_clock, timestamp_event=calibration.timestamp_event
            )
            row["interval_s"] = [start, end]
            if start < times[0] or end > times[-1]:
                reasons.append("imu_not_bracketed")
            else:
                lo = max(int(np.searchsorted(times, start, side="right")) - 1, 0)
                hi = min(int(np.searchsorted(times, end, side="left")) + 1, len(times))
                row["imu_slice"] = [lo, hi]
                if (np.diff(times[lo:hi]) > calibration.max_imu_gap_s).any():
                    reasons.append("imu_gap")
        row.update(eligible=not reasons, exclusions=reasons, reference=None)
        rows.append(row)
    return {
        "format_version": 1,
        "identity": identity,
        "calibration": None if calibration is None else asdict(calibration),
        "camera": {"path": camera_path.name, "sha256": sha256(camera_path)},
        "imu": {
            "path": imu_path.name,
            "sha256": sha256(imu_path),
            "samples": len(imu.ticks),
            "tick_first": int(imu.ticks[0]),
            "tick_last": int(imu.ticks[-1]),
            "host_nonpositive_intervals": int((np.diff(imu.host_ns) <= 0).sum()),
        },
        "frames": rows,
        "orphan_images": [
            p.name for fid, p in images.items() if fid not in {f.frame_id for f in camera}
        ],
    }
