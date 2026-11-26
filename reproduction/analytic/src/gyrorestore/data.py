"""Read the actual acquisition schema without guessing clock calibration."""

import ast
import csv
from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass(frozen=True)
class ClockMap:
    """An explicitly calibrated affine clock; subtraction precedes float conversion."""

    tick_origin: int
    time_origin_s: float
    seconds_per_tick: float

    def __post_init__(self):
        if not np.isfinite(self.time_origin_s):
            raise ValueError("time origin must be finite")
        if not np.isfinite(self.seconds_per_tick) or self.seconds_per_tick <= 0:
            raise ValueError("seconds_per_tick must be positive and finite")

    def __call__(self, ticks: np.ndarray) -> np.ndarray:
        if ticks.dtype != np.int64:
            raise ValueError("timestamps must be int64")
        # Python integers avoid overflow before converting small relative times.
        relative = np.array([int(t) - self.tick_origin for t in ticks], dtype=np.float64)
        return self.time_origin_s + relative * self.seconds_per_tick


@dataclass(frozen=True)
class ImuRecording:
    ticks: np.ndarray
    host_ns: np.ndarray
    gyro: np.ndarray
    accel: np.ndarray


def read_yost(path: str | Path) -> ImuRecording:
    """Parse three-field Yost records, preserving all samples and raw clocks.

    Counter resets/wraparound are rejected rather than silently repaired. Units
    remain those of the acquisition; a ClockMap is required before integration.
    """
    rows = []
    with Path(path).open(newline="", encoding="utf-8-sig") as stream:
        reader = csv.reader(stream)
        header = next(reader, [])
        if not header or header[0] != "system_time_ns":
            raise ValueError("unexpected Yost header")
        for line, row in enumerate(reader, 2):
            try:
                if len(row) != 3:
                    raise ValueError("expected three fields")
                tick, gyro, accel = ast.literal_eval(row[2])
                if type(tick) is not int:
                    raise ValueError("sensor tick must be an integer")
                g, a = np.asarray(gyro, dtype=float), np.asarray(accel, dtype=float)
                if g.shape != (3,) or a.shape != (3,):
                    raise ValueError("expected three axes")
                if not np.isfinite(g).all() or not np.isfinite(a).all():
                    raise ValueError("nonfinite sensor reading")
                rows.append((tick, int(row[0]), g, a))
            except (ValueError, TypeError, SyntaxError) as error:
                raise ValueError(f"invalid Yost record at line {line}: {error}") from error
    if not rows:
        raise ValueError("empty IMU recording")
    ticks = np.array([r[0] for r in rows], dtype=np.int64)
    if any(int(b) <= int(a) for a, b in zip(ticks[:-1], ticks[1:], strict=True)):
        raise ValueError("sensor timestamps must increase; reset/wraparound needs resolution")
    return ImuRecording(
        ticks,
        np.array([r[1] for r in rows], dtype=np.int64),
        np.stack([r[2] for r in rows]),
        np.stack([r[3] for r in rows]),
    )


@dataclass(frozen=True)
class Exposure:
    frame_id: int
    hardware_ns: int
    duration_ns: int

    def interval(self, clock: ClockMap, *, timestamp_event: str) -> tuple[float, float]:
        """Map a declared start/end hardware event to the common physical clock."""
        if timestamp_event not in {"start", "end"}:
            raise ValueError("timestamp_event must explicitly be 'start' or 'end'")
        start = self.hardware_ns - (self.duration_ns if timestamp_event == "end" else 0)
        values = clock(np.array([start, start + self.duration_ns], dtype=np.int64))
        return float(values[0]), float(values[1])


def read_camera(path: str | Path) -> list[Exposure]:
    """Read hardware timestamps; never trust the legacy host-normalized columns."""
    exposures = []
    with Path(path).open(newline="", encoding="utf-8-sig") as stream:
        reader = csv.DictReader(stream)
        required = {"frame_number", "hardware_timestamp_ns", "exposure_duration_ns"}
        if not required <= set(reader.fieldnames or []):
            raise ValueError("missing camera timestamp columns")
        for line, row in enumerate(reader, 2):
            try:
                frame = Exposure(
                    *(
                        int(row[k])
                        for k in ("frame_number", "hardware_timestamp_ns", "exposure_duration_ns")
                    )
                )
                if frame.frame_id < 0 or frame.duration_ns <= 0:
                    raise ValueError("invalid frame id or exposure duration")
                exposures.append(frame)
            except (ValueError, TypeError) as error:
                raise ValueError(f"invalid camera record at line {line}: {error}") from error
    if not exposures or len({f.frame_id for f in exposures}) != len(exposures):
        raise ValueError("camera recording must be nonempty with unique frame ids")
    if any(
        b.hardware_ns <= a.hardware_ns for a, b in zip(exposures[:-1], exposures[1:], strict=True)
    ):
        raise ValueError("camera hardware timestamps must increase")
    return exposures


def listing(paths):
    """Drop hidden entries (macOS `._*` AppleDouble files, .DS_Store) from a glob/iterdir.

    macOS writes `._<name>` beside every file it copies to a non-HFS volume (the data SSD), so
    "*.png" also matches "._000014.png". Every directory listing in the repo goes through here.
    """
    return (p for p in paths if not p.name.startswith("."))
