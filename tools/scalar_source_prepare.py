"""Prepare compact, lossless transport shards for the scalar source ablation."""

import argparse
import io
import json
import subprocess
import sys
import tarfile
from contextlib import contextmanager
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
RECORDS = ROOT / "reproduction/records"


@contextmanager
def archive(path):
    partial = path.with_suffix(".partial")
    with partial.open("wb") as f:
        process = subprocess.Popen(
            ["zstd", "-q", "-T2", "-2", "-c"], stdin=subprocess.PIPE, stdout=f
        )
        try:
            with tarfile.open(fileobj=process.stdin, mode="w|") as tar:
                yield tar
        finally:
            process.stdin.close()
            status = process.wait()
        if status:
            raise RuntimeError(f"zstd exited {status}")
    partial.replace(path)


def member(tar, name, b):
    info = tarfile.TarInfo(name)
    info.size = len(b)
    tar.addfile(info, io.BytesIO(b))


def npy(a):
    f = io.BytesIO()
    np.save(f, a, allow_pickle=False)
    return f.getvalue()


def prepare_fit(args):
    # The repository archives the exact gyro corruption and integration code used
    # for the original synthetic training pairs in a separate Python import root.
    sys.path.insert(0, str(ROOT / "reproduction/analytic/src"))
    sys.path.insert(0, str(ROOT / "reproduction/analytic/examples"))
    import torch
    from gyrorestore.benchmark import K
    from gyrorestore.recipe import centre_shift, supplement_corruption
    from s77_e1 import split_stream

    from gyrorestore import hprime

    ids = json.loads((RECORDS / "readout-split.json").read_text())["train"]
    assert len(set(ids)) == len(ids) == 320
    starts, (ts, rates) = split_stream(args.data, "train")
    with np.load(args.pairs / "geometry-gdn-timing-v1/train.npz") as geo:
        retimed = dict(zip(geo["case"], geo["retimed"], strict=True))
    with archive(args.out / "fit.tar.zst") as tar:
        for frame in ids:
            start = starts[frame - 1]
            section = slice(start, start + 11)
            dt = torch.from_numpy((ts[section] - ts[start]) * 1e-9)
            noise, shift = supplement_corruption(
                11, np.random.default_rng(frame + hprime.FAIR_SEED_OFFSET)
            )
            rotations = hprime.knots_cmf(dt, torch.from_numpy(rates[section] + noise)).numpy()
            gdn = centre_shift(K @ rotations.transpose(0, 2, 1) @ np.linalg.inv(K), shift)
            name = f"{frame:06d}"
            x = np.asarray(Image.open(args.data / "train/sharp" / (name + ".png")).convert("RGB"))
            rng = np.random.default_rng(frame + 20_000)
            with np.load(args.pairs / "train" / (name + ".npz")) as pair:
                for n in (0, 1):
                    top = 2 * int(rng.integers((x.shape[0] - 256) // 2 + 1))
                    left = 2 * int(rng.integers((x.shape[1] - 256) // 2 + 1))
                    sl = np.s_[top : top + 256, left : left + 256]
                    # Historical readout training stored linear observations as fp16.
                    y = pair[f"y_full_{n + 1}"][sl].astype("f2")
                    t = np.eye(3)
                    t[:2, 2] = [left, top]
                    inv = np.linalg.inv(t)
                    buf = io.BytesIO()
                    np.savez(
                        buf,
                        y=y,
                        x=x[sl],
                        gdn=inv @ gdn @ t,
                        h=(inv @ retimed[frame] @ t).astype("f"),
                        top=top,
                        left=left,
                    )
                    member(tar, f"train/{name}-{n}.npz", buf.getvalue())


def prepare_test(args):
    if args.poses is None:
        from gyrorestore import poses
        from gyrorestore.field import decode
    else:
        geoms = np.load(args.poses)
        if geoms.shape != (640, 81, 3, 3):
            raise ValueError("Expected all 640 measured 81-pose fields.")
    for lo in range(1, 641, 32):
        dest = args.out / f"test-{lo:06}.tar.zst"
        if dest.exists():
            continue
        with archive(dest) as tar:
            for i in range(lo, lo + 32):
                name = f"{i:06d}"
                for directory in ("sharp", "avg_blur"):
                    path = args.data / "test" / directory / (name + ".png")
                    member(tar, f"test/{directory}/{name}.png", path.read_bytes())
                raw = np.load(args.data / "test/camera_motion_field" / (name + ".npy"))
                if raw.shape != (360, 640, 16) or raw.dtype != np.float32:
                    raise ValueError(f"Unexpected field at {name}")
                # Lossless integer differencing improves compression of float32 bit patterns.
                u = np.ascontiguousarray(raw.transpose(2, 0, 1)).view(np.uint32)
                delta = np.diff(u, axis=-1, prepend=np.zeros_like(u[:, :, :1]))
                member(tar, f"test/field_delta/{name}.npy", npy(delta))
                if args.poses is None:
                    nine = np.linalg.inv(decode(raw))
                    h = poses.retime(poses.corrected(np.repeat(nine, 10, axis=0)[:81])[0]).astype(
                        "f"
                    )
                else:
                    h = geoms[i - 1]
                member(tar, f"test/geometry/{name}.npy", npy(h))
        print(dest, dest.stat().st_size, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    p = parser.add_subparsers(dest="mode", required=True)
    for name in ("fit", "test"):
        cmd = p.add_parser(name)
        cmd.add_argument("data", type=Path, help="GyroBlur-Synth dataset root")
        cmd.add_argument("out", type=Path)
        if name == "fit":
            cmd.add_argument(
                "--pairs", required=True, type=Path, help="Archived paired training corpus"
            )
        else:
            cmd.add_argument(
                "--poses",
                type=Path,
                help="Optional measured trajectory cache from trajectory_control.py prepare",
            )
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    (prepare_fit if args.mode == "fit" else prepare_test)(args)


if __name__ == "__main__":
    main()
