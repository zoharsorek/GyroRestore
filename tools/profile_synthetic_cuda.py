"""Paired T4 latency and output parity using full-resolution synthetic test inputs."""

import argparse
import csv
from collections import defaultdict
from functools import partial
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from cuda_field_profile import fast_decode
from gyrovd_cuda import CudaRestorer
from paper_results import bytes_rgb, official_model
from PIL import Image
from skimage.metrics import structural_similarity

from gyrorestore import exposure, poses
from gyrorestore.field import decode
from gyrorestore.initializer import predict

sync = torch.cuda.synchronize
torch.set_num_threads(3)


class Timer:
    def __init__(self, enabled):
        self.enabled = enabled
        self.ms = defaultdict(float)

    def call(self, label, fn, *args, **kwargs):
        if not self.enabled:
            return fn(*args, **kwargs)
        sync()
        t = perf_counter()
        result = fn(*args, **kwargs)
        sync()
        self.ms[label] += (perf_counter() - t) * 1000
        return result


def pose_path(knots):
    knots = np.linalg.inv(knots)
    return poses.retime(poses.corrected(np.repeat(knots, 10, axis=0)[:81])[0]).astype("f")


def inputs(obs, field):
    return torch.from_numpy(obs).permute(2, 0, 1).cuda().float() / 255, torch.from_numpy(
        field
    ).cuda()


@torch.inference_mode()
def run(args):
    model = CudaRestorer(args.checkpoint)
    model.net = official_model(args.gdn, device="cuda")

    def infer(obs, field, method, detail=False):
        timer = Timer(detail)
        sync()
        start = perf_counter()
        y, f = timer.call("inputs", inputs, obs, field)
        x = timer.call("gdn", lambda: predict(model.net, y, f).clamp(0, 1))
        h = None
        if method != "gdn":
            hom = (
                timer.call("field", fast_decode, field, f)
                if method == "fast"
                else timer.call("field", decode, field.transpose(1, 2, 0))
            )
            h = timer.call("poses", pose_path, hom)
            # Distinct tensors and geometry on each call avoid cross-arm cache hits.
            if detail:
                original = {
                    k: getattr(exposure, k) for k in ("sparse_sigma", "smooth", "maximum_filter")
                }
                for k, fn in original.items():
                    setattr(exposure, k, partial(timer.call, k, fn))
                try:
                    old, s = exposure.update(
                        y,
                        x,
                        obs,
                        h,
                        model.gate,
                        render_fn=partial(timer.call, "forward", model.cuda_ops.render),
                        transpose_fn=partial(timer.call, "adjoint", model.cuda_ops.transpose),
                    )
                finally:
                    for k, v in original.items():
                        setattr(exposure, k, v)
                x = timer.call("readout", model._apply_readout, y, x, old, s)
            else:
                x = model._correct_initial(y, x, obs, h)
        img = timer.call("output", bytes_rgb, x)
        sync()
        return img, (perf_counter() - start) * 1000, dict(timer.ms), h

    if args.full:
        compare_full(args, infer)
        return

    rows = []
    for j, frame in enumerate(range(20, 641, 40)):
        k = f"{frame:06}"
        obs = np.array(Image.open(args.test / "avg_blur" / (k + ".png")))
        ref = np.array(Image.open(args.test / "sharp" / (k + ".png")))
        field = np.ascontiguousarray(
            np.load(args.test / "camera_motion_field" / (k + ".npy")).transpose(2, 0, 1)
        )
        f = torch.from_numpy(field).cuda()
        b = decode(field.transpose(1, 2, 0))
        a = fast_decode(field, f)
        if not np.array_equal(a, b):
            raise ValueError(f"Pose mismatch: {np.abs(a - b).max()}")
        if j == 0:
            bad = field.copy()
            bad[0, 1, 1] += 1
            try:
                fast_decode(bad, torch.from_numpy(bad).cuda())
            except ValueError:
                pass
            else:
                raise AssertionError("Corrupted field passed")
            for method in ("gdn", "baseline", "fast"):
                infer(obs, field, method)
        r = {"frame": int(k)}
        images = {}
        for rep in range(2):
            for method in np.roll(["gdn", "baseline", "fast"], (j + rep) % 3):
                img, ms, _, _ = infer(obs, field, method)
                r[f"{method}_ms_{rep}"] = ms
                if method != "gdn":
                    images[method + str(rep)] = img
        _, r["profile_total"], d, _ = infer(obs, field, "baseline", True)
        r.update(d)
        r["other"] = r["profile_total"] - sum(d.values())
        A, B, C = (images[t] for t in ("baseline0", "fast0", "baseline1"))
        for name, img in [("fast", B), ("repeat", C)]:
            dif = np.abs(img.astype("i2") - A)
            r[name + "_changed"] = int((dif > 0).sum())
            r[name + "_max"] = int(dif.max())
            r[name + "_psnr_delta"] = float(
                10
                * np.log10(
                    np.mean((ref.astype(float) - A) ** 2) / np.mean((ref.astype(float) - img) ** 2)
                )
            )
            r[name + "_ssim_delta"] = float(
                structural_similarity(img, ref, channel_axis=2, data_range=255)
                - structural_similarity(A, ref, channel_axis=2, data_range=255)
            )
        rows.append(r)
        with args.output.open("w") as f:
            w = csv.DictWriter(f, fieldnames=rows[0])
            w.writeheader()
            w.writerows(rows)
        print(k, round(r["baseline_ms_0"]), round(r["fast_ms_0"]), flush=True)


def compare_full(args, infer):
    with args.output.open("x", newline="") as out:
        for frame in range(1, 641):
            k = f"{frame:06}"
            obs = np.array(Image.open(args.test / "avg_blur" / (k + ".png")))
            ref = np.array(Image.open(args.test / "sharp" / (k + ".png")))
            field = np.ascontiguousarray(
                np.load(args.test / "camera_motion_field" / (k + ".npy")).transpose(2, 0, 1)
            )
            methods = ("original", "fast") if frame % 2 else ("fast", "original")
            if frame == 1:
                for method in methods:
                    infer(obs, field, method)
            pair = {method: infer(obs, field, method) for method in methods}
            row = dict(
                frame=frame,
                first=methods[0],
                same_poses=np.array_equal(pair["original"][3], pair["fast"][3]),
            )
            for method in ("original", "fast"):
                img, ms, _, _ = pair[method]
                row[method + "_ms"] = ms
                row[method + "_psnr"] = 10 * np.log10(
                    255**2 / np.mean((img.astype(float) - ref) ** 2)
                )
                row[method + "_ssim"] = structural_similarity(
                    img, ref, channel_axis=2, data_range=255
                )
            diff = np.abs(pair["original"][0].astype("i2") - pair["fast"][0])
            row.update(changed=np.count_nonzero(diff), max_level=diff.max())
            if frame == 1:
                writer = csv.DictWriter(out, fieldnames=row)
                writer.writeheader()
            writer.writerow(row)
            out.flush()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("test", "checkpoint", "gdn", "output"):
        parser.add_argument(key, type=Path)
    parser.add_argument(
        "--full", action="store_true", help="Measure the paired cores on all 640 frames."
    )
    run(parser.parse_args())
