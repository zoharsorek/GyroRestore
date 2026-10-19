#!/usr/bin/env python3
"""019 §11 R1: S-fair robustness fine-tune of the 018 A7 restorer (auditor-approved design).

PROTOCOL: docs/019-hypernet-draft.md §11 (conditions) and §11a (training path), committed before
any output of this script.

  Start     018 A7 end.pt (sha c528735f...): model 8 iterations, CG 10, MLP at identity, A7's
            context clip (lo/hi) kept fixed; Adam on DRUNet only, lr 1e-5, 200-step warm-up,
            gradient clip 1.0, batch 8 by accumulation (u018_pilot constants).
  Data      the 4,917 non-dev S train images (assert: no dev id), one random 128^2 crop per
            sample; RSBlur noise on the full frame (as A7); sigma and context on the full noisy
            frame over the FAIR operator's valid region minus sat_mask.
  H         B6's input, through the frozen eval path: supplement_corruption (Eq. 3 noise +
            d ~ U[+-500]^2) -> generate -> centre_shift -> encode -> decode -> dense2px; the crop
            operator conjugates the full-frame homographies by the crop offset. Built in the
            DataLoader workers.
  Seeds     every sample draws from default_rng((2_000_000, epoch, index)); eval seeds are the
            integers case + 1_000_000 (s-fair-seeds.json) and are never constructed here.
  Samples   8,000 (1,000 optimizer steps).
  Resume    a checkpoint (model, optimizer, step, samples done, epoch, position, losses, torch RNG)
            at optimizer-step boundaries every <= --ckpt-minutes, copied to --persist; on start,
            the newest checkpoint is loaded and the epoch order is replayed from its position.
            Rows and evals happen only after training (job script).

    python examples/r1_train.py --drunet CKPT --a7 END_PT --out DIR [--persist DIR]
"""

import argparse
import hashlib
import json
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).parent))
import u018_pilot as u  # noqa: E402
from s_fair_eval import SHAPE, converted, light_y, stream, window  # noqa: E402

from gyrorestore import rsblur  # noqa: E402
from gyrorestore.benchmark import K  # noqa: E402
from gyrorestore.data import listing  # noqa: E402
from gyrorestore.motion_field import encode, generate  # noqa: E402
from gyrorestore.operator import MotionBlur, valid_mask  # noqa: E402
from gyrorestore.pnp import blind_sigma  # noqa: E402
from gyrorestore.recipe import centre_shift, supplement_corruption  # noqa: E402

TRAIN_TAG = 2_000_000  # R1; R2a uses --tag 3_000_000 (§12.1)
A7_SHA = "c528735fdd675d1d29ca44419423fd22ef5adab7ff6c1a4702258091ec40f53b"
R1_SHA = "99ee1335e7d41561e3b858ae3393e6a0d191875080ae4ed5286b0b14fb196118"
R2A_SHA = "dbd45f1d56198b5dd31741a92c8928bae44c1df0fceada02582515bdd20bce8e"


def translate(dx, dy):
    t = torch.eye(3, dtype=torch.float64)
    t[0, 2], t[1, 2] = dx, dy
    return t


def crop_homographies(h_full, left, top):
    """Full-frame sampling homographies -> the same motion seen in a crop at (left, top)."""
    return translate(-left, -top) @ h_full @ translate(left, top)


class FairSamples(torch.utils.data.Dataset):
    def __init__(
        self,
        root,
        ids,
        starts,
        st,
        epoch,
        crop,
        tag=TRAIN_TAG,
        conversion="dense2px",
        light="oracle",
    ):
        self.root, self.ids, self.starts, self.st, self.tag = root, ids, starts, st, tag
        self.conversion = conversion  # §13: the method's operator (unshift)
        self.light = light  # §13: "y" = light_y on the FULL observed frame, then cropped
        self.epoch, self.crop, self.mats = epoch, crop, rsblur.matrices()

    def __len__(self):
        return len(self.ids)

    def saturation(self, full, sat):
        """Full-frame saturation mask; the eval path calls the same light_y (no crop truncation)."""
        return light_y(full) if self.light == "y" else sat.numpy().max(-1) > 0

    def __getitem__(self, index):
        tick = time.perf_counter()
        case, crop = self.ids[index], self.crop
        rng = np.random.default_rng((self.tag, self.epoch, index))

        def read(kind):
            with Image.open(self.root / f"train/{kind}/{case:06d}.png") as image:
                return torch.from_numpy(np.asarray(image.convert("RGB"), np.float32) / 255)

        blur, sat = read("avg_blur"), read("sat_mask")
        full = rsblur.synthesize(
            blur,
            sat,
            rsblur.sample(rng),
            self.mats,
            torch.Generator().manual_seed(int(rng.integers(1 << 62))),
        )
        t_ns, rates = window(case, self.starts, self.st)
        n, d = supplement_corruption(11, rng)
        poses = centre_shift(generate(t_ns, rates + n, K, SHAPE).point_homographies, d)
        h_full, w = converted(encode(poses, SHAPE), self.conversion)
        light = self.saturation(full, sat)
        frame = valid_mask(h_full.float(), w.float(), SHAPE).numpy()  # == MotionBlur(...).mask
        sigma = blind_sigma(full.numpy(), frame & ~light)
        context, fallback, _ = u.noise_context(full.numpy(), max(sigma, u.FLOOR))
        for redraw in range(u.REDRAWS + 1):
            top = int(rng.integers(SHAPE[0] - crop + 1))
            left = int(rng.integers(SHAPE[1] - crop + 1))
            h = crop_homographies(h_full, left, top).float()
            try:
                valid = MotionBlur(h, w.float(), (crop, crop), cache_entries=0).mask
                break
            except ValueError:  # the motion left the crop: a new position from the same stream
                if redraw == u.REDRAWS:
                    return None
        window_ = (slice(top, top + crop), slice(left, left + crop))
        return {
            "y": full[window_].permute(2, 0, 1).contiguous(),
            "x": read("sharp")[window_].permute(2, 0, 1).contiguous(),
            "h": h,
            "w": w.float(),
            "support": valid & ~torch.from_numpy(light[window_]),
            "sigma": sigma,
            "context": torch.tensor(context),
            "fallback": fallback,
            "redraws": redraw,
            "data_seconds": time.perf_counter() - tick,
        }


def train_ids(root):
    dev = set(json.loads(Path("reports/s-dev-split.json").read_text())["dev_ids"])
    ids = sorted(int(p.stem) for p in listing((root / "train/sharp").glob("*.png")))
    ids = [i for i in ids if i not in dev]
    assert not dev & set(ids), "an eval (dev) id entered the training set"
    return ids


def load_a7(drunet, a7, device, head=False):
    if hashlib.sha256(Path(a7).read_bytes()).hexdigest() not in (A7_SHA, R1_SHA, R2A_SHA):
        raise SystemExit("not the A7, R1 or R2a end checkpoint")
    model, optimizer = u.build_model(drunet, "denoiser", 8, 10, torch.device("cpu"), head=head)
    missing, unexpected = model.load_state_dict(torch.load(a7, map_location="cpu"), strict=False)
    assert not unexpected and all(k.startswith("head.") for k in missing), (missing, unexpected)
    model = model.to(device).train()
    groups = [{"params": list(model.prior.parameters()), "lr": u.LR_PRIOR, "base": u.LR_PRIOR}]
    if head:
        groups.append({"params": list(model.head.parameters()), "lr": u.LR_HEAD, "base": u.LR_HEAD})
    return model, torch.optim.Adam(groups)


def checkpoint_path(args):
    for folder in (args.persist, args.out):
        if folder is not None and (folder / "ckpt.pt").exists():
            return folder / "ckpt.pt"
    return None


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path("data/GyroBlur-Synth"))
    parser.add_argument("--drunet", required=True)
    parser.add_argument("--a7", "--start", dest="a7", required=True, help="A7 or R1 end.pt")
    parser.add_argument("--tag", type=int, default=TRAIN_TAG, help="seed stream (R1 2e6, R2a 3e6)")
    parser.add_argument("--end-name", default="r1_end.pt")
    parser.add_argument("--head", action="store_true", help="§13 arm B: + refinement head")
    parser.add_argument("--conversion", default="dense2px", choices=("dense2px", "unshift"))
    parser.add_argument(
        "--light", default="oracle", choices=("oracle", "y"), help="§13: y = light_y"
    )
    parser.add_argument("--gate", action="store_true", help="§12 folded smoke gate (R2a)")
    parser.add_argument("--gate-mark", type=int, default=25, help="window starts at this step")
    parser.add_argument("--gate-span", type=int, default=50, help="window length in steps")
    parser.add_argument("--gate-idle", type=float, default=0.15)
    parser.add_argument("--budget-hours", type=float, default=3.0)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--persist", type=Path, default=None)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--samples", type=int, default=8000)
    parser.add_argument("--crop", type=int, default=u.CROP)
    parser.add_argument("--ckpt-minutes", type=float, default=10.0)
    parser.add_argument("--train-limit", type=int, default=None, help="tests/smoke only")
    parser.add_argument("--stop-after", type=int, default=None, help="tests: simulate a kill")
    parser.add_argument("--iterations", type=int, default=8, help="tests only")
    parser.add_argument("--cg-steps", type=int, default=10, help="tests only")
    args = parser.parse_args()
    device = torch.device(args.device)
    args.out.mkdir(parents=True, exist_ok=True)
    ids = train_ids(args.root)[: args.train_limit]
    starts, st = stream(args.root)
    model, optimizer = load_a7(args.drunet, args.a7, device, args.head)
    model.iterations, model.cg_steps = args.iterations, args.cg_steps
    state = {
        "step": 0,
        "done": 0,
        "epoch": 0,
        "pos": 0,
        "losses": [],
        "data_seconds": [],
        "skipped": 0,
        "fallbacks": 0,
        "data_wait": 0.0,
        "compute": 0.0,
    }
    found = checkpoint_path(args)
    if found is not None:
        saved = torch.load(found, map_location="cpu", weights_only=False)
        model.load_state_dict(saved["model"])
        optimizer.load_state_dict(saved["optimizer"])
        state = saved["state"]
        torch.set_rng_state(saved["torch_rng"])
        print(
            "RESUMED",
            json.dumps({k: state[k] for k in ("step", "done", "epoch", "pos")}),
            flush=True,
        )
    print(
        "R1",
        json.dumps({"train": len(ids), "samples": args.samples, "crop": args.crop}),
        flush=True,
    )

    def save_checkpoint():
        blob = {
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "state": state,
            "torch_rng": torch.get_rng_state(),
        }
        torch.save(blob, args.out / "ckpt.tmp")
        (args.out / "ckpt.tmp").replace(args.out / "ckpt.pt")
        if args.persist is not None:
            args.persist.mkdir(parents=True, exist_ok=True)
            shutil.copy(args.out / "ckpt.pt", args.persist / "ckpt.tmp")
            (args.persist / "ckpt.tmp").replace(args.persist / "ckpt.pt")
        print(
            "CKPT", json.dumps({k: state[k] for k in ("step", "done", "epoch", "pos")}), flush=True
        )

    last_ckpt, wall, accum, batch_loss = time.perf_counter(), time.perf_counter(), 0, 0.0
    compute0 = state["compute"]  # wall_idle: GPU-idle share of this process's wall-clock

    def target():  # §12 (b): N_FIXED from the gate, else --samples
        return state.get("n_fixed", args.samples)

    gate_mark = None
    while state["done"] < target():
        order = torch.randperm(len(ids), generator=torch.Generator().manual_seed(state["epoch"]))
        order = order.tolist()[state["pos"] :]
        dataset = FairSamples(
            args.root,
            ids,
            starts,
            st,
            state["epoch"],
            args.crop,
            args.tag,
            args.conversion,
            args.light,
        )
        loader = torch.utils.data.DataLoader(
            torch.utils.data.Subset(dataset, order),
            batch_size=1,
            num_workers=args.workers,
            collate_fn=u.collate,
            prefetch_factor=4 if args.workers else None,
            worker_init_fn=u._one_thread,
        )
        wait = time.perf_counter()
        for (item,) in loader:
            state["pos"] += 1
            if item is None:
                state["skipped"] += 1
                continue
            data_wait = time.perf_counter() - wait
            state["data_wait"] += data_wait
            compute_start = time.perf_counter()
            state["data_seconds"].append(item["data_seconds"])
            state["fallbacks"] += int(item["fallback"])
            op = MotionBlur(item["h"].to(device), item["w"].to(device), (args.crop, args.crop))
            mask = item["support"].to(device)[None].expand(3, -1, -1)
            y, x = item["y"].to(device), item["x"].to(device)
            out, _ = model(y, item["sigma"], op, mask, context=item["context"].tolist())
            loss = (out - x).square().mean()
            if not torch.isfinite(loss):
                raise SystemExit(f"non-finite loss at sample {state['done']}")
            (loss / u.BATCH).backward()
            batch_loss += float(loss.detach()) / u.BATCH
            state["done"], accum = state["done"] + 1, accum + 1
            if accum == u.BATCH:
                for group in optimizer.param_groups:
                    group["lr"] = group["base"] * min(1.0, (state["step"] + 1) / u.WARMUP)
                torch.nn.utils.clip_grad_norm_(model.parameters(), u.CLIP)
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                state["step"], accum = state["step"] + 1, 0
                state["losses"].append(batch_loss)
                batch_loss = 0.0
                if state["step"] % 25 == 0:
                    print(
                        "STEP",
                        json.dumps(
                            {
                                "step": state["step"],
                                "done": state["done"],
                                "loss": state["losses"][-1],
                                "data_wait_s": data_wait,
                                "hours": (time.perf_counter() - wall) / 3600,
                                "compute_s": state["compute"] - compute0,
                                "wall_idle": 1
                                - (state["compute"] - compute0)
                                / max(1e-9, time.perf_counter() - wall),
                            }
                        ),
                        flush=True,
                    )
                if args.gate and "n_fixed" not in state:
                    # §12 (a)/(b): pace and idle over gate-span steps from wall-clock, then fix N
                    if gate_mark is None and state["step"] >= args.gate_mark:
                        gate_mark = (state["step"], time.perf_counter(), state["compute"])
                    elif gate_mark and state["step"] - gate_mark[0] >= args.gate_span:
                        span = time.perf_counter() - gate_mark[1]
                        idle = 1 - (state["compute"] - gate_mark[2]) / span
                        pace = span / (u.BATCH * (state["step"] - gate_mark[0]))
                        gate = {"step": state["step"], "s_per_sample": pace, "idle": idle}
                        if idle > args.gate_idle:
                            save_checkpoint()
                            print("GATE_IDLE_FAIL", json.dumps(gate), flush=True)
                            raise SystemExit(3)
                        n = min(args.samples, int(args.budget_hours * 3600 / pace))
                        state["n_fixed"] = max(n, state["done"])
                        print("N_FIXED", json.dumps(gate | {"n": state["n_fixed"]}), flush=True)
                        save_checkpoint()
                        last_ckpt = time.perf_counter()
                if time.perf_counter() - last_ckpt >= args.ckpt_minutes * 60:
                    save_checkpoint()
                    last_ckpt = time.perf_counter()
                if args.stop_after is not None and state["done"] >= args.stop_after:
                    save_checkpoint()
                    print("STOPPED_FOR_TEST", flush=True)
                    return
            if device.type == "cuda":
                torch.cuda.synchronize()
            state["compute"] += time.perf_counter() - compute_start
            wait = time.perf_counter()
            if state["done"] >= target():
                break
        else:
            state["epoch"], state["pos"] = state["epoch"] + 1, 0
    save_checkpoint()
    torch.save(model.state_dict(), args.out / args.end_name)
    if args.persist is not None:
        shutil.copy(args.out / args.end_name, args.persist / args.end_name)
    print(
        "R1_DONE",
        json.dumps(
            {
                "steps": state["step"],
                "done": state["done"],
                "skipped": state["skipped"],
                "data_seconds_mean": float(np.mean(state["data_seconds"])),
                "data_wait_s": state["data_wait"],
                "compute_s": state["compute"],
                "gpu_idle_fraction": state["data_wait"]
                / max(1e-9, state["data_wait"] + state["compute"]),
            }
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
