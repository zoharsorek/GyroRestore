"""Full-frame calibration-only real comparisons for §50; no ground-truth claims."""

import json
import random
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from gamma_wrap import FLOOR
from PIL import Image
from r_factorial import AXES
from r_gyroblur_real import K_S22, b6_field, encode, load, operator
from r_t1 import PREP, RAW
from s30_table import inputs_of, light_y, resample
from s34_real_pma import real_geometry
from s36_mps_feasibility import digest
from s37_recipe_isolation import save_json, sidecar

from gyrorestore.operator import MotionBlur
from gyrorestore.pnp import blind_sigma, restore_pnp


def calibration_scenes(splits):
    scenes = splits["calibration"]
    assert len(scenes) == len(set(scenes)) == 10
    assert not set(scenes) & (set(splits["monitor"]) | set(splits["sealed"]))
    return scenes


@torch.no_grad()
def prepare_real(out):
    from s50_joint_finetune import native

    splits = Path("reports/gbr-splits.json")
    scenes = calibration_scenes(json.loads(splits.read_text()))
    k = np.asarray(K_S22, np.float64).copy()
    k[:2] /= 4
    items, provenance = [], []
    for scene in scenes:
        cache = out / f"real-{scene}.pt"
        if cache.exists():
            from s47_joint_native import verified

            items.append(verified(cache))
            continue
        meta, y = load(PREP, scene, torch.device("cpu"))
        raw_path = RAW / scene / "gyro.txt"
        rows = [r.split() for r in raw_path.read_text().splitlines() if r.strip()]
        g = real_geometry(
            [int(r[0]) for r in rows],
            [[float(v) for v in r[1:4]] for r in rows],
            meta["times_ns"],
            AXES,
            k,
        )
        item = dict(scene=scene, case=None, box=(0, 0), y=y, geometry=g)
        zero = native(item, torch.zeros(10))
        anchor = b6_field(meta, torch.device("cpu"))[None]
        err = float((zero - anchor).abs().max())
        item.update(native_zero=zero, native_anchor=anchor)
        assert torch.equal(native(item, torch.zeros(10)), anchor)
        light = light_y(y.permute(1, 2, 0))
        cpu_op = operator(meta, AXES, tuple(y.shape[-2:]), torch.device("cpu"))[0]
        op = MotionBlur(
            cpu_op.homographies.to("mps"),
            cpu_op.weights.to("mps"),
            cpu_op.shape,
            mask=cpu_op.mask.to("mps"),
        )
        op.cache_entries = 250_000_000
        support = cpu_op.mask.numpy() & ~light
        sigma = max(blind_sigma(y.permute(1, 2, 0).numpy(), support), FLOOR)
        ym = y.to("mps")
        solved = restore_pnp(
            ym,
            op.forward,
            op.adjoint,
            lambda x, _: x,
            noise_sigma=sigma,
            mask=torch.from_numpy(support).to("mps")[None].expand_as(ym),
            stages=1,
            start_sigma=49 / 255,
            cg_steps=300,
            rtol=1e-5,
        )
        assert solved.solves[0].converged, scene
        maps = inputs_of(SimpleNamespace(y=ym, op=op, s0=solved.image, light=light)).float()
        t = (np.asarray(meta["times_ns"], np.int64) - meta["times_ns"][0]) * 1e-9
        item.update(
            inputs_h=maps,
            sigma_n=torch.tensor(sigma),
            gyro=torch.as_tensor(resample(t, np.asarray(meta["raw_rates"]) @ np.asarray(AXES).T)),
        )
        path = out / f"real-{scene}.pt"
        torch.save(item, path)
        sidecar(path)
        items.append(item)
        provenance.append(
            dict(
                scene=scene,
                parity_max=err,
                cg_converged=True,
                sources={
                    str(p): digest(p)
                    for p in [raw_path, PREP / f"{scene}.png", PREP / f"{scene}.json", splits]
                },
            )
        )
        save_json(out / "real_provenance.json", provenance)
        print("REAL PREP", scene, "parity", err, flush=True)
        del op, cpu_op, solved, ym
    return items


_METRICS = None


def metrics():
    global _METRICS
    if _METRICS is None:
        import pyiqa

        cache = Path.home() / ".cache/torch/hub/checkpoints"
        _METRICS = {
            "niqe": pyiqa.create_metric(
                "niqe_matlab",
                device="cpu",
                pretrained_model_path=str(cache / "niqe_modelparameters.mat"),
            ),
            "topiq": pyiqa.create_metric(
                "topiq_nr",
                device="cpu",
                backbone_pretrain=False,
                pretrained_model_path=str(cache / "cfanet_nr_koniq_res50-9a73138b.pth"),
            ),
        }
    return _METRICS


@torch.no_grad()
def evaluate_real(backbone, head, pma, items, arm, out):
    from s50_joint_finetune import adapted, native

    rows, keys = [], {}
    old_device = None if pma is None else next(pma.parameters()).device
    if pma is not None:
        pma.cpu()  # MPS does not implement non-divisible adaptive pooling.
    (out / "strips").mkdir(exist_ok=True)
    for item in items:
        scene = item["scene"]
        f0 = native(item, torch.zeros(10))
        f = f0 if head is None else adapted(head, pma, item)[0]
        x = backbone(item["y"][None], f, f, 100)[0]
        pix = encode(x)
        path = out / f"{scene}_{arm}.png"
        Image.fromarray(pix).save(path)
        sidecar(path)
        tt = torch.from_numpy(pix).permute(2, 0, 1)[None].float() / 255
        row = dict(
            scene=scene,
            arm=arm,
            field_delta=float((f - f0).abs().mean()),
            **{k: float(metric(tt)) for k, metric in metrics().items()},
        )
        for ref in ["published", "backbone"] if arm == "joint" else ["published"]:
            if arm == ref:
                continue
            baseline = np.asarray(Image.open(out / f"{scene}_{ref}.png"))
            row[f"diff_{ref}_mean_255"] = float(np.abs(pix.astype(float) - baseline).mean())
            order = [ref, arm]
            random.Random(f"s50-{arm}-{ref}-{scene}").shuffle(order)
            images = {ref: baseline, arm: pix}
            strip = np.concatenate([encode(item["y"])] + [images[a] for a in order], axis=1)
            Image.fromarray(strip).save(out / "strips" / f"{arm}-{ref}-{scene}.png")
            keys[f"{arm}-{ref}-{scene}"] = order
        rows.append(row)
        save_json(out / f"{arm}_real_rows.json", rows)
        save_json(out / f"{arm}_blind_keys.json", keys)
        print("REAL EVAL", arm, scene, row, flush=True)
    if pma is not None:
        pma.to(old_device)
    return rows
