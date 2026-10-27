#!/usr/bin/env python3
"""019 §30/§31 gate 1c data: predictor inputs for V1 calibration frames 9–20 (1-based;
picks[8:20] of reports/v1-a2-calibration.json), on the A2 operator (t_d +5 ms,
v1_t1.operator_at). Same maps as s30_table.inputs_of: ×4 [y γ, r0 = Hᵀ(H s0 − y) at the 1-step
early stop, PSF length, light_y, valid] + blind σ_n + the e1 σ_u + gyro 3×64 (camera-frame rates
over the exposure, as H uses them).
These frames informed A2 and the §26 t_d range: gate 1c on them is "dev, range-informed".

    python examples/s30_v1_inputs.py --root V1CAL_DIR --out DIR [--device cuda]
"""

import argparse
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).parent))
import gamma_wrap  # noqa: E402
import gate_g  # noqa: E402
import r27_refiner as r27  # noqa: E402
import s30_table as tab  # noqa: E402
from head_cache import write  # noqa: E402
from v1_t1 import CENTRE_MS, operator_at  # noqa: E402

from gyrorestore.benchmark import gyrodvd_metrics  # noqa: E402

PICKS = Path("reports/v1-a2-calibration.json")
FIRST, LAST = 8, 20  # 0-based slice: calibration frames 9–20


def picks():
    return json.loads(PICKS.read_text())["frames"][FIRST:LAST]


def v1_case(pick, root, dru, device, op_fn=None):
    """One V1 frame on the A2 operator (or `op_fn(frame)`, e.g. H′): the s30_table frame fields."""
    folder = Path(root) / "GyroVD_Syn_train" / pick["video"]
    frame = gate_g.Frame(folder, pick["index"], device)
    op = operator_at(frame, CENTRE_MS) if op_fn is None else op_fn(frame)
    light = tab.light_y(frame.y.permute(1, 2, 0).cpu())
    support = op.mask.cpu().numpy() & ~light
    y = frame.y.float().contiguous()
    sigma_n = max(tab.blind_sigma(y.permute(1, 2, 0).cpu().numpy(), support), tab.FLOOR)
    _, _, s0, _ = r27.e1_solve(y, op, support, dru)
    return SimpleNamespace(frame=frame, folder=folder, index=pick["index"], op=op, light=light,
                           support=support, y=y, sigma_n=sigma_n, s0=s0)  # fmt: skip


def gyro_v1(frame, t_ms=CENTRE_MS):
    """Camera-frame rates over the exposure at the A2 clock offset (geometry's nuisance[0])."""
    q = np.linspace(frame.start, frame.end, tab.GYRO_STEPS) + t_ms / 1000
    t, rates = frame.times.numpy(), (frame.rates @ frame.align.T).numpy()
    return np.stack([np.interp(q, t, rates[:, a]) for a in range(3)]).astype(np.float32)


def restore(case, dru, s, c):
    """The 1-stage pipeline at (σ s/255, uniform weight c) via gamma_wrap.dpir (restore_pnp); at
    (49, 1) this is v1_t1's e1 arm. Returns V1 PSNR on sRGB bytes."""
    weight = None if c >= 1 else torch.full_like(case.y[:1], c)
    x, _ = gamma_wrap.dpir(case.y, case.op, case.support, dru, False, stages=1,
                           start_sigma=s / 255, data_weight=weight)  # fmt: skip
    reference = gate_g.stored_reference(case.folder, case.index)
    return gyrodvd_metrics(gate_g.srgb_bytes(x), reference)["psnr_db"]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    device = torch.device(args.device)
    dru = tab.drunet_on(device)
    rows = []
    for pick in picks():
        case = v1_case(pick, args.root, dru, device)
        f = SimpleNamespace(y=case.y, op=case.op, s0=case.s0, light=case.light)
        name = f"{pick['video']}:{pick['index']}"
        rows.append({
            "video": pick["video"], "index": pick["index"], "case": name,
            "inputs": tab.inputs_of(f), "gyro": gyro_v1(case.frame), "sigma_n": case.sigma_n,
            "sigma_u_e1": r27.scalar_sigma_u(case.s0, 49 / 255),
        })  # fmt: skip
        print("V1", rows[-1]["case"], flush=True)
    args.out.mkdir(parents=True, exist_ok=True)
    write(rows, args.out / "v1cal_000.pt")
    print("V1_INPUTS_DONE", len(rows), flush=True)


if __name__ == "__main__":
    main()
