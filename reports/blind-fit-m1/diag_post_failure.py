"""M1 post-failure diagnostic (descriptive, S dev case 2 only, uses its sharp image):
does the M1 perturbation change the blur (oracle floor) and the restoration?"""
import json, math, sys
from pathlib import Path
import numpy as np, torch
from PIL import Image
sys.path.insert(0, "examples")
import blind_fit, gate_g, u018_pilot
from gyrorestore.benchmark import gyroblur_metrics
root, device, case = Path("data/GyroBlur-Synth"), torch.device("mps"), 2
starts = [int(v) for v in (root / "train/GyroBlur-Synth_train_starting_point.txt").read_text().split()]
rows = [l.split() for l in (root / "gyro_train.txt").read_text().splitlines()]
stream = (np.array([int(r[0]) for r in rows], np.int64), np.array([[float(v) for v in r[1:]] for r in rows]))
sc = blind_fit.s_scene(root, case, starts, stream, u018_pilot.rsblur.matrices(), device)
_, ref, _, h, w = u018_pilot.dev_case(root, case, starts, stream, u018_pilot.rsblur.matrices())
sharp = torch.from_numpy(np.asarray(Image.open(root / f"train/sharp/{case:06d}.png").convert("RGB"), np.float32) / 255).permute(2, 0, 1).to(device)
clean = torch.from_numpy(np.asarray(Image.open(root / f"train/avg_blur/{case:06d}.png").convert("RGB"), np.float32) / 255).permute(2, 0, 1).to(device)
model = blind_fit.inner_model("../weights/drunet_color.pth", device)
truth = torch.zeros(7, dtype=torch.float64)
pert = truth.clone(); pert[0] = 0.010; pert[4] = math.radians(0.5)
out = {"dev_case_h_vs_scene": float((sc.homographies(truth, None)[0] - h).abs().max()) if sc.homographies(truth, None)[0].shape == h.shape else "shape differs"}
for name, nu in (("truth", truth), ("perturbed", pert)):
    op = sc.operator(nu, None)
    m = sc.mask[None].expand(3, -1, -1)
    with torch.no_grad():
        floor_clean = float(((op.forward(sharp) - clean)[m]).square().mean())
        floor_noisy = float(((op.forward(sharp) - sc.y)[m]).square().mean())
    x = blind_fit.restore_inner(model, sc, op, torch.ones_like(sc.mask), sc.mask)
    out[name] = {"floor_vs_clean_blur": floor_clean, "floor_vs_noisy": floor_noisy, "restored_psnr": gyroblur_metrics(x.cpu(), ref)["psnr_db"]}
print("DIAG", json.dumps(out))
