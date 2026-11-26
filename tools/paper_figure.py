import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

root = Path(__file__).resolve().parents[1]


def delta(ds, case, a, b, m, split=None):
    arms = {}
    for r in csv.DictReader(open(root / "benchmarks" / ("gyroblur-" + ds + ".csv"))):
        if split and r["split"] != split:
            continue
        arms.setdefault(r["method"], {})[r[case]] = float(r[m])
    return np.array([v - arms[b][i] for i, v in arms[a].items()])


s = delta("synth", "frame", "selected", "gdn", "psnr")
x = delta("real", "scene", "selected", "gdn_filtered", "topiq", "sealed")
y = -delta("real", "scene", "selected", "gdn_filtered", "niqe", "sealed")
print(np.percentile(s, [10, 50, 90]), sum((x > 0) & (y > 0)))
plt.rcParams.update({"font.size": 8, "pdf.fonttype": 42})
fig, (a, b) = plt.subplots(1, 2, figsize=(6.75, 2.0), layout="constrained")
a.hist(s, bins=27, color="#2e6972")
a.axvline(0, color="black", lw=0.8)
a.axvline(s.mean(), color="#984714", lw=1.5, ls="--", label=f"Mean {s.mean():+.3f} dB")
a.legend(frameon=False, fontsize=7)
a.set(title="Synthetic · 640 frames", xlabel="Hybrid − GDN, PSNR (dB)", ylabel="Frames")
b.axhline(0, color=".45", lw=0.8)
b.axvline(0, color=".45", lw=0.8)
b.scatter(x, y, s=10, c=np.where((x > 0) & (y > 0), "#2e6972", "#706c68"))
b.set(
    title="Real · 69 held-out scenes, matched finish",
    xlabel="Hybrid − GDN, TOPIQ",
    ylabel="GDN − hybrid, NIQE",
)
for ax in (a, b):
    ax.spines[["top", "right"]].set_visible(False)
fig.savefig(root / "paper/figures/paired-cvpr.pdf")
