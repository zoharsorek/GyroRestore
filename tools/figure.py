"""Plot paired benchmark changes from the release CSV files."""

import matplotlib

matplotlib.use("Agg")
import numpy as np
from matplotlib import pyplot as plt
from scorecard import BENCHMARKS, read_groups


def paired(dataset, key, a, b, metric):
    arms = read_groups(dataset, key)
    assert arms[a].keys() == arms[b].keys()
    return np.array([float(v[metric]) - float(arms[b][i][metric]) for i, v in arms[a].items()])


def main():
    fig, axes = plt.subplots(2, 2, figsize=(10, 7), layout="constrained")
    for ax, dataset, key, a, b, title in [
        (
            axes[0, 0],
            "gyroblur-synth",
            "frame",
            "selected",
            "gdn",
            "GyroBlur-Synth · selected hybrid vs GDN",
        ),
        (axes[1, 0], "gimbalblur", "scene", "hybrid", "blurry", "GimbalBlur · hybrid vs observed"),
        (axes[1, 1], "gyrovd-syn", "frame", "gdn", "blurry", "GyroVD-Syn · GDN vs observed"),
    ]:
        d = paired(dataset, key, a, b, "psnr")
        ax.hist(d, bins=25, color="#1a7888")
        ax.axvline(0, color="#353535", lw=1)
        ax.axvline(d.mean(), color="#c45e1d", ls="--", lw=2, label=f"Mean {d.mean():+.2f} dB")
        ax.set(title=title, xlabel="PSNR change (dB)", ylabel="Frames")
        ax.legend(frameon=False)
    ax = axes[0, 1]
    dx = paired("gyroblur-real", "scene", "selected", "hybrid", "topiq")
    dy = -paired("gyroblur-real", "scene", "selected", "hybrid", "niqe")
    ax.scatter(dx, dy, c=np.where((dx > 0) & (dy > 0), "#1a7888", "#c45e1d"), s=14)
    ax.axhline(0, color="#353535", lw=1)
    ax.axvline(0, color="#353535", lw=1)
    ax.set(
        title="GyroBlur-Real-S · gyro finish vs base hybrid",
        xlabel="TOPIQ increase",
        ylabel="NIQE decrease",
    )
    fig.savefig(BENCHMARKS / "paired-results.png", dpi=150)


if __name__ == "__main__":
    main()
