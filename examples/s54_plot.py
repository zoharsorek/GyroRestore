#!/usr/bin/env python3
"""Export fixed-probe §54 learning curves as a standalone scientific figure."""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from s36_mps_feasibility import ROOT
from s37_recipe_isolation import sidecar


def main():
    report = json.loads(Path("reports/s54-staged-chain.json").read_text())
    fig, axes = plt.subplots(2, 2, figsize=(11, 7), constrained_layout=True)
    motion = report["motion_curves"]
    checkpoints = [
        ("published", 0),
        ("recipe", 421),
        ("recipe", 842),
        ("pma", 421),
        ("pma", 842),
        ("motion", 210),
        ("motion", 421),
    ]
    colors = dict(fit="#2674b8", development="#c56817")
    labels = ["Initial", "Recipe 1", "Recipe 2", "PMA 1", "PMA 2", "Joint ½", "Joint 1"]
    for split in colors:
        points = [motion[f"{split}/{s}/{i}"] for s, i in checkpoints]
        for ax, metric in ((axes[0, 0], "mean_delta"), (axes[0, 1], "field_mae")):
            ax.plot(
                range(len(points)),
                [r[metric] for r in points],
                "o-",
                label=split,
                color=colors[split],
            )
            ax.set_xticks(range(len(points)), labels, rotation=25, ha="right")
            ax.grid(alpha=0.2)
    axes[0, 0].axhline(0, color="gray", linewidth=0.8)
    axes[0, 0].set(
        title="Motion stages through frozen GDN", ylabel="Mean PSNR gain vs published GDN (dB)"
    )
    axes[0, 1].set(title="Motion-field calibration", ylabel="Mean absolute field error (pixels)")
    axes[0, 0].legend()
    for ax, split in zip(axes[1], ("fit", "development"), strict=True):
        for arm, style in (("full", "o-"), ("post_only", "s--")):
            steps = [0, 421, 842]
            values = [report["post_curves"][f"{split}/{arm}/{i}"]["mean_delta"] for i in steps]
            ax.plot(steps, values, style, label=arm.replace("_", " "))
        ax.axhline(0, color="gray", linewidth=0.8)
        ax.set(
            title=f"Post-stage: fixed {split} probe",
            xlabel="Post-stage updates",
            ylabel="Mean PSNR gain vs published GDN (dB)",
        )
        ax.grid(alpha=0.2)
        ax.legend()
    fig.suptitle("§54 fixed schedules — repeated development, no checkpoint selection")
    out = ROOT / "benchmarks/s54-staged-chain/learning_curves.png"
    fig.savefig(out, dpi=170)
    sidecar(out)
    plt.close(fig)


if __name__ == "__main__":
    main()
