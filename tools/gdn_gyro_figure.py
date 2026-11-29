"""Plot the full-set gyro sensitivity and the preselected frame 384 illustration."""

import argparse
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from PIL import Image

LABELS = (
    ("clean", "Clean field"),
    ("noise20", "Gyro noise, 20σ"),
    ("center1000", "Center shift, ±1000 px"),
)
COLORS = {"core": "#256a85", "trees": "#a44a22"}


def gains(summary, out):
    fig, axes = plt.subplots(1, 2, figsize=(7.3, 2.9), sharey=True)
    for j, (axis, title) in enumerate(zip(axes, ("PSNR gain (dB)", "SSIM gain (×1000)"))):
        scale = 1 if j == 0 else 1000
        axis.axvline(0, lw=0.8, color="#6e777c")
        for i, (condition, _) in enumerate(LABELS):
            for method, offset, marker in (("core", 0.105, "o"), ("trees", -0.105, "s")):
                data = summary["conditions"][condition][method]["vs_gdn"]
                center = scale * data["mean"][j]
                lo, hi = scale * np.asarray(data["interval"][j])
                axis.errorbar(
                    center,
                    2 - i + offset,
                    xerr=[[center - lo], [hi - center]],
                    ms=5,
                    fmt=marker,
                    capsize=3,
                    lw=1.2,
                    color=COLORS[method],
                )
        axis.set(xlabel=title, ylim=(-0.43, 2.44))
        axis.set_yticks([2, 1, 0], labels=[name for _, name in LABELS])
        axis.grid(axis="x", alpha=0.16)
        axis.spines[["top", "right", "left"]].set_visible(False)
        axis.tick_params(axis="y", length=0)
    handles = [
        Line2D([], [], linestyle="", marker=m, color=COLORS[key], label=label)
        for key, m, label in (("core", "o", "Hybrid core"), ("trees", "s", "Hybrid + trees"))
    ]
    fig.suptitle("Paired gains over GDN with the same gyro input", x=0.57, y=0.986, fontsize=12)
    fig.legend(
        handles=handles, loc="upper center", bbox_to_anchor=(0.57, 0.91), ncol=2, frameon=False
    )
    fig.subplots_adjust(left=0.215, right=0.98, bottom=0.255, top=0.70, wspace=0.18)
    fig.text(
        0.57,
        0.025,
        "640 full-recipe frames per condition · 95% intervals from 13 gyro groups",
        ha="center",
        fontsize=8,
        color="#39474d",
    )
    fig.savefig(out, dpi=220)
    plt.close(fig)


def example(folder, out):
    fig, axs = plt.subplots(3, 4, figsize=(8.0, 4.9))
    for c, name in enumerate(("Observed", "GDN", "Hybrid + trees", "Sharp reference")):
        axs[0, c].set_title(name, fontsize=10)
    for r, (key, label) in enumerate(LABELS):
        for c, name in enumerate(("observed", key + "_gdn", key + "_trees", "sharp")):
            ax = axs[r, c]
            with Image.open(folder / (name + ".png")) as im:
                ax.imshow(im, interpolation="nearest")
            ax.set(xticks=[], yticks=[])
            for spine in ax.spines.values():
                spine.set_visible(False)
        axs[r, 0].set_ylabel(
            label.replace(", ", "\n"), fontsize=9, rotation=0, va="center", ha="right", labelpad=7
        )
    fig.suptitle("Same photograph, three gyro inputs", x=0.55, y=0.991, fontsize=13)
    fig.subplots_adjust(left=0.15, right=0.995, top=0.872, bottom=0.060, wspace=0.025, hspace=0.04)
    fig.text(
        0.57,
        0.013,
        "Frame 384 · fixed crop chosen from the blurry image · display gamma 2.2",
        ha="center",
        fontsize=8,
        color="#39474d",
    )
    fig.savefig(out, dpi=180)
    plt.close(fig)


def reblur(scores, destination):
    with scores.open() as f:
        rows = {
            (r["scene"], r["method"]): r for r in csv.DictReader(f) if r["window"] == "published"
        }
    base = sorted(i for i, m in rows if m == "gdn")
    change, quality = [], []
    for scene in base:
        initial, core = (rows[(scene, k)] for k in ("gdn", "hybrid"))
        change.append(100 * (1 - float(core["linear_huber"]) / float(initial["linear_huber"])))
        quality.append(float(core["topiq"]) - float(initial["topiq"]))
    fig, ax = plt.subplots(figsize=(3.35, 2.25), layout="constrained")
    ax.axvline(0, lw=0.7, color="#667177")
    ax.axhline(0, lw=0.7, color="#667177")
    ax.scatter(change, quality, s=10, color="#256a85", alpha=0.78, linewidths=0)
    ax.set(
        xlabel="Reduction in reblur loss (%)",
        ylabel="Change in TOPIQ",
        title="Galaxy S22 · all 99 photographs",
    )
    ax.spines[["top", "right"]].set_visible(False)
    fig.savefig(destination, dpi=220)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--shutter-scores", type=Path, help="add the real reblur diagnostic plot")
    args = parser.parse_args()
    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
    gains(json.loads((args.run / "summary.json").read_text()), args.run / "gyro-sensitivity.png")
    example(args.run / "example", args.run / "frame-384.png")
    if args.shutter_scores:
        reblur(args.shutter_scores, args.run / "real-reblur.pdf")
        reblur(args.shutter_scores, args.run / "real-reblur.png")
