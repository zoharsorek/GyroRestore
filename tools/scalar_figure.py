"""Render identical observation-selected crops for the three scalar-control examples."""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from evaluate import read_rgb
from paper_results import crop_strip, display


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path, help="GyroBlur-Synth test folder")
    parser.add_argument("visuals", type=Path, help="scalar_source.py test output visuals directory")
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    labels = ["Observation", "GDN initializer", "Single gain", "Pre-tree hybrid", "Sharp target"]
    cases = (117, 384, 505)
    fig, axes = plt.subplots(len(cases), len(labels), figsize=(10.5, 5.2), layout="constrained")
    for row, case in enumerate(cases):
        name = f"{case:06d}"
        paths = [
            args.dataset / "avg_blur" / (name + ".png"),
            *(
                args.visuals / name / (arm + ".png")
                for arm in ("initializer", "scalar", "pre_tree")
            ),
            args.dataset / "sharp" / (name + ".png"),
        ]
        strip = np.asarray(crop_strip([display(read_rgb(path)) for path in paths]))
        for col, label in enumerate(labels):
            ax = axes[row, col]
            ax.imshow(strip[:, 196 * col : 196 * col + 192], interpolation="nearest")
            ax.set(xticks=[], yticks=[])
            ax.spines[:].set_visible(False)
            if row == 0:
                ax.set_title(label)
            if col == 0:
                ax.set_ylabel(name)
    fig.savefig(args.output, dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    main()
