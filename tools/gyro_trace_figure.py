"""Plot the reference gyro record for GyroBlur-Synth test frame 117."""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("output_pdf", type=Path)
    args = parser.parse_args()
    starts = np.loadtxt(args.dataset / "test/GyroBlur-Synth_test_starting_point.txt", dtype=int)
    record = np.loadtxt(args.dataset / "gyro_test.txt", skiprows=int(starts[116]), max_rows=11)
    times = (record[:, 0] - record[0, 0]) * 1e-6
    assert len(times) == 11 and np.all(np.diff(times) > 0)
    plt.rcParams.update({"font.size": 6.3, "pdf.fonttype": 42})
    fig, ax = plt.subplots(figsize=(1.23, 0.95), layout="constrained")
    for col, (axis, color, style) in enumerate(
        zip("xyz", ["#176660", "#53498a", "#a64f24"], ["-", "--", "-."], strict=True), 1
    ):
        ax.plot(
            times,
            record[:, col],
            style,
            color=color,
            marker=".",
            markersize=3,
            linewidth=1,
            label=rf"$\omega_{axis}$",
        )
    ax.set(xlabel="Time (ms)", ylabel="Rate (rad/s)", xlim=(0, times[-1]))
    ax.legend(
        ncol=3,
        frameon=False,
        loc="lower center",
        bbox_to_anchor=(0.5, 0.96),
        handlelength=0.75,
        columnspacing=0.45,
        handletextpad=0.25,
    )
    ax.spines[["right", "top"]].set_visible(False)
    fig.savefig(args.output_pdf)


if __name__ == "__main__":
    main()
