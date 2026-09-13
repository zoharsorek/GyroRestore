# Reproduce the controlled natural-image diagnostics

Read [Protocol 012](../protocols/012-natural-image-feasibility.md) and
[Protocol 013](../protocols/013-degradation-feasibility.md) before running. These are
four-image and two-image exploratory diagnostics, not independent validation or training.
They use entire 1280×720 images and common valid support, including center/periphery scores.

The frozen selection contains absolute SSD paths and input hashes. On another computer,
copy it, change only asset paths and record the new manifest hash. Obtain the hash-pinned
IRCNN and DRUNet weights in [setup](../docs/getting-started.md). Use fresh output directories.
The API is intentionally small; the dedicated tests cover these experiment runners.

From the repository root, using the project's Python environment:

```python
from gyrorestore.natural_feasibility import run

report = run(
    "reports/protocol012-selection.json",
    "/Volumes/PortableSSD/Zohar Research/benchmarks/GyroBlur-Synth/gyro_train.txt",
    "/path/to/ircnn_gray.pth",
    "/path/to/drunet_gray.pth",
    "/path/to/new-natural-run",
    device="mps",
)
```

The matched grid runs first. Only a passing baseline gate enables the four gyro/timing
mismatches. Every case retains convergence diagnostics and any failure with input fallback.
Use the completed report itself as the gate record for the second experiment:

```python
from gyrorestore.degradation_feasibility import run

report = run(
    "reports/protocol012-selection.json",
    "/Volumes/PortableSSD/Zohar Research/benchmarks/GyroBlur-Synth/gyro_train.txt",
    "/path/to/new-natural-run/report.json",
    "/path/to/ircnn_gray.pth",
    "/path/to/new-degradation-run",
    device="mps",
)
```

The archived execution started Protocol 013 using the separately archived matched-gate
record after all twelve matched rows completed; its gate hash therefore differs from a
later execution using the full Protocol 012 report. Both preserve the same acceptance rule.

129-pose full-image solves are much slower than nine-pose solves. Concurrent GPU jobs make
wall times unsuitable for controlled method comparisons. The archived experiments use
native MPS without changing solver tolerances or learning any parameters.
