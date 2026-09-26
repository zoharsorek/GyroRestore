# Experiment scripts

Each script states its rule in its docstring, and that rule was committed before the script's
first run. Results are summarised in the [progress record](../docs/PROGRESS.md). All
GyroBlur-Synth experiments use the training split only. Run them from the repository root
after [setup](../docs/getting-started.md).

| Script | Question | Report |
|---|---|---|
| `fetch_gyroblur.py` | Download and verify GyroBlur-Synth assets | — |
| `path_alignment.py` | Our SO(3) H vs the released generator, forward floor | `reports/path-alignment.json` |
| `forward_ablation.py` | Attribute the gain: integration, stream context, colour space, light-source exclusion | `reports/forward-ablation.json` |
| `zero_shot_count.py` | Pose count from our own H vs the borrowed count | `reports/zero-shot-count.json` |
| `sigma_noisy.py` | Data-term σ with RSBlur noise | `reports/sigma-noisy.json` |
| `h_restoration_check.py` | Old H vs new H under a fixed DPIR restorer | `reports/h-restoration-check.json` |
| `cg_cap_check.py` | Does a 300-step CG cap fix stage-1 non-convergence? | `reports/cg-cap-check.json` |
| `blind_axes.py` | Zero-shot camera–IMU axis mapping from blurred images | `reports/blind-axes.json` |
| `error_budget.py` | Forward-floor cost of each physical error source | `reports/error-budget.json` |
| `regime_headroom.py` | Could a gyro-regime classifier choose a better H? | `reports/regime-headroom.json` |
| `axis_timing_gate.py` | Drone (bonus): axis mapping and timing from frame registration | `reports/axis-timing-gate/` |

Typical invocation:

```bash
uv run --frozen python examples/path_alignment.py --root data/GyroBlur-Synth --limit 40
uv run --frozen python examples/h_restoration_check.py --root data/GyroBlur-Synth \
  --checkpoint /path/to/drunet_gray.pth --limit 16 --device mps
```
