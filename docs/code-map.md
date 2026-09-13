# Why each module exists

| Production module | Justification | Dedicated tests |
| --- | --- | --- |
| `data.py` | Preserve acquisition evidence and require explicit clock/event calibration. | `test_data.py`: raw nested CSV, bad records, integer precision, device ordering, exposure semantics. |
| `geometry.py` | Convert body rates and calibration into reference-pose exposure geometry. | `test_geometry.py`: analytic rotations, irregular intervals, calibration, gradients, zero motion, timing degeneracy. |
| `operator.py` | Supply the exact forward/transpose pair required by model-based optimization. | `test_operator.py`: independent dense oracle, translations, linearity, adjoint, masks, gradients, small motion at large coordinates. |
| `uncertainty.py` | Use shared physical error directions without allocating an image-sized dense covariance. | `test_uncertainty.py`: dense algebra, Gaussian normalization, diagonal control, physical sensitivities, invalid covariance. |
| `solver.py` | Solve the explicit HQS normal equations and expose convergence diagnostics. | `test_solver.py`: dense solutions/derivatives, iteration limits, zero RHS, non-SPD and invalid inputs. |
| `model.py` | Connect physical data updates with a trainable compact image prior. | `test_model.py`: fixed point, learning/parameter gradients, operator dependence, serialization, configuration. |
| `synthetic.py` | Exercise the complete research path without third-party assets or a shared blur renderer. | `test_synthetic.py`: determinism, continuous rendering convergence, independent observations, uncertainty controls. |
| `metrics.py` | Prevent hidden clipping, registration, masks, and nonstandard JSON values from changing scores. | `test_metrics.py`: hand-calculated MSE/PSNR, perfect match, fixed support, malformed inputs. |
| `experiment.py` | Make training, failures, checkpoints, and evaluation traceable and replayable. | `test_experiment.py`: disjoint seeds, protocol packaging, replay, deterministic runs, failure recording, non-overwrite. |
| `cli.py` | Provide a small executable surface for the validated workflows. | `test_cli.py`: real command parsing, train/replay, read-only capture inspection, invalid commands. |

`__init__.py` is a package docstring only. The scalar dense reference in `tests/conftest.py` is exercised by the analytic interpolation and dense-solver comparisons; it does not call the production interpolation code.

No abstract plugin system, generic trainer framework, or speculative architecture family is included. Add a component only when its experiment and dedicated acceptance test are defined.
