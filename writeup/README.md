# Writeup

`status.tex` is the running status report: what is complete, what the current open line
is, and what remains before Protocol 002's primary hypothesis can be tested. It is a
status document, not a thesis chapter — it makes no near-SOTA claim and marks every
exploratory finding as such.

It is plain `article` with TikZ; there is no local LaTeX toolchain on this machine, so it
has not been compiled here. Either upload it to Overleaf, or:

```bash
brew install tectonic
tectonic writeup/status.tex        # writes status.pdf beside it
```

Every number in it traces to a committed artifact:

| Claim | Source |
|---|---|
| 640 cases at 27.2759 dB / 0.780203 SSIM | `docs/completed-validation-stage.md` |
| Protocol 014, −2.234 dB, CI [−2.850, −1.618] | `reports/protocol014-uncertainty-comparison.json` |
| Measured σ per density, 40 training pairs | `runs/sigma.json` (stage one of `examples/derive_sigma.py`) |
| Spacing table, 30 cases, superseded selection | `reports/spacing-selection.json` |
| Residual 9.5% / 12.4% below the noise floor | `protocols/013-degradation-feasibility.md`, appended note |

When a number changes, change it here too — or the document becomes the thing that
disagrees with the artifacts.

## The other half: claims that describe code

The table above traces numbers, and numbers copied out of a report will always match the
report — that agreement is guaranteed by where they came from and carries no information.
Every error found in the first review pass was in the other category: prose and equations
describing the implementation, which nothing traces and which match only if someone opens
the source. Walk these before sending the document anywhere.

| Structural claim in `status.tex` | Defined in |
|---|---|
| Forward operator applies the **inverse** point homography, `K R⁻¹ K⁻¹` | `src/gyrorestore/motion_field.py:78` (`MotionField.operator`) |
| Trapezoidal exposure weights, endpoints halved then normalised | `src/gyrorestore/motion_field.py:76` |
| Pose resampling is Slerp through the rotations, odd counts only | `src/gyrorestore/motion_field.py:84` (`resample`) |
| CMF is **half-resolution** `H/2 × W/2 × 16`, pixel grid stepped by two | `src/gyrorestore/cmf_operator.py:17,25` (`decode`) |
| Nine positions, re-origined by subtracting index 4 (exposure midpoint) | `src/gyrorestore/cmf_operator.py:28-29` |
| σ sets both the data-term weight and the denoiser ladder `{λₖ}` | `src/gyrorestore/penalty.py:29` and `pnp.py:17` (`schedule`) |
| Non-convergence raises rather than returning a budget-limited result | `src/gyrorestore/penalty.py:56` |
| Adjoint is exact, tested against an independent matrix | `tests/test_operator.py:38` |

Two tables rather than one because the asymmetry is otherwise invisible: a reader seeing
only the first reasonably concludes the document has been checked against its sources —
and it has, for the half where checking could not fail.
