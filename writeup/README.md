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
| Measured σ per density, 40 training pairs | `reports/sigma-sweep-nine.json` → `floors` (carried forward from stage one of `examples/derive_sigma.py`) |
| Discrepancy sweeps, both densities, multiplier 64 at each | `reports/sigma-sweep-nine.json`, `reports/sigma-sweep-dense.json` |
| Spacing table, 30 cases, superseded selection | `reports/spacing-selection.json` |
| H_cmf vs H_gyro on test, −12.20% (mean of per-case ratios), CI [−17.51%, −6.89%], reversed in 7 of 40 cases | `reports/operator-provenance.json` |
| Intrinsic variants, ours best on 24 of 40; path deviation predicts disagreement at ρ 0.639; residual common-mode fraction 0.815 against a 0.447 isotropic reference | `reports/operator-provenance.json` → `summary` |
| Residual 9.5% / 12.4% below the noise floor | `protocols/013-degradation-feasibility.md`, appended note |

When a number changes, change it here too — or the document becomes the thing that
disagrees with the artifacts.

Every path in this table must be **tracked in git**. `runs/` is gitignored, so a row
pointing there resolves on one machine and nowhere else — which is the same failure as
citing a gitignored planning document. `tests/test_repository.py::test_writeup_artifact_citations_are_tracked` enforces it.

## The other half: claims that describe code

The table above traces numbers, and numbers copied out of a report will always match the
report — that agreement is guaranteed by where they came from and carries no information.
Every error found in the first review pass was in the other category: prose and equations
describing the implementation, which nothing traces and which match only if someone opens
the source. Walk these before sending the document anywhere.

| Structural claim in `status.tex` | Defined in | Expected there |
|---|---|---|
| Forward operator applies the **inverse** point homography, `K R⁻¹ K⁻¹` | `src/gyrorestore/motion_field.py:78` | `np.linalg.inv(poses)` |
| Trapezoidal exposure weights, endpoints halved then normalised | `src/gyrorestore/motion_field.py:76` | `weights[[0, -1]] = 0.5` |
| Pose resampling is Slerp through the rotations, odd counts only | `src/gyrorestore/motion_field.py:84` | `def resample` |
| CMF is **half-resolution** `H/2 × W/2 × 16` | `src/gyrorestore/cmf_operator.py:17` | `field.shape[-1] != 16` |
| CMF pixel grid is stepped by two | `src/gyrorestore/cmf_operator.py:25` | `np.mgrid[:h, :w] * 2` |
| Nine positions, re-origined by subtracting index 4 (exposure midpoint) | `src/gyrorestore/cmf_operator.py:29` | `offsets -= offsets[:, 4:5]` |
| σ sets the data-term weight, in the constructor not the forward pass | `src/gyrorestore/penalty.py:20` | `schedule(noise_sigma` |
| σ also sets the denoiser ladder `{λₖ}` | `src/gyrorestore/pnp.py:17` | `def schedule(noise_sigma` |
| Non-convergence raises rather than returning a budget-limited result | `src/gyrorestore/penalty.py:85` | `did not converge` |
| Learned penalty scale is bounded to (1/4, 4) by `tanh` | `src/gyrorestore/penalty.py:56` | `math.log(4) * torch.tanh` |
| `UnrolledRestorer`'s beta is a softplus, unbounded above | `src/gyrorestore/model.py:65` | `F.softplus(self.raw_beta` |
| Adjoint is exact, tested against an independent matrix | `tests/test_operator.py:38` | `def test_forward_transpose_against_independent_matrix` |

`tests/test_repository.py::test_writeup_source_anchors_still_point_at_what_they_claim`
walks this table and fails if any referenced line stops containing its token, so it
cannot rot into confidently pointing at the wrong code. Each token must also be
**unique in its file** — otherwise a drifted anchor could slide onto a coincidentally
matching neighbour and pass while pointing at the wrong line, which is the failure the
table exists to prevent, surviving its own guard.

Two tables rather than one because the asymmetry is otherwise invisible: a reader seeing
only the first reasonably concludes the document has been checked against its sources —
and it has, for the half where checking could not fail.
