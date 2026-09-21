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
