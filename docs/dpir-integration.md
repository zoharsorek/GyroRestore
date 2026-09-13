# Published DPIR prior integration

Protocol 003 is implemented: the project now reuses the published DRUNet architecture,
released grayscale weights and DPIR logarithmic HQS schedule. This is a spatial DPIR
adaptation, not the earlier compact CNN and not a reproduced leaderboard result.

## Evidence

- Upstream source: `cszn/DPIR@15bca3fcc1f3cc51a1f99ccf027691e278c19354`.
- The released grayscale state dictionary loads strictly: 32,638,656 parameters.
- CPU float32 output matches unmodified upstream UNetRes exactly on a deterministic
  32×40 input. The actual pretrained MPS maximum absolute difference is 1.0133e-6.
- Eight adapted iterations match the original upstream FFT data functions and schedule
  exactly on a compatible 32×40 uniform circular-blur fixture using the same pretrained
  denoiser, without augmentation/tiling. All CG solves converge. This is a component
  equivalence check, not the original full evaluation script or benchmark reproduction.
- Independent periodic FFT and masked spatial dense-equation tests pass. CI also includes
  an upstream-generated reduced-network fixture without downloading weights.
- A single declared 32×32 procedural smoke case improves PSNR from 30.0975 to 38.5637 dB;
  all eight solves converge. The case differs from Protocol 002's development screen:
  do not rank methods by comparing numbers across these experiments.
- 288 tests pass with 100% statement and branch coverage (1,405 statements, 420 branches),
  including nine actual MPS tests. Distribution tests verify that attribution and the
  reference fixture ship. Full-resolution DRUNet training/inference memory is not profiled.

Exact configuration and provenance are in [the result record](../reports/protocol003-dpir.json).
The original compact-model experiments remain historical controls. Component 1's
DeepGyro reproduction/comparison, full official DPIR evaluation and SSD physical
calibration/quality validation are still pending.

## Run on a declared calibrated grayscale frame

Download the author's `drunet_gray.pth` from the [KAIR v1.0 release](https://github.com/cszn/KAIR/releases/tag/v1.0)
to a local checkpoint directory. Expected SHA256:
`e27fb29456732c604c8ee3ac3e92ecadd2a7a4e36a8be675e92ebbf93a240de4`.
The command never downloads weights implicitly and rejects a different checksum.

```bash
export UV_PROJECT_ENVIRONMENT=.venv-research
uv run gyrorestore restore --root /path/to/capture \
  --manifest /path/to/calibrated-manifest.json --frame-id 7 \
  --method dpir --checkpoint /path/to/drunet_gray.pth \
  --steps 300 --device cpu --output runs/dpir-frame7
```

`--steps` bounds CG iterations per stage; DPIR uses eight stages. `--strength` applies
to deterministic baselines, not DPIR. The DPIR schedule uses the square root of declared
normalized read variance as its noise standard deviation. The current likelihood is
homoscedastic; signal-dependent noise and uncertainty weighting are separate adaptations.

Outputs retain scientific float TIFF, a separate clipped preview, the evaluation mask,
checkpoint identity and every solve's residual/convergence status. A completed command
does not certify convergence or physical calibration: inspect its diagnostics. Existing
uncalibrated SSD manifests still require calibration evidence before this CLI can run.

The adaptation replaces the circular FFT solve with forward/adjoint CG, keeps the
denoiser frozen and pads right/bottom by replication to a multiple of eight. It does not
implement upstream recursive tiling or alternating augmentation. These differences are
explicit rather than hidden under the original method's name. The numerical core can
accept a compatible uniform operator through `restore_pnp`; its normal equations are
unweighted, so do not substitute the older covariance-weighted beta convention.

Attribution and release-context checkpoint terms are in [licensing](licensing.md).
