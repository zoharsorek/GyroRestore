# GyroRestore

**Gyro-guided, spatially varying image deblurring with published baselines and validation before implementation.**

The current baseline uses the official **[GyroDeblurNet (CVPR 2025)](https://hmyang0727.github.io/GyroDeblurNet/)** motion generator. Its source is copied verbatim, pinned and checksum-tested. We connect its camera motion to non-blind HQS restoration with the original **IRCNN (CVPR 2017)** prior, retaining **DPIR/DRUNet** as a comparison. The complete, unmodified GyroDeblurNet network is a separate end-to-end competitor.

**Research status:** implemented baseline integration, not a new paper or SOTA result. Native CPU/MPS inference and MPS training of eight IRCNN stage penalties work. One official test image has been evaluated; the full 640-image benchmark and physical SSD-camera validation remain pending. A [real SSD capture smoke](docs/real-capture-smoke.md) has also passed with explicitly provisional calibration assumptions. IRCNN supplies the conference-published baseline; DPIR is a TPAMI journal comparator. The first [parameter-learning pilot](docs/ircnn-parameter-learning.md) is complete: DPIR and shared-scalar IRCNN both beat learned per-stage IRCNN on four procedural evaluation pairs. Public-dataset learning and a novelty claim remain pending.

```mermaid
flowchart LR
    G[Gyro + calibrated clocks, axes, intrinsics, exposure] --> C[Official GyroDeblurNet motion generator]
    C --> F[16-channel camera motion field]
    C --> H[Nine camera poses]
    H --> A[Physical blur operator A and exact adjoint]
    A --> D[Non-blind HQS: data solve + frozen IRCNN]
    B[Blurred image] --> D
    D --> R[Restored image + mask + diagnostics]
    F --> N[Original GyroDeblurNet network]
    B --> N
    N --> E[Separate RGB baseline output]
```

## Reproduce the published RGB baseline

Python 3.11–3.13; dependencies are pinned in `uv.lock`. Keep recordings and weights outside Git.

```bash
export UV_PROJECT_ENVIRONMENT=.venv-research
uv sync --frozen --extra dev

# This obtains the exact source and the checkpoint already contained in that revision.
git clone https://github.com/hmyang0727/GyroDeblurNet.git /path/to/GyroDeblurNet
git -C /path/to/GyroDeblurNet checkout ff8beec5d0af6e8e132bbff1db19ce46247ce869

# Download the official GyroBlur-Synth test assets from the authors' README.
# Expected folders: avg_blur/*.png, sharp/*.png, camera_motion_field/*.npy.
uv run gyrorestore prepare-gyroblur --root /path/to/GyroBlur-Synth/test --output test-manifest.json
uv run gyrorestore gyrodeblur --manifest test-manifest.json \
  --checkpoint /path/to/GyroDeblurNet/ckpt_gyroblur_synth_epoch_300.pt \
  --device mps --output runs/gyroblur-test
```

Use `--device cpu` on other machines. `prepare-gyroblur` requires 640 matching IDs by default. An explicit `--expected-count 1` permits a **subset smoke run**, not a benchmark claim. Moveable manifests may use relative paths; preparation records absolute paths and SHA256. Output directories cannot be overwritten.

The evaluator streams images, saves float predictions and per-ID scores, and reads references only after inference. Prediction failures retain their IDs and receive blurred-input fallback scores. It uses the authors' RGB clip → multiply by 255 → truncate-to-byte PSNR/SSIM convention, with no display gamma before scoring. No automatic MPS fallback, resizing, tiling or grayscale-to-RGB adaptation is applied by the network wrapper.

## Run the two-component physical pipeline

```bash
uv run gyrorestore intake --root /path/to/capture --calibration calibration.json \
  --identity identity.json --output calibrated-manifest.json
uv run gyrorestore restore --root /path/to/capture --manifest calibrated-manifest.json \
  --frame-id 7 --motion-source gyrodeblurnet --method dpir \
  --checkpoint /path/to/drunet_gray.pth --device mps --output runs/frame7
```

Use the [author's DRUNet grayscale checkpoint](https://github.com/cszn/KAIR/releases/download/v1.0/drunet_gray.pth); its hash is checked. This path consumes calibrated grayscale TIFFs and preserves the original sensor data. It saves the CMF, point-motion homographies, unclipped restored TIFF, preview, fixed mask and solver diagnostics. Unknown calibration is rejected; the existing SSD captures currently lack accepted physical calibration evidence.

For execution before physical calibration, `smoke-real` provides the separate [Protocol 006 path](docs/real-capture-smoke.md), preserving the main eligibility checks.

The interface supplies the upstream generator's missing starting index, camera matrix and image grid. For other exposure durations, it explicitly resamples gyro to 11 points before the original eight-increment embedding. Nine inverse point-motion poses and trapezoidal weights define our physical operator. This adaptation is documented and tested; resampling does not add sensor information. See [integration details](docs/gyrodeblurnet-integration.md) for assumptions and [the data registry](configs/data-registry.json) for all six acquisition regimes.

## Measured evidence

| Check | Observed result | Scope |
|---|---|---|
| CMF against separately executed original generator | 0 px maximum difference | Controlled crop/gyro fixture |
| Published checkpoint vs direct upstream CPU call | 0 maximum difference | 64×64 RGB fixture |
| Native MPS vs CPU, published checkpoint | 1.13×10⁻⁶ maximum difference | Same fixture; no fallback |
| Official test image `000001`, 1280×720 | 28.4731 dB PSNR; 0.802558 SSIM; no failure | One sample; **not the 640-image average** |
| Physical operator → released DRUNet | Eight stages exercised | Procedural connectivity check |

Machine-readable records: [source/checkpoint parity](reports/gyrodeblurnet-integration.json), [official one-image smoke](reports/gyrodeblurnet-official-smoke.json), [physical bridge](reports/gyrodeblurnet-dpir-bridge.json). Quality improvement, novelty and near-SOTA remain unestablished.

## Parameter learning and next research stage

[IRCNN implementation and measured results](docs/ircnn-parameter-learning.md) documents
the completed MPS pilot, upstream parity, controls and real-capture transfer. The training
command is `gyrorestore learn-penalties`; only eight stage penalties are trainable.

[Component 2 selection](docs/component2-selection.md) compares established non-blind
methods and defines the proposed parameter-only unfolding experiment with frozen priors.

[Paired-data learning and real-camera deployment](docs/paired-to-real-strategy.md) assigns
GyroBlur-Synth to full-pipeline supervision, other paired datasets to appropriate prior/
image-only roles, and the SSD recordings to separate deployment checks. Training starts
after the data splits, baseline reproduction, objective and budget are frozen.

## Tests and repository map

```bash
uv run ruff check .
uv run ruff format --check .
uv run pytest --cov=gyrorestore --cov-report=term-missing
uv run python -m build
# Optional published-weight integration, including native MPS when available:
GYRODEBLUR_CHECKPOINT=/path/to/ckpt_gyroblur_synth_epoch_300.pt \
  uv run pytest tests/test_gyrodeblur.py -q
```

Every first-party production module has a dedicated test and [written justification](docs/code-map.md). CI is configured for lint, formatting, tests, **100% first-party statement/branch coverage**, and wheel/source packaging. Untouched upstream code is excluded from that coverage claim and instead checked for byte integrity and behavior. The full training scripts are preserved as reference source; their original training environment, data perturbations and training results have not been reproduced.

| Location | Purpose |
|---|---|
| `src/gyrorestore/_vendor/gyrodeblurnet/` | Unmodified upstream files and per-file provenance |
| `src/gyrorestore/{gyrodeblur,motion_field,published_run}.py` | Minimal source, sensor and evaluation adapters |
| `src/gyrorestore/{operator,pnp,drunet}.py` | Exact discrete physics, non-blind solve, published image prior |
| `protocols/` | Prospective acceptance criteria, including [Protocol 005](protocols/005-gyrodeblurnet-integration.md) committed before integration |
| `configs/`, `manifests/` | Source/asset eligibility and data contracts |
| `tests/`, `reports/` | Dedicated tests, reference fixtures and measured results |
| `docs/` | [Design](docs/design.md), [data/benchmarks](docs/data-and-benchmarks.md), [prior experiments](docs/verification.md), [reuse terms](docs/licensing.md) |

The earlier `demo`, `evaluate`, `study`, and `validate-physics` commands remain available for procedural controls. They do not reproduce a published benchmark. Original emails, research documents and `version_0` remain local and outside version control.

## Attribution

Cite Yang et al., *Gyro-based Neural Single Image Deblurring*, CVPR 2025, and Zhang et al., *Plug-and-Play Image Restoration with Deep Denoiser Prior*, TPAMI. Software metadata is in `CITATION.cff`; it does not claim a thesis publication. All original upstream notices are preserved. Reuse evidence is recorded separately for code, weights and data; no license grant is invented where the upstream release supplies none. The repository's original code remains rights-reserved pending the owner's distribution-license choice.
