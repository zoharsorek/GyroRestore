# Real capture smoke — capture_20251215_120113

Protocol 006 was committed before execution (`4c5e0e4`). Frame 1 was selected in advance,
using the native 256×256 central crop at x=832, y=472. The actual 190 ms exposure,
Mono16 TIFF and original Yost gyro recording were used. Raw hashes still match the
existing capture manifest; neither that manifest nor the recordings were modified.

**Result: passed the execution smoke.** The published GyroDeblurNet motion generator
and physical blur operator fed eight DPIR stages with the released grayscale DRUNet
checkpoint. Native MPS completed all stages with finite output; all eight data solves
converged within the fixed 100-iteration limit. The exposure had 382 bracketing samples
and a maximum device gap of 0.583 ms. Valid retained area was 97.28%. The randomized
adjoint check had zero measured discrepancy at float32 precision. Processing from motion
construction through output transfer took 3.95 s, excluding initial raw-file reading.

Model-consistency reblur RMSE changed from 0.01925 to 0.004575 on the fixed valid mask.
This is not a sharp-image quality metric. Predicted RMS blur reached 1.13 pixels under
these assumptions. The restored floating values range from 0.0448 to 1.0366; the scientific
TIFF remains unclipped, while the comparison preview clips both panels identically.

## Provisional assumptions

We used device sample spacing, rather than the repeated host arrival timestamps in the
legacy aligned CSV. The first IMU and camera host records provided approximate anchors;
camera timestamps were assumed to mark exposure start. Intrinsics came from 8 mm /
3.45 µm with a centered principal point; axes were assumed aligned, gyro bias zero,
black level zero, Mono16 scale 65535 and noise sigma 2/255. No image-based tuning or
frame reselection occurred. These are smoke assumptions, not accepted calibration.

Consequently this run does **not** validate camera/IMU synchronization, the predicted
physical blur, recovered sharp detail, NIR-domain accuracy, novelty or benchmark quality.
No PSNR, SSIM or LPIPS is reported because no accepted sharp reference exists. The
primary manifest remains `calibration_unknown`; ordinary calibrated restoration still
refuses it. A separate `smoke-real` command makes this distinction explicit.

## Reproduce

```bash
export UV_PROJECT_ENVIRONMENT=.venv-research
uv run gyrorestore smoke-real \
  --root "/Volumes/PortableSSD/Zohar Research/capture_20251215_120113" \
  --checkpoint /path/to/drunet_gray.pth --device mps --output runs/capture120113-smoke
```

Outputs: untouched crop samples, float restored TIFF, fixed mask, CMF, point homographies,
JSON diagnostics and `comparison.png` (input left, restored right; same scale).
Use a fresh output directory. The default frame/crop and numerical settings reproduce
the prescribed smoke. Dedicated tests cover clock/gap refusal, crop geometry, failure
reporting, raw preservation and the command; the machine-readable execution record is
[reports/capture120113-smoke.json](../reports/capture120113-smoke.json).
