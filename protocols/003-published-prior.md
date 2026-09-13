# Protocol 003: published DPIR prior integration

Declared before integration on 13 September 2026. This bounded implementation stage
does not amend Protocol 002's scientific claim thresholds.

Reference: cszn/DPIR revision `15bca3fcc1f3cc51a1f99ccf027691e278c19354`,
MIT-licensed UNetRes/DRUNet architecture and default logarithmic HQS schedule.
Use the author's released grayscale checkpoint; record its hash and source. Preserve
notices. Do not bundle downloaded weights or external test images in the package.

Acceptance before claiming integration:

1. Strictly load the released weights into the adapted fixed DRUNet architecture.
   On a deterministic 32×40 grayscale input plus noise channel, require CPU float32
   output agreement with the unmodified upstream UNetRes at max absolute error ≤1e-6.
   Test a reduced architecture fixture in CI without network downloads.
2. Match upstream default rho/sigma schedule at relative error ≤1e-6. Use normalized
   intensities and noise standard deviation; sigma is not variance. Do not silently
   substitute our noise-weighted HQS beta for DPIR's unweighted rho.
3. Before applying the spatial solver, compare matrix-free CG to an independent FFT
   solution on equivalent uniform periodic blur, with relative image error ≤1e-8
   in float64. Check every actual residual and report nonconverged solves.
4. Check spatial updates against independent dense normal equations, including masks.
   DRUNet input padding must retain original pixels and output dimensions. No output
   clipping inside the iteration. Evaluate inference only; keep checkpoint weights frozen.
5. Test checkpoint checksum rejection, malformed inputs, schedule errors and invalid
   denoiser outputs. Preserve existing CPU/MPS tests and 100% first-party coverage.
6. Execute a bounded pretrained smoke experiment on a declared procedural fixture,
   reporting input/output quality and all solver residuals. This is integration evidence,
   not reproduction of the published benchmark or evidence on the SSD recording.

Original DPIR uses a uniform circular blur and an FFT data step. Our spatial variant
changes that step and declares padding/augmentation differences. Do not label it an
unchanged DPIR reproduction. Full official dataset/checkpoint evaluation and local
calibration remain subsequent work. Component 1's prior-work comparison remains open.
