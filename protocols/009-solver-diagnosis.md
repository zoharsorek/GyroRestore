# Protocol 009 — diagnose convergence on development fixtures

Specified before this study, 13 September 2026. Do not change Protocol 008's results or
use its image quality to choose solver settings. No training or benchmark retuning here.

1. Use independently rendered procedural examples with seeds 91000, 91001, 91002 and
   full sizes 16, 64, 128. Keep noise sigma .01, existing gyro noise and 129 rendering
   samples. Construct the reconstruction operator from the original gyro generator.
2. Diagnose the first HQS data solve at the original first-stage rho, multiplied by
   1, 1.1982462406158447 (previous learned first stage), or 4 (previous shared control).
   Keep the initial image and RHS fixed across caps 100, 300, 1000. Evaluate true
   relative residual, iterations, finite output and wall time, not sharp-image PSNR.
3. On 16x16 fixtures construct an independent dense blur matrix using SciPy bilinear
   interpolation and the same fixed geometry/support. Require its action to agree with
   our operator within 1e-10 in float64. Compare our CG to SciPy CG at the same tolerance;
   check direct-solve agreement and exact eigenvalue condition number. Evaluate SciPy
   Jacobi-preconditioned CG using the exact diagonal of the dense normal matrix.
4. On larger fixtures compare CPU float32, CPU float64 and MPS float32 at rtol=1e-5,
   atol=1e-10. Report all failures; do not loosen tolerance. A candidate larger cap is
   the smallest declared cap meeting the true residual gate on every development solve.
   This is a necessary first-stage diagnostic, not validation of all eight HQS stages.
5. Do not replace the production solver with a preconditioner unless independent
   solution/gradient equivalence and a measured iteration/runtime benefit justify it.
   Jacobi success on tiny dense matrices alone does not establish scalable performance.
6. Preserve code/source hashes and all rows. A subsequent full-stage development gate
   and a dated Protocol008 amendment must precede any different-budget benchmark run.

CG stopping and preconditioning reference: the official SciPy cg documentation,
https://docs.scipy.org/doc/scipy/reference/generated/scipy.sparse.linalg.cg.html.

## Full-stage gate, declared after first-stage diagnosis and before execution

Run seeds 91000–91002 at full 128×128 extent, noise .01, the same original-generator
operator and independent observation renderer, on native MPS float32. Compare caps
100 and 300 at unchanged rtol=1e-5 for all eight stages of frozen IRCNN fixed,
shared multiplier 4, previously frozen learned multipliers, and frozen DRUNet/DPIR.
Accept cap300 as a development candidate only if all 12 restorations finish with
finite images and every data solve converges. Retain failures at both caps. Inspect
no sharp-reference quality metric for selection. This gate does not demonstrate
convergence at 1280×720 or authorize a benchmark budget change by itself.
