# Protocol 007 — IRCNN baseline and parameter-only HQS pilot

Specified before implementation and training, 13 September 2026. Honor the CVPR-only
starting-method requirement with IRCNN (CVPR 2017), using the authors' PyTorch release
in cszn/DPIR revision 15bca3fcc1f3cc51a1f99ccf027691e278c19354. Preserve reused source
verbatim and the MIT notice. Keep the existing DPIR and prior result records intact.

## Acceptance before training

1. Strictly load the published grayscale IRCNN bank. Compare selected original denoisers
   and a declared eight-stage fixed schedule with independently executed upstream code
   on compatible uniform circular blur: CPU max absolute error <=1e-6. Eight stages is
   our declared fixed-depth adaptation, not a reproduction of the paper's full benchmark.
2. Use original architecture/weights. Freeze each selected stage denoiser separately;
   do not mutate one network's weights midway through a differentiable forward pass.
3. Define rho_t = rho_base_t * exp(log(4)*tanh(theta_t)). At theta=0, require output
   parity with the fixed schedule within 1e-6 on CPU. Learn only theta (eight scalars).
   Keep denoiser indices, noise schedule, physics, image scale and stage count fixed.
4. Check derivatives through CG and frozen CNNs against centered finite differences
   (relative error <=1e-3 on float64 well-conditioned fixtures). Frozen weights must
   remain byte-identical; all active penalty parameters must receive finite gradients.
   Compare CPU/MPS output <=1e-4 and penalty gradients <=1e-3 absolute on a declared
   small published-weight fixture. Refuse global MPS fallback. Stop training if an
   executed data solve is nonconverged, gradients/output are nonfinite or invariants fail.

## Bounded first learning run: controlled feasibility, not public benchmark training

Public image/motion group manifests are not yet audited. Do not train on the previously
inspected official test sample or claim random public frames are independent scenes.
For the first runnable paired experiment use the existing independently rendered
continuous-texture generator at 32x32, noise sigma .01 and render_samples=129. Replace
its reconstruction operator with the original GyroDeblurNet motion generator using
its measured gyro and exposure .01..05 s. The forward renderer stays independent.

Freeze train seeds 71000..71007, validation 72000..72003 and evaluation 73000..73003;
these are disjoint procedural draws, not real scene diversity. Eight HQS stages,
CG <=100 iterations at rtol=1e-5; Adam lr=.03, 8 epochs, batch size one, fixed cyclic
sample order, no augmentation, seed 7007. Select lowest mean validation MSE, including
the unchanged epoch-zero checkpoint. Train on MPS if the preceding gates pass.
Record source/config/checkpoint hashes, scalar gradients, losses, solve counts and
actual runtime. Store only scalars/optimizer state; denoiser weights remain external.

Controls: fixed schedule; one shared multiplier selected from [.25,.5,1,2,4] on the
same validation split; trained per-stage schedule; existing spatial DPIR with the same
operator/stages/noise/CG budget. Evaluate selected models only after validation selection.
Also evaluate selected IRCNN with identity/no-motion and shuffled measured-gyro operators;
score the same frozen common spatial mask and preserve case IDs. No statistical
superiority, real-image generalization, LPIPS or near-SOTA claim from these four examples.
Report MSE/PSNR/SSIM, failures, iterations/operator calls and timing. A negative result
is acceptable; do not enlarge the training budget or change seeds after seeing it.

Save resume state and test interruption equivalence on CPU. MPS resume is permitted
without a claim of bitwise device determinism. Early stopping means the declared budget
or a numerical failure, not hand-selected favorable evaluation output.

Finally apply fixed and selected learned IRCNN to the same Protocol 006 real crop,
frame 1 of capture120113, keeping its provisional assumptions. Do not tune with that
image or label reblur consistency as sharp recovery. This remains a transfer smoke.
The full paired-image training/benchmark step still requires Protocol 002 Freeze A.

## Numerical implementation correction before optimizer updates

The initial baseline check stopped before training: seed 72001's sixth data solve
terminated after 15 iterations with true residual 0.00015377 versus a threshold of
0.00015372. CPU and MPS both reproduced this recurrence-roundoff issue. Correct CG to
verify its true residual before termination and restart from that residual using the
remaining original budget. The threshold, 100-iteration limit, seeds and training budget
are unchanged. A separate 16x16 SPD linear-system regression test covers premature
float32 convergence. No trained/test quality outcome motivated this correction.
For original FFT parity, use CPU float64 and CG rtol=1e-10 to isolate formula equivalence;
the actual learning run retains its specified float32 rtol=1e-5.
