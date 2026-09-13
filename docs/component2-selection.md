# Component 2: established baseline and parameter-only unfolding

**Execution update:** see [the completed IRCNN/MPS pilot](ircnn-parameter-learning.md) for implementation and results. The assessment below is preserved as the pre-implementation rationale.

Recommendation, 13 September 2026. This is a method-selection assessment, not a new
implementation or training result. The research authority is the July 22 image-restoration
PDF, particularly section 3 and references 10–12. The similarly named TeX is an unrelated
MPC proposal and is not the source for this decision.

## Current component

DPIR is an established published plug-and-play restoration method: HQS alternates a
physical data solve with a pretrained DRUNet denoiser. The proposal explicitly cites it
as reference 10. Our implementation retains the published prior and schedule but replaces
the uniform-convolution FFT solve with a masked spatial operator/CG solve. Thus the
correct name is a spatial DPIR adaptation, not an unchanged official deblurring result.
[Authors' implementation](https://github.com/cszn/DPIR).

The current real smoke used frozen weights and a fixed eight-stage schedule. It did not
learn algorithmic parameters from our paired data. The older compact learned prior is
also distinct from a parameter-only experiment with a frozen published denoiser.

## Alternatives and fit

| Method | Publication | Assessment for this proposal |
|---|---|---|
| IRCNN with HQS | CVPR 2017 | Best conservative conference-only starting point: explicit data updates and pretrained denoisers. Preserve the operator/adjoint interface and learn stage penalties first. This is a different denoiser within the same HQS family. |
| DPIR with DRUNet | TPAMI | Best practical continuation of the integrated code; keep as a published control. A top journal, but does not satisfy the earlier literal conference-only rule. No matched-data quality advantage over IRCNN has been established here. |
| Nan–Ji kernel/model-uncertainty deconvolution | CVPR 2020 | Strong second-stage candidate, explicitly cited as reference 12. Unrolls a total-least-squares formulation for imperfect kernels. A supplied spatial operator and physically constrained gyro errors would require a documented adaptation. |
| Deep Wiener Deconvolution | NeurIPS 2020 | Useful non-blind comparison connecting Wiener inversion with learned features. Its convolutional deconvolution structure is a less direct fit for an arbitrary spatial operator; adapting it is more than training a few solver parameters. |

Primary sources: [IRCNN paper](https://openaccess.thecvf.com/content_cvpr_2017/html/Zhang_Learning_Deep_CNN_CVPR_2017_paper.html),
[Nan–Ji paper](https://openaccess.thecvf.com/content_CVPR_2020/html/Nan_Deep_Learning_for_Handling_Kernelmodel_Uncertainty_in_Image_Deconvolution_CVPR_2020_paper.html),
[Deep Wiener paper](https://proceedings.neurips.cc/paper/2020/hash/0b8aff0438617c055eb55f0ba5d226fa-Abstract.html).
The IRCNN authors link their PyTorch implementation to the DPIR repository, whose
`main_dpir_deblur.py` includes an IRCNN path. Reuse that implementation rather than
inventing another network. Its bank of noise-specific denoisers has discrete selection;
keep selection fixed for the first parameter-learning experiment.

## The smallest faithful learning experiment

Interpret “train fixed parameters” as learning quantities previously chosen by hand,
then freezing the learned stage-wise values at deployment. Keep the gyro operator and
pretrained denoiser weights fixed. Unroll a fixed number of HQS stages and train one
positive, bounded penalty multiplier per stage, initialized to reproduce the fixed
baseline. Eight stages would introduce eight learned scalars; the depth is an experiment
choice, not a claim that eight stages reproduce original IRCNN's evaluation schedule.

For fixed valid mask M, each stage uses

    (Aᵀ M A + rho_t I) x_(t+1) = Aᵀ M y + rho_t z_t
    z_(t+1) = D_frozen(x_(t+1); fixed stage denoiser/noise setting)

The penalty controls how strongly the image must fit the measurement versus remain near
the current prior estimate. Train it on paired images by differentiating reconstruction
loss through the solve and denoiser. Later ablations may learn denoising strengths or
bounded relaxation, then fine-tune the denoiser as a separate, larger intervention.
Do not mix those changes in the first test or assume positive penalties prove PnP convergence.

The current `pnp.py` and `drunet.py` wrappers explicitly disable gradients and convert
schedule values to ordinary numbers. They are inference baselines, not a ready-made
training path. A separate differentiable adapter must preserve gradients with respect
to inputs while keeping denoiser weights frozen. Gradient checks and baseline-initialization
parity are required before paired training; do not modify verbatim upstream source.

## Measurements before implementation

- On independent small known-operator cases, require baseline-initialization parity and
  finite-difference agreement for learned penalties. Keep mask and solve conventions fixed.
- Compare published/fixed, validation-tuned shared scalar, and learned per-stage schedules
  using identical pairs, operators, denoiser weights and bounded tuning budgets. Report
  PSNR/SSIM and pinned LPIPS when available, plus actual operator calls, runtime and failures.
- Separate same-depth quality from matched-compute quality. Evaluate nominal and perturbed
  gyro/calibration, and prove the correct-gyro advantage using the existing control protocol.
- Select parameters using paired training/development data; freeze them before final test
  and local deployment. The unpaired 120113 capture cannot alone supervise sharp recovery.

Learning PnP parameters is already prior art: [Tuning-free PnP, ICML 2020](https://proceedings.mlr.press/v119/wei20b.html)
learns parameter-selection policies. It is relevant precedent, not an already reproduced
non-blind deblurring baseline in our repository. Parameter learning by itself is not a
novelty claim; the thesis must establish the value of spatial gyro physics, constrained
mismatch handling, or a measured quality–computation benefit against strong controls.

Given the existing conference-only instruction, the recommended next baseline is
IRCNN/HQS, with the integrated DPIR retained as a control. Nan–Ji is the next method to
assess for the proposal's uncertainty question. Baseline reproduction and the precise
training budget/splits must be fixed before implementing the learned variant.
