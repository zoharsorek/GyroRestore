# GyroBlur-Synth training intake — initial acquisition record

**Update, 14 September:** all 64 frozen candidates (192 assets) are now verified.
See the [complete inventory](../reports/protocol011-training-intake-complete.json) and
[completed validation stage](completed-validation-stage.md) for the later controlled
experiments. The partial counts below are retained as the original acquisition history.

**37 complete training examples, plus two partial examples, are verified on the SSD.**
They contain 39 sharp images, 38 blurred images and 37 saturation masks: 114 verified
1280×720 PNG assets. No training or controlled restoration experiment has run yet.
The earlier progress estimate of 38 complete examples was corrected by the inventory:
one of those examples lacks its saturation mask, and another has only its sharp image.

## What was acquired and frozen

The full raw training gyro contains 39,116 samples. The downloaded training index file
contains 14,600 entries; every proposed 11-sample slice passes bounds checks under the
existing zero-based interpretation. There are only 1,519 distinct starting positions.
Many images therefore reuse motion, which must be accounted for in split construction.

The authors report 14,600 training pairs, but the currently accessible public listings
expose 5,500 sharp, blurred and saturation-mask files, named 000001 through 005500.
The normal public folder page also did not expose later filenames. This does not establish
whether the release is incomplete or the listing is truncated. Full-release coverage is
unresolved; the 14,600-line index file does not prove that all images were downloaded.

[Protocol 011](../protocols/011-training-data-development.md), committed as `61f7aff`
before image inspection, selects 64 intake candidates evenly across the visible ID range:
`1 + floor(i*5499/63)` for i=0..63. The exact remote IDs are frozen in the
[pilot selection](../reports/protocol011-pilot-selection.json). This is an acquisition
pilot, not the full training set or a validation split. Failed candidates are not replaced.

Automated public file retrieval failed after 114 successful assets. A normal signed-in
browser could still display one missing saturation mask; browser-assisted bulk download
was not completed. This is not a claim that the files are inaccessible to the user. Transfers stopped after the
errors; partial files are not counted as valid assets. Completing the frozen pilot needs
78 more assets. There are 27 incomplete candidate cases, including the two partial cases.
The entire training release requires a verified full listing or an accessible full copy.

Assets are stored under:

```text
/Volumes/PortableSSD/Zohar Research/benchmarks/GyroBlur-Synth/
  gyro_train.txt
  train/
    GyroBlur-Synth_train_starting_point.txt
    sharp/
    avg_blur/
    sat_mask/
```

[Verified inventory](../reports/protocol011-training-intake.json) records every candidate,
missing assets, checksums, pixel hashes, image properties and gyro windows.
[Acquisition summary](../reports/protocol011-acquisition.json).

## How these assets will be used

Use training sharp images and training gyro to make controlled observations with known
motion and noise. First test the exact discrete operator; separately test approximation
against a denser independent renderer. Those tracks must not be mislabeled as identical.
Then introduce gyro noise, timing offsets and temporal approximation individually.
Use the released training blurred images as a separate synthesis-pipeline check.

The original training pipeline adds saturation and camera noise at training time. Its
stored blurred images are not equivalent to the already processed test images. Apply
and record the published synthesis recipe before claiming a comparable degradation.
The public generator supplies clean motion fields; it does not publish the exact gyro
perturbation routine. Do not silently replace that missing routine with an invented one.

Sources: [authors' training-data instructions](https://github.com/hmyang0727/GyroDeblurNet#download),
[pinned training implementation](https://github.com/hmyang0727/GyroDeblurNet/blob/ff8beec5d0af6e8e132bbff1db19ce46247ce869/train.py).

## Split and validation status

No exact pixel duplicates were found among the 39 downloaded sharp images. This does
not rule out neighboring video frames or different views of the same scene. Numeric
filenames do not identify the original 4KRD scenes. The frozen 64 candidate gyro windows
have nine overlapping pairs, including a shared endpoint as overlap. These pairs are
recorded even for candidates whose images have not downloaded yet.

An independent train/validation split is **not yet established**. We need source-scene
lineage or a documented conservative grouping review, together with nonoverlapping motion
groups, before freezing assignments. The official test set stays out of all tuning.
The trained original GyroDeblurNet itself has already seen its training split; evaluating
it here would be an in-training-domain diagnostic, not an independent evaluation of it.

The protocol fixes the initial numerical gates, matched-case quality gate, and gyro-error,
timing-offset and temporal-resolution grids. Its matched-case engineering gate is at
least one declared fixed baseline improving mean PSNR by >=1 dB and mean SSIM by >=0,
with finite outputs and all data solves converged. It is not a SOTA threshold.
Signal-dependent noise, saturation and moving-object experiments still require complete
synthesis/severity amendments before implementation. Independent grouping and a fixed
sample size precede confidence intervals. No such later experiment is claimed complete.

## What remains to proceed

1. Resume the missing fixed-pilot assets when public transfers work, or use a local copy.
2. Resolve listing coverage and source-scene provenance; freeze scene/motion groups and
   exact train/validation assignments without looking at restoration results.
3. Run the preregistered matched-case numerical and quality checks, then the first
   one-factor mismatch grids. Retain negative results before proposing any training.

The reusable intake validator has dedicated tests for complete/missing/corrupt images,
pixel duplicates, overlapping motion windows and invalid manifests. **379 tests pass**,
with 100% first-party statement/branch coverage, including published-weight checks.
Lint and formatting pass. [Software validation](../reports/protocol011-software-validation.json).
