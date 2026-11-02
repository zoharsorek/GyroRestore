#!/usr/bin/env bash
# 019 §32 fast iteration on one L4: data from Drive → verify → env → e2e:fast from scratch, RESUMED from the epoch-1 checkpoint (step 125) after the watcher's false stall stop.
# Each stage's CostGuard gate must pass (gate.json "failed" empty); JOB_DONE always ends the log.
fail() { echo "STEP_FAIL $1 $(date +%T)"; echo JOB_DONE; exit 1; }
D=/content/drive/MyDrive/s32fast; cd /content
# data (frames, gyro) from Drive, uploaded once; code (repo.tar, commit.txt, code.sha) uploaded to /content by the Mac
echo "STEP copy $(date +%T)"; cp $D/frames_*.tar $D/gyro.tar $D/packs.sha /content/ || fail copy
[ "$(grep -cE ' (frames_[0-9]+|gyro)\.tar$' packs.sha)" = 5 ] || fail packs_count
grep -E " (frames_[0-9]+|gyro)\.tar$" packs.sha | sha256sum -c || fail packs_sha
sha256sum -c code.sha || fail code_sha
mkdir -p frames gyro && for t in frames_*.tar; do tar -xf $t -C frames || fail untar; done && tar -xf gyro.tar -C gyro || fail gyro
n=$(ls frames/*_frames_*.pt | wc -l); [ "$n" = 602 ] || fail "frame_count_$n"
(cd frames && for f in *_frames_*.pt; do echo "$(cat $f.sha256 | cut -c1-64)  $f"; done | sha256sum -c --quiet) || fail frame_sha
echo "FRAMES_OK $n"
bash bootstrap.sh && echo ENV_READY || fail bootstrap
cd /content/repo && OUT=/content/out && mkdir -p $OUT && cp /content/commit.txt $OUT/; echo "COMMIT $(cat /content/commit.txt)"
RUN=".venv/bin/python -u -m gyrorestore.training.run"
gate_ok() { .venv/bin/python -c "import json,sys; g=json.load(open('$1')); sys.exit(1 if g['failed'] else 0)"; }
echo "STEP e2e_resume $(date +%T)"
(cd /content && echo "3f97063837dc5ab443c695c0c1a00e8d651b2f44aeb27a5c58fb198ac9ca39bc  last.ckpt" | sha256sum -c) || fail resume_sha  # the step-125 checkpoint
.venv/bin/python -c "import torch; w=torch.load('/content/last.ckpt', map_location='cpu', weights_only=False)['callbacks']['AuxWeightCalibration']['weights']['recipe_mse']; print('AUX_RESTORED', w); assert w == 0.00671873870483409" || fail aux_weight
timeout 130m $RUN -c gyrorestore.training.configs.s32.e2e:fast -d $OUT/e2e --device cuda --resume --ckpt /content/last.ckpt \
  --override paths.frames=/content/frames paths.gyro=/content/gyro \
  'training.cost_cap={"units": 3.4, "units_per_hour": 1.7, "gate_step": 150}' > $OUT/e2e.log 2>&1 || fail e2e
gate_ok $OUT/e2e/gate.json || fail e2e_gate
echo "STEP done $(date +%T)"; echo JOB_DONE
