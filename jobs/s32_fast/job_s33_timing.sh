#!/usr/bin/env bash
# 019 §33 GPU timing smoke: (1) the pinned eval at step 0 (GyroDeblurNet full frame vs window, §32 masks
# asserted: auditor M1a/S4); (2) arm B and (3) arm A, 40 train steps each at batch 8 plus the 102-frame
# val (step time, set-build share, data_wait, peak memory: auditor S1/S3). JOB_DONE always ends the log.
source /content/prelude.sh
CAP='training.cost_cap={"units": 0.5, "units_per_hour": 1.7, "gate_step": 30}'
DATA=("paths.frames=/content/frames" "paths.gyro=/content/gyro" "model.gdn_checkpoint=/content/gdn.pt")
echo "STEP eval_step0 $(date +%T)"
timeout 15m $RUN examples/s33_eval.py --frames /content/frames --gyro /content/gyro \
  --chain-ckpt /content/last.ckpt --gdn /content/gdn.pt --baselines /content/rows.jsonl \
  --out $OUT/eval_step0 > $OUT/eval_step0.log 2>&1 || fail eval_step0
grep -q EVAL_DONE $OUT/eval_step0.log || fail eval_done
for arm in b a; do
  echo "STEP arm_$arm $(date +%T)"
  timeout 12m $RUN -m gyrorestore.training.run -c gyrorestore.training.configs.s33.kset:timing_$arm \
    -d $OUT/arm_$arm --device cuda --ckpt /content/last.ckpt --override "${DATA[@]}" "$CAP" \
    > $OUT/arm_$arm.log 2>&1 || fail arm_$arm
done
nvidia-smi --query-gpu=name,memory.total --format=csv > $OUT/gpu.txt; nproc > $OUT/nproc.txt
echo "STEP done $(date +%T)"; echo JOB_DONE
