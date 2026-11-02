#!/usr/bin/env bash
# 019 §32 val baselines (accf0bb pre-registration): chain step 500, identity, true operator, GyroDeblurNet
# B6-fair and clean-gyro on the 102 val-monitor frames. Eval only. JOB_DONE always ends the log.
source /content/prelude.sh
echo "STEP baselines $(date +%T)"
timeout 40m $RUN examples/s32_val_baselines.py --frames /content/frames --gyro /content/gyro \
  --ckpt /content/last.ckpt --gdn /content/gdn.pt --out $OUT/baselines > $OUT/baselines.log 2>&1 || fail baselines
grep -q BASELINES_DONE $OUT/baselines.log || fail baselines_done
echo "STEP done $(date +%T)"; echo JOB_DONE
