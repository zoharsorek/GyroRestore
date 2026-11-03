#!/usr/bin/env bash
# 019 §33 pilot, one arm per L4 (launch.json "arm": a | b): train the arm (500 frames × 2 windows × 4
# epochs, effective batch 8; arm A 4 × accumulate 2, auditor Q2) under a CostGuard cap below its timeout,
# then the pinned s33_eval.py on its last.ckpt (102 frames, full frame + window, §32 masks asserted).
# The eval panels go into one tar so the pull is one download. JOB_DONE always ends the log.
nvidia-smi --query-gpu=name,memory.total --format=csv > /content/gpu.txt; nproc > /content/nproc.txt
source /content/prelude.sh
cp /content/gpu.txt /content/nproc.txt $OUT/
J() { python3 -c "import json; c = json.load(open('/content/launch.json')); print(eval('c$1'))"; }
A=$(J '["arm"]'); CAP=$(J '["cap_units"]')
echo "STEP arm_$A $(date +%T)"
timeout $(J '["timeouts_min"]["train"]')m $RUN -m gyrorestore.training.run \
  -c gyrorestore.training.configs.s33.kset:arm_$A -d $OUT/arm_$A --device cuda --ckpt /content/last.ckpt \
  --override paths.frames=/content/frames paths.gyro=/content/gyro model.gdn_checkpoint=/content/gdn.pt \
  "training.cost_cap={\"units\": $CAP, \"units_per_hour\": 1.7, \"gate_step\": 15}" \
  > $OUT/arm_$A.log 2>&1 || echo "STEP_FAIL arm_$A $(date +%T)"
CKPT=$OUT/arm_$A/checkpoints/last.ckpt
if [ -f $CKPT ]; then
  echo "STEP eval_$A $(date +%T)"
  timeout $(J '["timeouts_min"]["eval"]')m $RUN examples/s33_eval.py --frames /content/frames \
    --gyro /content/gyro --chain-ckpt /content/last.ckpt --gdn /content/gdn.pt \
    --baselines /content/rows.jsonl --out $OUT/eval_$A --ckpt $CKPT \
    --config gyrorestore.training.configs.s33.kset:arm_$A > $OUT/eval_$A.log 2>&1 \
    && grep -q EVAL_DONE $OUT/eval_$A.log || echo "STEP_FAIL eval_$A $(date +%T)"
  [ -d $OUT/eval_$A/panels ] && tar -cf $OUT/eval_$A/panels.tar -C $OUT/eval_$A panels \
    && rm -r $OUT/eval_$A/panels
fi
# one file per image folder: the arm A pull (3 Nov) was still fetching ~400 val PNGs one by one when
# the VM released, and missed the eval summary
[ -d $OUT/arm_$A/val_images ] && tar -cf $OUT/arm_$A/val_images.tar -C $OUT/arm_$A val_images \
  && rm -r $OUT/arm_$A/val_images
echo "STEP done $(date +%T)"; echo JOB_DONE
