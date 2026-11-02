#!/usr/bin/env bash
# 019 §33 GPU timing smoke: (1) the pinned eval at step 0 (GyroDeblurNet full frame vs window, §32 masks
# asserted: auditor M1a/S4); (2) arm B and (3) arm A, 40 train steps each at batch 8 plus the 102-frame
# val (step time, set-build share, data_wait, peak memory: auditor S1/S3). An arm's failure is logged and
# the job goes on; on OOM the arm is retried once at batch 4, 20 steps (auditor F3). Timeouts come from
# launch.json's timeouts_min, which launch.py sums into the guard order (F1); each arm's CostGuard cap sits
# below its timeout (F2). JOB_DONE always ends the log.
nvidia-smi --query-gpu=name,memory.total --format=csv > /content/gpu.txt; nproc > /content/nproc.txt
source /content/prelude.sh
cp /content/gpu.txt /content/nproc.txt $OUT/
T() { python3 -c "import json; print(json.load(open('/content/launch.json'))['timeouts_min']['$1'])"; }
DATA=("paths.frames=/content/frames" "paths.gyro=/content/gyro" "model.gdn_checkpoint=/content/gdn.pt")
echo "STEP eval_step0 $(date +%T)"
timeout $(T eval)m $RUN examples/s33_eval.py --frames /content/frames --gyro /content/gyro \
  --chain-ckpt /content/last.ckpt --gdn /content/gdn.pt --baselines /content/rows.jsonl \
  --out $OUT/eval_step0 > $OUT/eval_step0.log 2>&1 && grep -q EVAL_DONE $OUT/eval_step0.log \
  || echo "STEP_FAIL eval_step0 $(date +%T)"
arm() {  # arm, tag, timeout (min), cap (units, < timeout at 1.7 u/h), extra overrides...
  local a=$1 tag=$2 t=$3 cap=$4; shift 4
  echo "STEP $tag $(date +%T)"
  timeout ${t}m $RUN -m gyrorestore.training.run -c gyrorestore.training.configs.s33.kset:timing_$a \
    -d $OUT/$tag --device cuda --ckpt /content/last.ckpt --override "${DATA[@]}" \
    "training.cost_cap={\"units\": $cap, \"units_per_hour\": 1.7, \"gate_step\": 15}" "$@" \
    > $OUT/$tag.log 2>&1
}
for a in b a; do
  arm $a arm_$a $(T arm_$a) 0.25 && continue
  echo "STEP_FAIL arm_$a $(date +%T)"
  if grep -qi "out of memory" $OUT/arm_$a.log; then  # once at batch 4: 80 frames × 2 = 40 steps × 4
    arm $a arm_${a}_b4 $(T arm_${a}_retry) 0.2 data.train.batch_size=4 data.train.batch_sampler.batch=4 \
      data.train.params.frames=80 || echo "STEP_FAIL arm_${a}_b4 $(date +%T)"
  fi
done
echo "STEP done $(date +%T)"; echo JOB_DONE
