#!/usr/bin/env bash
# 019 §34 step 3, arm D (pre-registered): RecipeNet + PMA kernel set into the frozen GDN's native field
# under a CostGuard cap, then s34_ceiling.py --no-ois (102 synthetic frames) and s34_real.py --no-ois
# (R20 blind gallery) with its checkpoint. Import preflight after the pyiqa install. JOB_DONE always ends.
nvidia-smi --query-gpu=name,memory.total --format=csv > /content/gpu.txt; nproc > /content/nproc.txt
source /content/prelude.sh
export MPLBACKEND=Agg
cp /content/gpu.txt /content/nproc.txt $OUT/
J() { python3 -c "import json; c = json.load(open('/content/launch.json')); print(eval('c$1'))"; }
mkdir -p /content/r20 && tar -xf /content/r20.tar -C /content/r20 || { echo "STEP_FAIL untar $(date +%T)"; echo JOB_DONE; exit 1; }
uv pip install -q --python .venv/bin/python pyiqa==0.1.16 && echo PYIQA_INSTALLED || echo PYIQA_INSTALL_FAIL
$RUN examples/s34_ceiling.py --help >/dev/null && $RUN examples/s34_real.py --help >/dev/null \
  && $RUN -c "import pyiqa, gyrorestore.training.run" && echo PREFLIGHT_OK || { echo "STEP_FAIL preflight $(date +%T)"; echo JOB_DONE; exit 1; }
echo "STEP arm_d $(date +%T)"
timeout $(J '["timeouts_min"]["train"]')m $RUN -m gyrorestore.training.run -c gyrorestore.training.configs.s33.kset:arm_d \
  -d $OUT/arm_d --device cuda --ckpt /content/last.ckpt \
  --override paths.frames=/content/frames paths.gyro=/content/gyro model.gdn_checkpoint=/content/gdn.pt \
  "training.cost_cap={\"units\": $(J '["cap_units"]'), \"units_per_hour\": 1.7, \"gate_step\": 15}" \
  > $OUT/arm_d.log 2>&1 || echo "STEP_FAIL arm_d $(date +%T)"
CKPT=$OUT/arm_d/checkpoints/last.ckpt
if [ -f $CKPT ]; then
  echo "STEP ceiling $(date +%T)"
  timeout $(J '["timeouts_min"]["ceiling"]')m $RUN examples/s34_ceiling.py --frames /content/frames --gyro /content/gyro \
    --chain-ckpt /content/last.ckpt --model-ckpt $CKPT --gdn /content/gdn.pt --baselines /content/rows.jsonl --out $OUT/ceiling --no-ois \
    > $OUT/ceiling.log 2>&1 && grep -q EVAL_DONE $OUT/ceiling.log || echo "STEP_FAIL ceiling $(date +%T)"
  echo "STEP real $(date +%T)"
  R20_PREP=/content/r20/prep R20_RAW=/content/r20/raw timeout $(J '["timeouts_min"]["real"]')m $RUN examples/s34_real.py \
    --chain-ckpt /content/last.ckpt --model-ckpt $CKPT --gdn /content/gdn.pt --out $OUT/real --no-ois > $OUT/real.log 2>&1 \
    && grep -q REAL_DONE $OUT/real.log || echo "STEP_FAIL real $(date +%T)"
fi
[ -d $OUT/ceiling/panels ] && tar -cf $OUT/ceiling/panels.tar -C $OUT/ceiling panels && rm -r $OUT/ceiling/panels
[ -d $OUT/real ] && (cd $OUT/real && tar -cf images.tar *.png strips && rm -r *.png strips)
[ -d $OUT/arm_d/val_images ] && tar -cf $OUT/arm_d/val_images.tar -C $OUT/arm_d val_images && rm -r $OUT/arm_d/val_images
echo "STEP done $(date +%T)"; echo JOB_DONE
