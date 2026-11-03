#!/usr/bin/env bash
# 019 §34 step 1, forward only: (1) s34_ceiling.py, GyroDeblurNet on the 102 synthetic val frames
# with its B6-fair field vs the field corrected by the TRUE recipe vs by the §32 RecipeNet;
# (2) s34_real.py, GyroDeblurNet on the 20 R20 real scenes with its released real field vs the
# RecipeNet-corrected one (NR metrics + a blind gallery). Panels and strips are tarred. JOB_DONE
# always ends the log.
nvidia-smi --query-gpu=name,memory.total --format=csv > /content/gpu.txt; nproc > /content/nproc.txt
source /content/prelude.sh
export MPLBACKEND=Agg  # pyiqa pulls matplotlib; Colab exports its inline backend, which it rejects (3 Nov)
cp /content/gpu.txt /content/nproc.txt $OUT/
T() { python3 -c "import json; print(json.load(open('/content/launch.json'))['timeouts_min']['$1'])"; }
mkdir -p /content/r20 && tar -xf /content/r20.tar -C /content/r20 || echo "STEP_FAIL r20_untar $(date +%T)"
uv pip install -q --python .venv/bin/python pyiqa==0.1.16 && echo PYIQA_INSTALLED || echo PYIQA_INSTALL_FAIL
# import preflight in the VM's own env (auditor, 3 Nov: the Mac had neither pyiqa nor Colab's MPLBACKEND,
# so an import crash cost a whole run); --help runs after every import in both scripts
$RUN examples/s34_ceiling.py --help >/dev/null && $RUN examples/s34_real.py --help >/dev/null \
  && $RUN -c "import pyiqa" && echo PREFLIGHT_OK || { echo "STEP_FAIL preflight $(date +%T)"; echo JOB_DONE; exit 1; }
echo "STEP ceiling $(date +%T)"
timeout $(T ceiling)m $RUN examples/s34_ceiling.py --frames /content/frames --gyro /content/gyro \
  --chain-ckpt /content/last.ckpt --gdn /content/gdn.pt --baselines /content/rows.jsonl \
  --out $OUT/ceiling > $OUT/ceiling.log 2>&1 && grep -q EVAL_DONE $OUT/ceiling.log \
  || echo "STEP_FAIL ceiling $(date +%T)"
echo "STEP real $(date +%T)"
R20_PREP=/content/r20/prep R20_RAW=/content/r20/raw timeout $(T real)m $RUN examples/s34_real.py \
  --chain-ckpt /content/last.ckpt --gdn /content/gdn.pt --out $OUT/real > $OUT/real.log 2>&1 \
  && grep -q REAL_DONE $OUT/real.log || echo "STEP_FAIL real $(date +%T)"
[ -d $OUT/ceiling/panels ] && tar -cf $OUT/ceiling/panels.tar -C $OUT/ceiling panels && rm -r $OUT/ceiling/panels
[ -d $OUT/real ] && (cd $OUT/real && tar -cf images.tar *.png strips && rm -r *.png strips)
echo "STEP done $(date +%T)"; echo JOB_DONE
