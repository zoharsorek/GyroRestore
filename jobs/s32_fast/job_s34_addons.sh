#!/usr/bin/env bash
# 019 §34 add-on analysis (pre-registered 3890be5), forward only: (2) s34_real_pma.py, the §33 arm B
# PMA add-on ± its OIS term vs GyroDeblurNet on the 20 R20 scenes (blind keys); (3) s34_drone.py,
# 6 seeded drone frames (visual only, uninterpretable). Import preflight after the pyiqa install.
nvidia-smi --query-gpu=name,memory.total --format=csv > /content/gpu.txt; nproc > /content/nproc.txt
source /content/prelude.sh
export MPLBACKEND=Agg  # pyiqa pulls matplotlib; Colab exports its inline backend (3 Nov)
cp /content/gpu.txt /content/nproc.txt $OUT/
T() { python3 -c "import json; print(json.load(open('/content/launch.json'))['timeouts_min']['$1'])"; }
mkdir -p /content/r20 /content/drone_in && tar -xf /content/r20.tar -C /content/r20 \
  && tar -xf /content/drone.tar -C /content/drone_in || { echo "STEP_FAIL untar $(date +%T)"; echo JOB_DONE; exit 1; }
uv pip install -q --python .venv/bin/python pyiqa==0.1.16 && echo PYIQA_INSTALLED || echo PYIQA_INSTALL_FAIL
$RUN examples/s34_real_pma.py --help >/dev/null && $RUN examples/s34_drone.py --help >/dev/null \
  && $RUN -c "import pyiqa" && echo PREFLIGHT_OK || { echo "STEP_FAIL preflight $(date +%T)"; echo JOB_DONE; exit 1; }
echo "STEP real_pma $(date +%T)"
R20_PREP=/content/r20/prep R20_RAW=/content/r20/raw timeout $(T real_pma)m $RUN examples/s34_real_pma.py \
  --ckpt /content/pma.ckpt --gdn /content/gdn.pt --out $OUT/real_pma --device cuda > $OUT/real_pma.log 2>&1 \
  && grep -q REAL_PMA_DONE $OUT/real_pma.log || echo "STEP_FAIL real_pma $(date +%T)"
echo "STEP drone $(date +%T)"
DRONE_ROOT=/content/drone_in/drone timeout $(T drone)m $RUN examples/s34_drone.py --chain-ckpt /content/last.ckpt \
  --pma-ckpt /content/pma.ckpt --gdn /content/gdn.pt --out $OUT/drone --device cuda > $OUT/drone.log 2>&1 \
  && grep -q DRONE_DONE $OUT/drone.log || echo "STEP_FAIL drone $(date +%T)"
[ -d $OUT/real_pma ] && (cd $OUT/real_pma && tar -cf images.tar *.png strips && rm -r *.png strips)
echo "STEP done $(date +%T)"; echo JOB_DONE
