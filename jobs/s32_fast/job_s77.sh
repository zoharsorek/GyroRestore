#!/usr/bin/env bash
# 019 §77 E2 (and its smoke): the crossover sweep on a Mac-uploaded pack, no Drive. launch.json gives
# the part ("part": "i/n"), an optional cell/case subset and the step timeout. JOB_DONE always ends the log.
fail() { echo "STEP_FAIL $1 $(date +%T)"; echo JOB_DONE; exit 1; }
nvidia-smi --query-gpu=name,memory.total --format=csv > /content/gpu.txt
cd /content && sha256sum -c code.sha || fail code_sha
bash bootstrap.sh && echo ENV_READY || fail bootstrap
cd /content/repo && OUT=/content/out && mkdir -p $OUT && cp /content/commit.txt /content/gpu.txt $OUT/
echo "COMMIT $(cat /content/commit.txt)"; RUN=".venv/bin/python -u"
C() { python3 -c "import json; print(json.load(open('/content/launch.json')).get('$1', ''))"; }
V=$($RUN -c "import numpy, torch; print(numpy.__version__, torch.__version__)"); echo "VERSIONS $V"
[ "${V%% *}" = "$(C numpy)" ] || fail "numpy_${V%% *}_vs_$(C numpy)"
$RUN examples/s77_sweep.py --help > /dev/null && echo PREFLIGHT_OK || fail preflight
echo "STEP sweep $(date +%T)"
timeout $(python3 -c "import json; print(json.load(open('/content/launch.json'))['timeouts_min']['sweep'])")m \
  $RUN examples/s77_sweep.py run --pack /content/pack.pt --out $OUT --device cuda --part "$(C part)" \
  --cells "$(C cells)" --cases "$(C cases)" $([ "$(C save_y)" = True ] && echo --save-y) --drunet /root/thesis/weights/drunet_color.pth --gdn /content/gdn.pt \
  > $OUT/sweep.log 2>&1 && grep -q RUN_DONE $OUT/sweep.log || echo "STEP_FAIL sweep $(date +%T)"
grep -c PROGRESS $OUT/sweep.log | sed 's/^/ROWS /'; echo "STEP done $(date +%T)"; echo JOB_DONE
