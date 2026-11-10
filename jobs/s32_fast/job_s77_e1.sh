#!/usr/bin/env bash
# 019 §77 E1 (and its train-id smoke): the VM fetches its part's images from the public GyroBlur-Synth
# release (examples/fetch_gyroblur.py --ids), checks them against the Mac's sha list, then runs
# s77_e1.py run. No Drive. launch.json: split, part, timeouts. JOB_DONE always ends the log.
fail() { echo "STEP_FAIL $1 $(date +%T)"; echo JOB_DONE; exit 1; }
nvidia-smi --query-gpu=name,memory.total --format=csv > /content/gpu.txt
cd /content && sha256sum -c code.sha || fail code_sha
bash bootstrap.sh && echo ENV_READY || fail bootstrap
cd /content/repo && OUT=/content/out && mkdir -p $OUT && cp /content/commit.txt /content/gpu.txt $OUT/
echo "COMMIT $(cat /content/commit.txt)"; RUN=".venv/bin/python -u"
C() { python3 -c "import json; print(json.load(open('/content/launch.json')).get('$1', ''))"; }
T() { python3 -c "import json; print(json.load(open('/content/launch.json'))['timeouts_min']['$1'])"; }
SPLIT=$(C split); PART=$(C part); P=${PART/\//of}
V=$($RUN -c "import numpy, torch; print(numpy.__version__, torch.__version__)"); echo "VERSIONS $V"
[ "${V%% *}" = "$(C numpy)" ] || fail "numpy_${V%% *}_vs_$(C numpy)"
$RUN examples/s77_e1.py --help > /dev/null && echo PREFLIGHT_OK || fail preflight
mkdir -p /content/prep && tar -xf /content/prep.tar -C /content/prep || fail prep_untar
IDS=/content/prep/ids_$P.txt; awk '$1 % 5 == 0' $IDS > /content/ids_cmf.txt
echo "STEP fetch $(date +%T) ids $(wc -l < $IDS)"
timeout $(T fetch)m $RUN examples/fetch_gyroblur.py --split $SPLIT --kinds sharp,avg_blur --root /content/data \
  --ids $IDS > $OUT/fetch.log 2>&1 || fail fetch
timeout $(T fetch_cmf)m $RUN examples/fetch_gyroblur.py --split $SPLIT --kinds camera_motion_field \
  --root /content/data --ids /content/ids_cmf.txt >> $OUT/fetch.log 2>&1 || fail fetch_cmf
# every fetched file must match the Mac's SSD copy (sha list made from the SSD after pre-registration)
(cd /content/data/GyroBlur-Synth && find $SPLIT -type f \( -name '*.png' -o -name '*.npy' \) | sort > /content/got.txt \
  && grep -F -f /content/got.txt /content/prep/sha.txt > /content/want.txt \
  && [ "$(wc -l < /content/want.txt)" = "$(wc -l < /content/got.txt)" ] && sha256sum -c --quiet /content/want.txt) \
  && echo "FETCH_OK $(wc -l < /content/got.txt) files" || fail fetch_sha
echo "STEP run $(date +%T)"
timeout $(T run)m $RUN examples/s77_e1.py run --root /content/data/GyroBlur-Synth --prep /content/prep --out $OUT \
  --part "$PART" --split $SPLIT --device cuda --drunet /root/thesis/weights/drunet_color.pth --gdn /content/gdn.pt \
  > $OUT/run.log 2>&1 && grep -q RUN_DONE $OUT/run.log || echo "STEP_FAIL run $(date +%T)"
grep -c PROGRESS $OUT/run.log | sed 's/^/ROWS /'; echo "STEP done $(date +%T)"; echo JOB_DONE
