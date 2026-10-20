#!/usr/bin/env bash
# 019 §16 x_K-only refiner, phase 1 (single L4). Original §15 header follows:
# 019 §15 head real training, one arm per L4 (ARM a = frozen s13A + head; p = frozen pretrained-DRUNet solver + head).
# Stage 1 cache (paired crops: same seeds both arms), stage 2 Lightning head training (30 epochs, last ckpt ships),
# stage 3 eval (unshift + light_y; 150 + CLEAN sanity + B6 pairs) and V1 vs the arm's backbone; arm p also evals its
# baseline (P alone). Resumable: cache shards and last.ckpt on Drive, eval rows mirrored (prefix SHA at resume).
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
ARM=$(cat /content/arm); D=/content/drive/MyDrive/thesis-data; R=$D/probe/s16; C=$D/probe/s16/cache
fail() { echo "$1"; echo JOB_DONE; exit 1; }
get() { local t0=$(date +%s) dst=/content/$(basename $1); timeout ${3:-300} cp "$1" $dst || fail "COPY_TIMEOUT $1"
        echo "COPY $(basename $1) $(du -m $dst | cut -f1) MB $(( $(date +%s) - t0 )) s"
        echo "$2  $dst" | sha256sum -c --quiet || fail "SHA_FAIL $1"; }
resume() {
  [ -f $1 ] || return 0
  .venv/bin/python - $1 $2 <<'PY'
import hashlib, json, sys
keep = []
for line in open(sys.argv[1]).read().splitlines():
    try:
        json.loads(line)
        keep.append(line)
    except ValueError:
        pass
text = "".join(x + "\n" for x in keep)
open(sys.argv[2], "w").write(text)
print(f"EVAL_RESUME {sys.argv[2]} {len(keep)} prefix_sha {hashlib.sha256(text.encode()).hexdigest()}", flush=True)
PY
}
cd /content && echo "$(cat repo.sha)  repo.tar" | sha256sum -c --quiet || fail SHA_FAIL_REPO
cat v1c_?? > v1cal.tar && echo "$(cat v1cal.sha)  v1cal.tar" | sha256sum -c --quiet || fail SHA_FAIL_V1CAL
get $D/u018/denoiser/end.pt c528735fdd675d1d29ca44419423fd22ef5adab7ff6c1a4702258091ec40f53b
[ $ARM = a ] && get $D/probe/s13/A/s13A.pt f2f71cfb64cc5f012091d3d347834b5c44e25ec7ad2daa06d54407e42002d34e
get $D/gbs_train.tar e98fb21e497263d085efdad1f56879ee32dba005d66014b3624e54023584ed4f 900
timeout 300 wget -q -O gdn.pt https://raw.githubusercontent.com/hmyang0727/GyroDeblurNet/main/ckpt_gyroblur_synth_epoch_300.pt || fail GDN_FETCH_FAIL
echo "2583f2069cd0c0b0e66268b0b7200180c14a32f930a41094160a7c01e8440283  gdn.pt" | sha256sum -c --quiet || fail SHA_FAIL_GDN
bash bootstrap.sh || fail BOOT_FAIL
mkdir -p data v1 && tar -xf gbs_train.tar -C data && rm gbs_train.tar && tar -xf v1cal.tar -C v1 || fail EXTRACT_FAIL
cd /content/repo && .venv/bin/python examples/dev150_pack.py check --root /content/data/GyroBlur-Synth || fail PACK_CHECK_FAIL
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader | tee /dev/stderr | grep -q L4 || fail NOT_L4
R1_A7=/content/end.pt R1_DRUNET=/content/weights/drunet_color.pth .venv/bin/python -m pytest -q \
  tests/test_refiner.py tests/test_refine.py tests/test_r1_train.py tests/test_s_fair.py 2>&1 | tail -1
[ ${PIPESTATUS[0]} = 0 ] && echo TESTS_OK || fail TESTS_FAIL
A="--root /content/data/GyroBlur-Synth --drunet /content/weights/drunet_color.pth"
.venv/bin/python -u examples/s_fair_eval.py run $A --device cuda --fair-only --ids 14 97 151 \
  --finetuned /content/end.pt --out /content/a7_parity.jsonl || fail PARITY_RUN_FAIL
.venv/bin/python - <<'PY' || fail PARITY_FAIL
import json
old = {r["id"]: r["fair_psnr"] for r in map(json.loads, open("reports/s-fair-eval/rows.jsonl"))}
new = {r["id"]: r["fair_psnr"] for r in map(json.loads, open("/content/a7_parity.jsonl"))}
diff = {i: new[i] - old[i] for i in new}
print("PARITY", json.dumps(diff), flush=True)
raise SystemExit(0 if len(diff) == 3 and all(abs(d) <= 0.01 for d in diff.values()) else 1)
PY
MERGED=/content/ref/merged.pt
if [ ! -f $R/merged.pt ]; then
  # §16 auditor: N_FIXED from a measured L4 bf16 pace BEFORE the cache (train budget 3.05 h, fixed now; was 3.3, trimmed for the R20 eval)
  if [ -f $R/n_fixed.txt ]; then N=$(cat $R/n_fixed.txt); echo "N_FIXED $N (resumed)"; else
    nvidia-smi --query-gpu=utilization.gpu --format=csv,noheader,nounits -lms 2000 > /content/util_bench.txt & U=$!
    N=$(.venv/bin/python -u examples/refiner_run.py --config gyrorestore.training.configs.refiner_phase1 \
        --bench-budget-h 3.05 2>&1 | tee /dev/stderr | grep '^N_FIXED' | cut -d' ' -f2)
    kill $U; .venv/bin/python -c "import statistics as s; u=[float(x) for x in open('/content/util_bench.txt').read().split()]; print('UTIL_BENCH', {'n': len(u), 'mean': s.mean(u)}, flush=True)"
    [ -n "$N" ] || fail BENCH_FAIL
    mkdir -p $R && echo $N > $R/n_fixed.txt; echo "N_FIXED $N"
  fi
  [ "$N" -lt 20000 ] && fail GATE_N_LOW
  .venv/bin/python -u examples/head_cache.py --mode refiner --backbone a --weights /content/s13A.pt \
    --drunet /content/weights/drunet_color.pth --root /content/data/GyroBlur-Synth --crops 20000 --crop 256 \
    --tag 8000000 --out /content/cache --persist $C --workers 10 --budget-hours 3.3
  rc=$?; [ $rc = 3 ] && fail GATE_STOPPED_CACHE; [ $rc = 0 ] || fail CACHE_FAIL
  mkdir -p /content/ref
  ( until grep -q '^PACE' /content/ref/train.log 2>/dev/null; do sleep 10; done
    nvidia-smi --query-gpu=utilization.gpu --format=csv,noheader,nounits -lms 2000 > /content/util.txt & U=$!
    sleep 120; kill $U
    .venv/bin/python -c "import statistics as s; u=[float(x) for x in open('/content/util.txt').read().split()]; print('UTIL', {'n': len(u), 'mean': s.mean(u), 'p50': s.median(u)}, flush=True)" ) &
  .venv/bin/python -u examples/refiner_run.py --config gyrorestore.training.configs.refiner_phase1 --set \
    data.cache=/content/cache data.persist=$R export.out=/content/ref export.weights=/content/s13A.pt \
    export.drunet=/content/weights/drunet_color.pth training.budget_hours=3.8 training.workers=8 training.max_steps=$N > /content/ref/train.log 2>&1
  rc=$?; grep -E "^(PACE|GATE_PACE_FAIL|PHASE2|REFINER_DONE)" /content/ref/train.log
  [ $rc = 3 ] && fail GATE_STOPPED_TRAIN; [ $rc = 0 ] || { tail -20 /content/ref/train.log; fail TRAIN_FAIL; }
  timeout 600 cp /content/ref/merged.pt /content/ref/refiner.pt $R/ || fail PERSIST_MERGED_FAIL
fi
mkdir -p /content/ref && cp $R/merged.pt $MERGED 2>/dev/null
echo "MERGED_SHA $(sha256sum $MERGED | cut -d' ' -f1)"
E="--conversion unshift --light y --gdn /content/gdn.pt"
resume $R/rows_s16.jsonl /content/rows.jsonl
.venv/bin/python -u examples/s_fair_eval.py run $A $E --device cuda --finetuned $MERGED --out /content/rows.jsonl
echo "EVAL_EXIT $?"; cp /content/rows.jsonl $R/rows.jsonl
.venv/bin/python -u examples/v1_transfer_ceiling.py --root /content/v1 --drunet /content/weights/drunet_color.pth \
  --finetuned $MERGED --baseline /content/s13A.pt --parts transfer --out-dir /content/v1out
echo "V1_EXIT $?"; cp /content/v1out/* $R/ 2>/dev/null
# §17 (auditor-cleared): ONE descriptive eval on the 20 GyroBlur-Real MONITOR scenes (dev; no sealed scene is
# on this VM). pyiqa self-test gates only the NR metrics; the reblur residual always runs.
cd /content && echo "$(cat gbr30.sha)  gbr30.tar" | sha256sum -c --quiet && tar -xf gbr30.tar -C /content || echo GBR_PACK_FAIL
cd /content/repo && TV() { .venv/bin/python -c "import torch, torchvision; print('TORCH', '$1', torch.__version__, torchvision.__version__)"; }; TV before
cd /content/repo && uv pip install -q --python .venv/bin/python pyiqa==0.1.16 && echo PYIQA_INSTALLED || echo PYIQA_INSTALL_FAIL
TV after
NR=; .venv/bin/python -u examples/r_eval.py selftest --data /content/GyroBlur-Real-prep --gdn /content/gdn.pt --device cuda || NR=--no-nr
for M in A ref; do
  CK=/content/s13A.pt; [ $M = ref ] && CK=$MERGED
  .venv/bin/python -u examples/r_eval.py run --scenes monitor --data /content/GyroBlur-Real-prep --finetuned $CK \
    --drunet /content/weights/drunet_color.pth --gdn /content/gdn.pt --device cuda --out /content/rows_r20_$M.jsonl $NR
  echo "R20_EXIT $M $?"; cp /content/rows_r20_$M.jsonl $R/ 2>/dev/null
done
echo JOB_DONE
