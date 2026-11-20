#!/usr/bin/env bash
# 019 §77ab: PRL + learned residual + frozen DRUNet (reports/s77ab-*.md). L4 timing smoke, then the
# training on the same VM only if a train step takes ≤ MAX_S s (auditor power rule). JOB_DONE ends.
# Also §77ac: launch.json "config" names the config module (default §77ab's). Before the fit, a CUDA
# runner preflight on the config's smoke() (auditor AC1, after §77ab's cost_cap failure).
fail() { echo "STEP_FAIL $1 $(date +%T)"; echo JOB_DONE; exit 1; }
nvidia-smi --query-gpu=name,memory.total --format=csv > /content/gpu.txt
cd /content && sha256sum -c code.sha || fail code_sha
mkdir -p data && tar -xf data.tar -C data || fail untar
n=$(ls data/pool-slim/*.pt | wc -l); [ "$n" = 408 ] || fail "pool_count_$n"; echo "POOL_OK $n"
bash bootstrap.sh && echo ENV_READY || fail bootstrap
cd /content/repo && OUT=/content/out && mkdir -p $OUT && cp /content/commit.txt /content/gpu.txt $OUT/
echo "COMMIT $(cat /content/commit.txt)"; RUN=".venv/bin/python -u"
export S77W_POOL=/content/data/pool-slim GYRO_ROOT=/content/data/gyro
C() { python3 -c "import json; print(json.load(open('/content/launch.json'))['$1'])"; }
T() { python3 -c "import json; print(json.load(open('/content/launch.json'))['timeouts_min']['$1'])"; }
export CFGMOD=$(python3 -c "import json; print(json.load(open('/content/launch.json')).get('config', 'gyrorestore.training.configs.s77ab.residual'))")
echo "CONFIG $CFGMOD"
echo "STEP timing $(date +%T)"
timeout $(T timing)m $RUN - > $OUT/timing.log 2>&1 <<'PY' || fail timing
import importlib, json, os, time, torch
residual = importlib.import_module(os.environ["CFGMOD"])
from gyrorestore.training.datasets.exact_h import ExactHCrops
from gyrorestore.training.lightning_modules.prl_residual_module import PrlResidualLightningModule
cfg = residual.get_config()
module = PrlResidualLightningModule(cfg).cuda()
opt = torch.optim.AdamW([p for p in module.parameters() if p.requires_grad], lr=1e-6)
data = ExactHCrops(**dict(cfg.data.train.params))
times = []
for i in range(6):
    batch = module.transfer_batch_to_device(data[i], torch.device("cuda"), 0)
    torch.cuda.synchronize(); t = time.time()
    loss = module._step(batch, "train"); loss.backward(); opt.step(); opt.zero_grad()
    torch.cuda.synchronize(); times.append(time.time() - t); print("STEP_S", i, round(times[-1], 1), flush=True)
med = sorted(times[1:])[len(times[1:]) // 2]
print("TIMING", json.dumps(dict(median_s=med, times=times, mem_gb=torch.cuda.max_memory_allocated() / 1e9)))
PY
grep TIMING $OUT/timing.log
MED=$(grep TIMING $OUT/timing.log | sed 's/TIMING //' | python3 -c "import json,sys; print(json.load(sys.stdin)['median_s'])")
python3 -c "import sys; sys.exit(0 if $MED <= $(C max_step_s) else 1)" || { echo "TOO_SLOW $MED s/step"; echo JOB_DONE; exit 0; }
echo "STEP preflight $(date +%T)"
timeout $(T preflight)m $RUN -m gyrorestore.training.run -c $CFGMOD:smoke -d $OUT/preflight --device cuda \
  > $OUT/preflight.log 2>&1 || fail preflight
echo "STEP train $(date +%T)"
timeout $(T train)m $RUN -m gyrorestore.training.run -c $CFGMOD \
  -d $OUT/run --device cuda > $OUT/train.log 2>&1 || echo "STEP_FAIL train $(date +%T)"
echo "STEP done $(date +%T)"; echo JOB_DONE
