#!/usr/bin/env bash
# Only run after explicit user approval. No training/validation packs or real data are read.
set -euo pipefail
trap 'echo JOB_DONE' EXIT
cd /content
mkdir -p /content/out
sha256sum -c code.sha
export MPLBACKEND=Agg SKIP_DRUNET_DOWNLOAD=1
timeout 12m bash bootstrap.sh
cd /content/repo
.venv/bin/python examples/s44_compute_smoke.py --help >/dev/null
timeout 10m .venv/bin/python -u examples/s44_compute_smoke.py \
  --payload /content/s44_payload.pt --device cuda --out /content/out/smoke \
  > /content/out/smoke.log 2>&1
grep -q SMOKE_DONE /content/out/smoke.log
