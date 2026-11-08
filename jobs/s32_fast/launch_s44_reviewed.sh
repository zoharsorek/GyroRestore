#!/usr/bin/env bash
# Requires explicit approval of the §44 quote; never called by the diagnostic scripts.
# The separate watchdog bounds elapsed time including upload/setup, not just the job.
set -euo pipefail
SESSION=${1:?provide a unique approved smoke session name}
: "${WORKROOT:?set WORKROOT to a scratch directory}"
REPO=$(cd "$(dirname "$0")/../.." && pwd)
cd "$REPO"
[ -z "$(git status --porcelain -- src jobs examples)" ] || {
  echo 'Refusing launch: reviewed code must first be committed for the existing uploader.'
  exit 1
}
(
  sleep 2100
  perl -e 'alarm 120; exec @ARGV' colab stop -s "$SESSION"
) &
WATCHDOG_PID=$!
cleanup() {
  kill "$WATCHDOG_PID" 2>/dev/null || true
  perl -e 'alarm 120; exec @ARGV' colab stop -s "$SESSION" || true
}
trap cleanup EXIT INT TERM
bash jobs/s32_fast/launch_gated.sh "$SESSION" jobs/s32_fast/s44_smoke.json
