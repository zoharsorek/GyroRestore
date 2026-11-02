#!/bin/bash
# watch.sh: poll job.log; when e2e/gate.json appears, pull everything listed and VERIFY it (the mid-run pull the
# auditor requires: proves the output path; unverified within 15 min → stop the VM). At JOB_DONE / deadline / 60-min
# stall (successful reads only), pull /content/out/** and verify (examples/vm_sync.py, nested names), retry until the VM's own release; then stop.
J=$(cd "$(dirname "$0")" && pwd); W=${WORK:?set WORK to a scratch dir}; cd $W; S=$(cat session.txt); L=$(cat launched.txt)
DL=$(( L + 9900 )); HARD=$(( L + 10800 ))  # job deadline 2.75 h; the VM self-releases at 3.0 h
OUT="/Volumes/PortableSSD/Zohar Research/benchmarks/s32-fast/run_resume"; mkdir -p "$OUT"
REPO=/Users/zoharsorek/thesis/repo; PY="$REPO/.venv/bin/python $REPO/examples/vm_sync.py"
listing() { perl -e 'alarm 120; exec @ARGV' colab exec -s $S --timeout 100 -f $J/ls.py 2>&1 > listing.txt; }
pull() {  # download what is missing or changed, then write sidecars for files that now match
  for f in $($PY todo listing.txt "$OUT"); do mkdir -p "$OUT/$(dirname "$f")"
    perl -e 'alarm 900; exec @ARGV' colab download -s $S "/content/out/$f" "$OUT/$f" >/dev/null 2>&1; done
  $PY todo listing.txt "$OUT" > /dev/null; }
stopvm() { perl -e 'alarm 120; exec @ARGV' colab stop -s $S 2>&1 | tail -1; echo "VM_STOPPED $(date +%T)"; }
last=""; lastchg=$(date +%s); mid=0
while true; do
  perl -e 'alarm 60; exec @ARGV' colab exec -s $S --timeout 45 -f $J/tail.py > last.txt 2>&1
  now=$(date +%s)  # stall = the run's log bytes unchanged across SUCCESSFUL reads (a failed exec is no evidence)
  if grep -q "^PROGRESS" last.txt; then cur=$(grep -v "colab\]" last.txt | md5)
    [ "$cur" != "$last" ] && { last=$cur; lastchg=$now; grep -E "^(STEP|ENV_READY|COMMIT|FRAMES_OK)" last.txt | tail -2; }
  else echo "EXEC_FAILED $(date +%T)"; [ $((now-lastchg)) -gt 3600 ] && lastchg=$((now-3600)); fi
  if grep -q JOB_DONE last.txt; then grep -h "STEP_FAIL" last.txt; echo DONE; break; fi
  if [ $mid = 0 ]; then listing; if grep -q "^FILE e2e/gate.json " listing.txt; then
    t0=$(date +%s); while [ $(( $(date +%s) - t0 )) -lt 900 ]; do pull; listing
      if $PY verify listing.txt "$OUT" >/dev/null; then mid=1; break; fi; sleep 30; done
    if [ $mid = 1 ]; then echo "MIDPULL_VERIFIED $(date +%T)"; cat "$OUT/e2e/gate.json"
    else echo "MIDPULL_UNVERIFIED: stopping"; stopvm; echo WATCHER_END; exit 1; fi; fi; fi
  [ $((now-lastchg)) -gt 3600 ] && { echo STALL; break; }
  [ $now -gt $DL ] && { echo DEADLINE; break; }
  sleep 60
done
verified=0
while [ $(date +%s) -lt $HARD ]; do listing; pull
  if $PY verify listing.txt "$OUT"; then verified=1; break; fi; sleep 30; done
[ $verified = 1 ] || echo "PULL_UNVERIFIED (VM release reached): outputs are on Drive s32fast/run_resume_out"
t0=$(date +%s)  # the VM's own Drive mirror (polls every 5 min) must land before the stop (2 Nov: stopped 9 s before it)
while [ $(( $(date +%s) - t0 )) -lt 720 ]; do perl -e 'alarm 60; exec @ARGV' colab exec -s $S --timeout 45 -f $J/tail.py > last.txt 2>&1
  grep -qE "MIRRORED|MIRROR_FAIL" last.txt && { grep -E "MIRRORED|MIRROR_FAIL|DRIVE_" last.txt; break; }; sleep 30; done
perl -e 'alarm 300; exec @ARGV' colab download -s $S /content/job.log "$OUT/job.log" >/dev/null 2>&1 \
  && (cd "$OUT" && echo "$(shasum -a 256 job.log | cut -c1-64)  job.log" > job.log.sha256)
stopvm; echo WATCHER_END
