#!/bin/bash
# watch.sh: poll job.log; when the config's mid file appears, pull everything listed and VERIFY it (the mid-run pull the
# auditor requires: proves the output path; unverified within 15 min → stop the VM). At JOB_DONE / deadline / 60-min
# stall (successful reads only), pull /content/out/** and verify (examples/vm_sync.py, nested names), retry until the VM's own release; then stop.
# Generic (any job): WORK holds session.txt, launched.txt; CONF is the run config (ssd_out, mid, backstop_h).
J=$(cd "$(dirname "$0")" && pwd); W=${WORK:?set WORK to a scratch dir}; C=${CONF:?set CONF}; cd $W
S=$(cat session.txt); L=$(cat launched.txt); REPO=/Users/zoharsorek/thesis/repo
cfg() { $REPO/.venv/bin/python -c "import json,sys; print(json.load(open(sys.argv[1]))[sys.argv[2]])" "$C" "$1"; }
B=$(cfg backstop_h); HARD=$(perl -e "print int($L + $B * 3600)"); DL=$(( HARD - 900 ))  # deadline 15 min before the VM's own release
OUT=$(cfg ssd_out); MIDF=$(cfg mid); mkdir -p "$OUT"
PY="$REPO/.venv/bin/python $REPO/examples/vm_sync.py"
listing() { perl -e 'alarm 120; exec @ARGV' colab exec -s $S --timeout 100 -f $J/ls.py 2>&1 > listing.txt; }
gone() { perl -e 'alarm 60; exec @ARGV' colab ls -s $S 2>&1 | grep -q "not found"; }
pull() {  # job.log first, then what is missing or changed in vm_sync's priority order; sidecars for matches
  perl -e 'alarm 120; exec @ARGV' colab download -s $S /content/job.log "$OUT/job.log" >/dev/null 2>&1 \
    && (cd "$OUT" && echo "$(shasum -a 256 job.log | cut -c1-64)  job.log" > job.log.sha256)
  for f in $($PY todo listing.txt "$OUT"); do mkdir -p "$OUT/$(dirname "$f")"
    perl -e 'alarm 900; exec @ARGV' colab download -s $S "/content/out/$f" "$OUT/$f" >/dev/null 2>&1; done
  $PY todo listing.txt "$OUT" > /dev/null; }
stopvm() { perl -e 'alarm 120; exec @ARGV' colab stop -s $S 2>&1 | tail -1; echo "VM_STOPPED $(date +%T)"; }
last=""; lastchg=$(date +%s); mid=0; polls=0
while true; do
  perl -e 'alarm 60; exec @ARGV' colab exec -s $S --timeout 45 -f $J/tail.py > last.txt 2>&1
  now=$(date +%s)  # stall = the run's log bytes unchanged across SUCCESSFUL reads (a failed exec is no evidence)
  if grep -q "^PROGRESS" last.txt; then cur=$(grep -v "colab\]" last.txt | md5)
    [ "$cur" != "$last" ] && { last=$cur; lastchg=$now; grep -E "^(STEP|ENV_READY|COMMIT|FRAMES_OK)" last.txt | tail -2; }
  else echo "EXEC_FAILED $(date +%T)"; [ $((now-lastchg)) -gt 3600 ] && lastchg=$((now-3600)); fi
  if grep -q JOB_DONE last.txt; then grep -h "STEP_FAIL" last.txt; echo DONE; break; fi
  polls=$((polls+1)); [ $mid = 0 ] && [ $polls -gt 6 ] && {  # the mid file never appeared: fail closed
    echo "CONFIG_UNVERIFIED: no $MIDF after $polls polls; stopping"; stopvm; echo WATCHER_END; exit 1; }
  if [ $mid = 0 ]; then listing; if grep -q "^FILE $MIDF " listing.txt; then
    t0=$(date +%s); while [ $(( $(date +%s) - t0 )) -lt 900 ]; do pull; listing
      grep "^FILE $MIDF " listing.txt > mid.txt  # the mid file only: live logs never verify mid-run (3 Nov)
      if $PY verify mid.txt "$OUT" >/dev/null; then mid=1; break; fi; sleep 30; done
    if [ $mid = 1 ]; then echo "MIDPULL_VERIFIED $(date +%T)"; head -c 600 "$OUT/$MIDF"; echo
      # arm identity, fail closed (3 Nov): a missing or different launch.json stops the VM
      cmp -s "$OUT/launch.json" "$C" && echo "CONFIG_OK $(date +%T)" || {
        echo "CONFIG_MISMATCH: the VM's out/launch.json is missing or not $C; stopping"; stopvm; echo WATCHER_END; exit 1; }
    else echo "MIDPULL_UNVERIFIED: stopping"; stopvm; echo WATCHER_END; exit 1; fi; fi; fi
  [ $((now-lastchg)) -gt 3600 ] && { echo STALL; break; }
  [ $now -gt $DL ] && { echo DEADLINE; break; }
  sleep 60
done
verified=0
while [ $(date +%s) -lt $HARD ]; do listing; pull
  if $PY verify listing.txt "$OUT"; then verified=1; break; fi
  gone && { echo "PULL_INCOMPLETE: the VM is gone; the rest is on Drive (drive_out, listing.txt)"; echo WATCHER_END; exit 1; }
  sleep 30; done
[ $verified = 1 ] || echo "PULL_UNVERIFIED (VM release reached): see the Drive copy (drive_out, listing.txt)"
DRV=$($REPO/.venv/bin/python -c "import json,sys; print(json.load(open(sys.argv[1])).get('drive_out') or '')" "$C")
t0=$(date +%s); [ -z "$DRV" ] && t0=0  # no Drive (§77): skip the mirror wait
# the VM's own Drive mirror (polls every 60 s) must land before the stop (2 Nov: stopped 9 s before it)
while [ $(( $(date +%s) - t0 )) -lt 720 ]; do perl -e 'alarm 60; exec @ARGV' colab exec -s $S --timeout 45 -f $J/tail.py > last.txt 2>&1
  grep -qE "MIRRORED|MIRROR_FAIL" last.txt && { grep -E "MIRRORED|MIRROR_FAIL|DRIVE_" last.txt; break; }; sleep 30; done
perl -e 'alarm 300; exec @ARGV' colab download -s $S /content/job.log "$OUT/job.log" >/dev/null 2>&1 \
  && (cd "$OUT" && echo "$(shasum -a 256 job.log | cut -c1-64)  job.log" > job.log.sha256)
stopvm; echo WATCHER_END
