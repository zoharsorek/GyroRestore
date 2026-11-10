#!/bin/bash
# Mac side: one arm, every step gated (3 Nov, after an ungated chain launched on a failed upload):
#   WORKROOT=SCRATCH bash jobs/s32_fast/launch_gated.sh SESSION jobs/s32_fast/CONFIG.json
set -u
S=$1; CONF=$2; WORKROOT=${WORKROOT:?set WORKROOT to a scratch dir}
REPO=$(cd "$(dirname "$0")/../.." && pwd); cd $REPO; J=jobs/s32_fast; W=$WORKROOT/$S; mkdir -p $W; echo $S > $W/session.txt
cp $J/mnt.py $W/
stop() { echo "ABORT $1"; perl -e 'alarm 120; exec @ARGV' colab stop -s $S 2>&1 | tail -1; exit 1; }
perl -e 'alarm 300; exec @ARGV' colab new -s $S --gpu L4 2>&1 | grep -q READY || stop new; date +%s > $W/created.txt; echo "READY $S $(date +%T)"
for try in 1 2; do bash jobs/s32_fast/upload.sh $S $CONF 2>&1 | grep -q UPLOAD_OK && { ok=1; break; }; ok=0; done
DRIVE=$(.venv/bin/python -c "import json,sys; print(json.load(open(sys.argv[1])).get('drive_out') or '')" $CONF)
[ $ok = 1 ] || stop upload; echo "UPLOAD_OK $(date +%T)"; [ -n "$DRIVE" ] && echo "waiting for: ! colab drivemount -s $S"
if [ -n "$DRIVE" ]; then  # no drive_out in the config: no mount (small Mac-uploaded jobs, §77)
bash $J/mountwait.sh $S $W | grep -q MOUNTED || stop mount
for try in 1 2 3; do  # a dropped exec reads as "not mounted": retry before stopping (3 Nov)
  r=$(perl -e 'alarm 60; exec @ARGV' colab exec -s $S --timeout 45 -f $W/mnt.py 2>&1 | grep MOUNT)
  [ "$r" = "MOUNT True" ] && break; sleep 10; done
[ "$r" = "MOUNT True" ] || stop mount_recheck
fi
date +%s > $W/launched.txt
perl -e 'alarm 320; exec @ARGV' colab exec -s $S --timeout 300 -f jobs/s32_fast/launch.py 2>&1 | grep -q launched || stop launch
echo "LAUNCHED $(date +%T)"
D=$WORKROOT/w_$S; mkdir -p $D; cp jobs/s32_fast/watch.sh jobs/s32_fast/tail.py jobs/s32_fast/ls.py $D/
WORK=$W CONF=$REPO/$CONF bash $D/watch.sh
