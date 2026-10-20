# Usage: go.sh gpu. Create the L4, upload (bounded; V1 pack from the SSD), wait 5 min for the user's Drive OAuth, start, watch.
V1="/Volumes/PortableSSD/Zohar Research/benchmarks/v1cal"  # data lives on the SSD
cd $(dirname $0); W=$1; SES=$(cat $W/session); b() { perl -e 'alarm shift; exec @ARGV' "$@"; }
stop() { b 60 colab stop -s $SES >/dev/null 2>&1; echo "$1"; echo RELEASED; exit 1; }
up() { local ok=; for t in 1 2 3; do b 240 colab upload -s $SES "$1" /content/$(basename "$1") >/dev/null 2>&1 && ok=1 && break; done; [ $ok ] || stop "UPLOAD_FAIL $1"; }
b 300 colab new $(cat $W/kind) -s $SES >/dev/null 2>&1 || stop NEW_FAIL
for f in job.sh $W/start.py peek.py $W/cap $W/tag $W/arm rp_aa rp_ab rp_ac rp.sha repo.sha bootstrap.sh; do up $f; done
for f in v1c_aa v1c_ab v1c_ac v1c_ad v1cal.sha; do up "$V1/$f"; done
for f in gbr30.tar gbr30.sha; do up "$(dirname "$V1")/$f"; done  # §17: calibration + monitor scenes only
m=$(b 60 colab exec -s $SES -f rpchk.py 2>&1 | tail -1); [ "$m" = RP_OK ] || stop RP_BAD
b 120 colab exec -s $SES -f unpack.py >/dev/null 2>&1
echo "$(date +%H:%M) uploaded; mount Drive now: colab drivemount -s $SES"
dl=$(( $(date +%s) + 5*60 ))  # the L4 must not idle waiting for a human
while [ $(date +%s) -lt $dl ]; do
  m=$(b 60 colab exec -s $SES -f dchk.py 2>&1 | tail -1)
  if [ "$m" = MOUNTED ]; then echo "$(date +%H:%M) MOUNTED"; m=$(b 300 colab exec -s $SES -f $W/start.py 2>&1 | tail -1); echo "$m"; case "$m" in launched*) ;; *) stop START_FAIL;; esac; exec bash watch.sh $W > $W/watch.log 2>&1; fi
  sleep 30
done
stop RELEASED_NO_OAUTH
