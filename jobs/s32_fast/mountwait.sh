#!/bin/bash
# wait for the Drive mount on session $1 (dir $2); release the VM 20 min after creation if none
S=$1; W=$2; C=$(cat $W/created.txt)
while [ $(( $(date +%s) - C )) -lt 1200 ]; do
  r=$(perl -e 'alarm 60; exec @ARGV' colab exec -s $S --timeout 45 -f $W/mnt.py 2>&1 | grep MOUNT)
  [ "$r" = "MOUNT True" ] && { echo "MOUNTED $S $(date +%T)"; exit 0; }
  perl -e 'select(undef,undef,undef,20)'
done
echo "NO_MOUNT $S"; perl -e 'alarm 120; exec @ARGV' colab stop -s $S 2>&1 | tail -1
