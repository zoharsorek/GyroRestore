"""job.log's tail plus a PROGRESS byte count of the run's own logs (job.log alone only changes at
STEP lines: the 2 Nov false stall)."""

import subprocess

CMD = (
    "tail -c 3000 /content/job.log; echo PROGRESS "
    "$(cat /content/out/*.log /content/out/*/logs/*/metrics.csv 2>/dev/null | wc -c)"
)
print(subprocess.run(CMD, shell=True, capture_output=True, text=True).stdout)
