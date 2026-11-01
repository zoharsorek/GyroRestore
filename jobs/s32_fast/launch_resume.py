"""VM side: arm the backstop, then start job_resume.sh detached. Guard order (auditor, 2 Nov):
setup + cap + pull margin < backstop, so the cap's graceful stop always lands before the VM dies."""

import subprocess
import threading

from google.colab import runtime

SETUP_H, CAP_UNITS, RATE, PULL_H, BACKSTOP_H = 0.35, 3.4, 1.7, 0.25, 3.0
assert SETUP_H + CAP_UNITS / RATE + PULL_H < BACKSTOP_H, "cap would fire after the VM release"
threading.Timer(BACKSTOP_H * 3600, runtime.unassign).start()
subprocess.Popen("nohup bash /content/job_resume.sh > /content/job.log 2>&1 &", shell=True)
print("launched")
