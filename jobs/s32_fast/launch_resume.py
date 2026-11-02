"""VM side: arm the backstop, then start job_resume.sh detached. Guard order (auditor, 2 Nov):
setup + cap + pull margin < backstop, so the cap's graceful stop always lands before the VM dies.
Independent of the Mac (2 Nov fault review): the logs are mirrored to Drive every 5 min; at
JOB_DONE all of /content/out is copied to Drive and the VM releases itself RELEASE_MIN later
(the watcher's pull window), so neither the outputs nor the release depend on the watcher."""

import shutil
import subprocess
import threading
import time

from google.colab import runtime

SETUP_H, CAP_UNITS, RATE, PULL_H, BACKSTOP_H = 0.35, 3.4, 1.7, 0.25, 3.0
RELEASE_MIN = 20
DRIVE = "/content/drive/MyDrive/s32fast/run_resume_out"
LOGS = "cp /content/job.log /content/out/*.log /content/out/e2e/logs/version_0/metrics.csv {}"
assert SETUP_H + CAP_UNITS / RATE + PULL_H < BACKSTOP_H, "cap would fire after the VM release"


def mirror_and_release() -> None:
    subprocess.run(f"mkdir -p {DRIVE}/logs", shell=True)
    while True:
        time.sleep(300)
        subprocess.run(LOGS.format(f"{DRIVE}/logs/"), shell=True, stderr=subprocess.DEVNULL)
        if "JOB_DONE" in open("/content/job.log").read():
            try:  # a failed copy must not skip the release (the watcher's pull still runs)
                shutil.copytree("/content/out", f"{DRIVE}/out", dirs_exist_ok=True)
                print("MIRRORED", flush=True)
            except OSError as e:
                print("MIRROR_FAIL", e, flush=True)
            subprocess.run(LOGS.format(f"{DRIVE}/logs/"), shell=True, stderr=subprocess.DEVNULL)
            time.sleep(RELEASE_MIN * 60)
            runtime.unassign()


threading.Timer(BACKSTOP_H * 3600, runtime.unassign).start()
subprocess.Popen("nohup bash /content/job_resume.sh > /content/job.log 2>&1 &", shell=True)
time.sleep(2)
threading.Thread(target=mirror_and_release, daemon=True).start()
print("launched")
