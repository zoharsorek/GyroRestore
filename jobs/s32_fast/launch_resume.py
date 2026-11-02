"""VM side: arm the backstop, then start job_resume.sh detached. Guard order (auditor, 2 Nov):
setup + cap + pull margin < backstop, so the cap's graceful stop always lands before the VM dies.
Independent of the Mac (2 Nov fault review): the logs are mirrored to Drive every 5 min; at
JOB_DONE all of /content/out is copied to Drive with a "FILE name sha256" listing (vm_sync
verify), Drive is flushed (its FUSE upload is asynchronous), and the VM releases itself
RELEASE_MIN later (the watcher's pull window). The backstop flushes too. Status lines go to
job.log."""

import hashlib
import os
import shutil
import subprocess
import threading
import time

from google.colab import drive, runtime

SETUP_H, CAP_UNITS, RATE, PULL_H, BACKSTOP_H = 0.35, 3.4, 1.7, 0.25, 3.0
RELEASE_MIN = 10
DRIVE = "/content/drive/MyDrive/s32fast/run_resume_out"
LOGS = "cp /content/job.log /content/out/*.log /content/out/e2e/logs/version_0/metrics.csv {}"
assert SETUP_H + CAP_UNITS / RATE + PULL_H < BACKSTOP_H, "cap would fire after the VM release"


def log(line: str) -> None:
    with open("/content/job.log", "a") as f:
        f.write(f"{line} {time.strftime('%T')}\n")


def listing() -> str:
    lines = []
    for root, _, names in os.walk("/content/out"):
        for n in sorted(names):
            path = os.path.join(root, n)
            with open(path, "rb") as f:
                sha = hashlib.file_digest(f, "sha256").hexdigest()
            lines.append(f"FILE {os.path.relpath(path, '/content/out')} {sha}\n")
    return "".join(lines)


def flush_and_release() -> None:
    try:
        drive.flush_and_unmount()
        log("DRIVE_FLUSHED")
    except Exception as e:  # noqa: BLE001 (the release must happen regardless)
        log(f"DRIVE_FLUSH_FAIL {e!r}")
    runtime.unassign()


def mirror_and_release() -> None:
    os.makedirs(f"{DRIVE}/logs", exist_ok=True)
    while True:
        time.sleep(300)
        subprocess.run(LOGS.format(f"{DRIVE}/logs/"), shell=True, stderr=subprocess.DEVNULL)
        if "JOB_DONE" in open("/content/job.log").read():
            try:  # a failed copy must not skip the release (the watcher's pull still runs)
                shutil.copytree("/content/out", f"{DRIVE}/out", dirs_exist_ok=True)
                with open(f"{DRIVE}/listing.txt", "w") as f:
                    f.write(listing())
                subprocess.run(LOGS.format(f"{DRIVE}/logs/"), shell=True, stderr=subprocess.DEVNULL)
                drive.flush_and_unmount()
                log("MIRRORED")
            except Exception as e:  # noqa: BLE001
                log(f"MIRROR_FAIL {e!r}")
            time.sleep(RELEASE_MIN * 60)
            runtime.unassign()


threading.Timer(BACKSTOP_H * 3600, flush_and_release).start()
# append mode: log() writes to job.log too, so the job's own writes must not overwrite its lines
subprocess.Popen("nohup bash /content/job_resume.sh >> /content/job.log 2>&1 &", shell=True)
time.sleep(2)
threading.Thread(target=mirror_and_release, daemon=True).start()
print("launched")
