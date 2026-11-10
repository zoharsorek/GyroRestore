"""VM side, any job (generalises launch_resume.py): /content/launch.json (uploaded by upload.sh)
names the job and its guard order. Arm the backstop, start the job detached, mirror the logs to
Drive every 60 s; at JOB_DONE copy /content/out to Drive with a "FILE name sha256" listing,
flush Drive (its FUSE upload is asynchronous) and release RELEASE_MIN later. The backstop flushes
too. Status lines go to job.log."""

import hashlib
import json
import os
import shutil
import subprocess
import threading
import time

from google.colab import runtime

CFG = json.load(open("/content/launch.json"))
RELEASE_MIN, DRIVE = 10, CFG.get("drive_out")  # None: no Drive (small jobs, §77)
if "timeouts_min" in CFG:  # serial per-step timeouts = the job budget, one source (auditor F1)
    CFG["cap_h"] = sum(CFG["timeouts_min"].values()) / 60
LOGS = "cp /content/job.log /content/out/*.log {}"
assert CFG["setup_h"] + CFG["cap_h"] + CFG["pull_h"] < CFG["backstop_h"], "guard order"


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
    if DRIVE is None:
        runtime.unassign()
        return
    from google.colab import drive

    try:
        drive.flush_and_unmount()
        log("DRIVE_FLUSHED")
    except Exception as e:  # noqa: BLE001 (the release must happen regardless)
        log(f"DRIVE_FLUSH_FAIL {e!r}")
    runtime.unassign()


def release_at_done() -> None:
    """No-Drive jobs: the watcher pulls /content/out; release RELEASE_MIN after JOB_DONE."""
    while "JOB_DONE" not in open("/content/job.log").read():
        time.sleep(60)
    log("NO_DRIVE_RELEASE_PENDING")
    time.sleep(RELEASE_MIN * 60)
    runtime.unassign()


def mirror_and_release() -> None:
    from google.colab import drive

    os.makedirs(f"{DRIVE}/logs", exist_ok=True)
    while True:
        time.sleep(60)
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


# arm identity (auditor, 3 Nov: a swapped launch.json ran 20 min unnoticed): the first pull
# compares this copy with its local config byte for byte and stops the VM on a mismatch
os.makedirs("/content/out", exist_ok=True)
shutil.copy("/content/launch.json", "/content/out/launch.json")
with open("/content/launch.json", "rb") as f:
    log(f"ARM {CFG.get('arm')} {hashlib.file_digest(f, 'sha256').hexdigest()}")
threading.Timer(CFG["backstop_h"] * 3600, flush_and_release).start()
# append mode: log() writes to job.log too, so the job's own writes must not overwrite its lines
subprocess.Popen(f"nohup bash /content/{CFG['job']} >> /content/job.log 2>&1 &", shell=True)
time.sleep(2)
threading.Thread(target=mirror_and_release if DRIVE else release_at_done, daemon=True).start()
print("launched", CFG["job"])
