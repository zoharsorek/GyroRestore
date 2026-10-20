import os, shutil, subprocess, threading, time
CAP = float(open('/content/cap').read())
TAG = open('/content/tag').read().strip()
from google.colab import runtime
subprocess.Popen("nohup bash /content/job.sh > /content/job.log 2>&1 &", shell=True, cwd="/content")
OUT = "/content/drive/MyDrive/thesis-data/probe/s16"
os.makedirs(OUT, exist_ok=True)
def mirror_and_release():  # job.log (+ rows) to Drive every 30 s; release 5 min after JOB_DONE
    while True:
        time.sleep(30)
        for src, dst in (("/content/job.log", f"log_{TAG}.txt"), ("/content/rows.jsonl", f"rows_{TAG}.jsonl"), ("/content/rows_base.jsonl", "rows_base.jsonl"), ("/content/ref/train.log", "train_log.txt")):
            try:
                shutil.copy(src, f"{OUT}/{dst}")
            except OSError:
                pass
        if os.path.exists("/content/job.log") and "JOB_DONE" in open("/content/job.log").read():
            time.sleep(300); shutil.copy("/content/job.log", f"{OUT}/log_{TAG}.txt"); runtime.unassign()
threading.Thread(target=mirror_and_release, daemon=True).start()
threading.Timer((CAP / 1.7 * 60 + 15) * 60, runtime.unassign).start()  # backstop: cap/1.7 h + 15 min
print(f"launched {TAG}, CAP {CAP}, backstop {CAP / 1.7 * 60 + 15:.0f}m, self-release at JOB_DONE+5m")
