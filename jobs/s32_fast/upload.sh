#!/bin/bash
# Mac side, per launch (user, 2 Nov: no manual Drive re-uploads for code): pack HEAD's code to the SSD, upload
# it with the job scripts and the resume checkpoint straight to the VM's /content, verify every file there.
# Data (frames, gyro) stays on Drive, uploaded once.   bash jobs/s32_fast/upload.sh SESSION
set -euo pipefail
S=${1:?session}; REPO=$(cd "$(dirname "$0")/../.." && pwd); cd "$REPO"
[ -z "$(git status --porcelain -- src jobs examples)" ] || { echo "UPLOAD_FAIL dirty tree"; exit 1; }
C=$(git rev-parse HEAD); SSD="/Volumes/PortableSSD/Zohar Research/benchmarks/s32-fast"; P="$SSD/code/$C"
mkdir -p "$P"; git archive HEAD -o "$P/repo.tar"; echo "$C" > "$P/commit.txt"
cp jobs/s32_fast/job_resume.sh jobs/s32_fast/bootstrap.sh "$SSD/run/e2e/checkpoints/last.ckpt" "$P/"
FILES=(repo.tar commit.txt job_resume.sh bootstrap.sh last.ckpt)
(cd "$P" && shasum -a 256 "${FILES[@]}" > code.sha)
for f in "${FILES[@]}" code.sha; do
  perl -e 'alarm 300; exec @ARGV' colab upload -s "$S" "$P/$f" "/content/$f" > /dev/null; done
printf 'import subprocess\nprint(subprocess.run("cd /content && sha256sum -c code.sha", shell=True,
capture_output=True, text=True).stdout)\n' > "$P/check.py"
OK=$(perl -e 'alarm 120; exec @ARGV' colab exec -s "$S" --timeout 100 -f "$P/check.py" 2>&1 | grep -c ": OK$" || true)
[ "$OK" = ${#FILES[@]} ] || { echo "UPLOAD_FAIL $OK/${#FILES[@]} verified"; exit 1; }
echo "UPLOAD_OK $C $OK files"
