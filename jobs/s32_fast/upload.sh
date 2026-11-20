#!/bin/bash
# Mac side, per launch (user, 2 Nov: no manual Drive re-uploads for code): pack HEAD's code to the SSD, upload
# it with the job scripts, the run config (as launch.json) and the config's "files" straight to the VM's
# /content, verify every file there. Files > 35 MB go up in parts and are joined on the VM (the CLI's upload
# fails on large files). Data (frames, gyro) stays on Drive, uploaded once.
#   bash jobs/s32_fast/upload.sh SESSION jobs/s32_fast/CONFIG.json
set -euo pipefail
S=${1:?session}; CONF=$(cd "$(dirname "${2:?config}")" && pwd)/$(basename "$2")
REPO=$(cd "$(dirname "$0")/../.." && pwd); cd "$REPO"; J=jobs/s32_fast
[ -z "$(git status --porcelain --untracked-files=no -- src jobs 'examples/*.py')" ] || { echo "UPLOAD_FAIL dirty tree"; exit 1; }
# staged per session: parallel uploads of one commit shared $P and swapped launch.json (3 Nov: both pilot
# VMs ran arm A)
C=$(git rev-parse HEAD); P="/Volumes/PortableSSD/Zohar Research/benchmarks/s32-fast/code/$C/$S"
mkdir -p "$P"; git archive HEAD -o "$P/repo.tar"; echo "$C" > "$P/commit.txt"
JOB=$(.venv/bin/python -c "import json,sys; print(json.load(open(sys.argv[1]))['job'])" "$CONF")
cp "$J/$JOB" "$J/prelude.sh" "$J/bootstrap.sh" "$P/"; cp "$CONF" "$P/launch.json"
FILES=(repo.tar commit.txt "$JOB" prelude.sh bootstrap.sh launch.json)
while IFS=$'\t' read -r name src; do cp "$src" "$P/$name"; FILES+=("$name"); done < <(
  .venv/bin/python -c "import json,sys; [print(k, v, sep='\t') for k, v in json.load(open(sys.argv[1]))['files'].items()]" "$CONF")
(cd "$P" && shasum -a 256 "${FILES[@]}" > code.sha)
up() { perl -e 'alarm 300; exec @ARGV' colab upload -s "$S" "$1" "$2" > /dev/null; }
JOIN=""
for f in "${FILES[@]}" code.sha; do
  if [ "$(stat -f %z "$P/$f")" -gt 36700160 ]; then
    rm -rf "$P/parts_$f"; mkdir "$P/parts_$f"; split -b 35m "$P/$f" "$P/parts_$f/p_"
    for part in "$P/parts_$f"/p_*; do up "$part" "/content/${f}.$(basename "$part")"; done
    JOIN+="cat /content/${f}.p_* > /content/$f && rm /content/${f}.p_*; "
  else up "$P/$f" "/content/$f"; fi
done
printf 'import subprocess\nprint(subprocess.run(%s, shell=True, capture_output=True, text=True).stdout)\n' \
  "\"${JOIN}cd /content && sha256sum -c code.sha\"" > "$P/check.py"
OK=$(perl -e 'alarm 420; exec @ARGV' colab exec -s "$S" --timeout 400 -f "$P/check.py" 2>&1 | grep -c ": OK$" || true)
[ "$OK" = ${#FILES[@]} ] || { echo "UPLOAD_FAIL $OK/${#FILES[@]} verified"; exit 1; }
echo "UPLOAD_OK $C $OK files"
