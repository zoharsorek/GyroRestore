# Sourced by job_*.sh ON the VM: data from Drive (uploaded once) → verify → env. Code (repo.tar, commit.txt,
# code.sha) was uploaded to /content by upload.sh. Leaves cwd /content/repo, OUT=/content/out, fail(), RUN.
fail() { echo "STEP_FAIL $1 $(date +%T)"; echo JOB_DONE; exit 1; }
D=/content/drive/MyDrive/s32fast; cd /content
echo "STEP copy $(date +%T)"; cp $D/frames_*.tar $D/gyro.tar $D/packs.sha /content/ || fail copy
[ "$(grep -cE ' (frames_[0-9]+|gyro)\.tar$' packs.sha)" = 5 ] || fail packs_count
grep -E " (frames_[0-9]+|gyro)\.tar$" packs.sha | sha256sum -c || fail packs_sha
sha256sum -c code.sha || fail code_sha
mkdir -p frames gyro && for t in frames_*.tar; do tar -xf $t -C frames || fail untar; done && tar -xf gyro.tar -C gyro || fail gyro
n=$(ls frames/*_frames_*.pt | wc -l); [ "$n" = 602 ] || fail "frame_count_$n"
(cd frames && for f in *_frames_*.pt; do echo "$(cat $f.sha256 | cut -c1-64)  $f"; done | sha256sum -c --quiet) || fail frame_sha
echo "FRAMES_OK $n"
bash bootstrap.sh && echo ENV_READY || fail bootstrap
cd /content/repo && OUT=/content/out && mkdir -p $OUT && cp /content/commit.txt $OUT/; echo "COMMIT $(cat /content/commit.txt)"
RUN=".venv/bin/python -u"
