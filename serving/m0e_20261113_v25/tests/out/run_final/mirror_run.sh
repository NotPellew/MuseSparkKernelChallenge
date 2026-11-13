#!/usr/bin/env bash
# Build a private mirror of the repo paths the v25 runner reads, then run tools/run_tests_v25.sh from it.
#   (inside the v24 dev-job) bash v24_mirror_run.sh <tag>
set -uo pipefail
umask 022
TAG="$1"
SRC=/home/yannic/Documents/Repos/MuseSparkKernelChallenge
S="$DEV_JOB_SCRATCH"
M="$S/mirror_$TAG"
cd "$S"
rm -rf "$M" && mkdir -p "$M/dev" "$M/h200/results" "$M/problems/moe_w4a16/pubbase_20261102"
rsync -a --exclude __pycache__ --exclude '/sglang/' "$SRC/serving/" "$M/serving/"
rm -rf "$M/serving/m0e_20261113_v25/tests/out"
cp -a "$SRC/dev/gpurun" "$SRC/dev/gpu_shared_lock.sh" "$M/dev/"
cp -a "$SRC/h200/h100_cloud_init.yaml" "$SRC/h200/vmctl.sh" "$M/h200/"
for d in rintv4_p7_i4obsv4_20261101T174647Z_control gate_20261104T190317Z; do cp -a "$SRC/h200/results/$d" "$M/h200/results/"; done
cp -a "$SRC/problems/moe_w4a16/pubbase_20261102/keell" "$M/problems/moe_w4a16/pubbase_20261102/"
ln -s "$SRC/.venv-judge" "$M/.venv-judge"
( cd "$M" && md5sum serving/m0e_20261113_v25/patch.diff ) > "$S/mirror_$TAG.patch_md5"
W="$S/run_$TAG/work"; L="$S/run_$TAG/log"; mkdir -p "$W" "$L"
cd "$M"
date -u
# TMPDIR on /var/tmp's filesystem (the root fs), as for v23's run on 2026-11-11: the fail-first control
# ff_b2_symlink_on_v18 needs the docker link on the same filesystem as /var/tmp; since 2026-11-12 dev-job's own TMPDIR
# is on a separate filesystem, where v18's bug cannot show
export TMPDIR="$(mktemp -d /var/tmp/m0e_v25_runner_tmp_XXXXXX)"; export TMP="$TMPDIR" TEMP="$TMPDIR"
stat -c 'TMPDIR %d %n' "$TMPDIR" /var/tmp /dev/shm
SGL_REPO="$S/sgl" LINT_BIN="$S/lintvenv/bin" PY="$M/.venv-judge/bin/python" bash serving/m0e_20261113_v25/tools/run_tests_v25.sh "$W" "$L"
rc=$?
echo "RUNNER_RC=$rc"
rm -rf "$TMPDIR" 2>/dev/null || true
date -u
cp -a "$L" "$DEV_JOB_ARTIFACTS/run_$TAG" 2>/dev/null || true
exit 0
