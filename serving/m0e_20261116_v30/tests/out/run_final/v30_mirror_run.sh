#!/usr/bin/env bash
# Build a private mirror of the repo paths the v30 runner reads, then run tools/run_tests_v30.sh from it.
#   (inside the v30 dev-job) bash v30_mirror_run.sh <tag>      (the tag must be new: nothing is deleted)
set -uo pipefail
umask 022
TAG="$1"
SRC=/home/yannic/Documents/Repos/MuseSparkKernelChallenge
S="$DEV_JOB_SCRATCH"
M="$S/mirror_$TAG"
cd "$S"
mkdir "$M" || { echo "mirror $M exists: use a new tag" >&2; exit 2; }
mkdir -p "$M/dev/research/timing_table" "$M/h200/results" "$M/problems/moe_w4a16/pubbase_20261102"
rsync -a --exclude __pycache__ --exclude '/sglang/' --exclude '/m0e_20261116_v30/tests/out/' "$SRC/serving/" "$M/serving/"
cp -a "$SRC/dev/gpurun" "$SRC/dev/gpu_shared_lock.sh" "$M/dev/"
rsync -a --exclude __pycache__ "$SRC/dev/research/timing_table/tools" "$M/dev/research/timing_table/"
cp -a "$SRC/h200/h100_cloud_init.yaml" "$SRC/h200/vmctl.sh" "$M/h200/"
for d in rintv4_p7_i4obsv4_20261101T174647Z_control gate_20261104T190317Z; do cp -a "$SRC/h200/results/$d" "$M/h200/results/"; done
# v29: v2f's stage 1 copies the cross-compile helper (its tests/xcompile_v2f.py T10; pinned in proof_dependencies.md5)
mkdir -p "$M/problems/prefill_layer/tests" && cp -a "$SRC/problems/prefill_layer/tests/xcompile.py" "$M/problems/prefill_layer/tests/"
# v29: v28's H200 extension records (the fail-first control ff_v28_noop_plant reads them; pinned in proof_dependencies.md5)
mkdir -p "$M/h200/results/m0e_20261116T090449Z/raw_results" && cp -a "$SRC/h200/results/m0e_20261116T090449Z/raw_results/50_v2e" "$M/h200/results/m0e_20261116T090449Z/raw_results/"
cp -a "$SRC/problems/moe_w4a16/pubbase_20261102/keell" "$M/problems/moe_w4a16/pubbase_20261102/"
ln -s "$SRC/.venv-judge" "$M/.venv-judge"
# the mirror's packet files (compared with MD5SUMS_m0e after the seal: the runner ran on the sealed bytes)
( cd "$M" && md5sum serving/m0e_20261116_v30/patch.diff ) > "$S/mirror_$TAG.patch_md5"
( cd "$M/serving/m0e_20261116_v30" && find . -type f ! -path './tests/out/*' -printf '%P\0' | LC_ALL=C sort -z | xargs -0 md5sum ) > "$S/mirror_$TAG.files.md5"
W="$S/run_$TAG/work"; L="$S/run_$TAG/log"; mkdir -p "$W" "$L"
cd "$M"
date -u
# TMPDIR on /var/tmp's filesystem (the root fs), as for v23's and v25's runs: the fail-first control ff_b2_symlink_on_v18
# needs the docker link on the same filesystem as /var/tmp; dev-job's own TMPDIR is on a separate filesystem
export TMPDIR="$(mktemp -d /var/tmp/m0e_v30_runner_tmp_XXXXXX)"; export TMP="$TMPDIR" TEMP="$TMPDIR"
echo "RUNNER_TMPDIR=$TMPDIR (left in place; removed afterwards by a separate command)"
stat -c 'TMPDIR %d %n' "$TMPDIR" /var/tmp /dev/shm
# Yannic's CPU rule: the runner and its children pinned to CPUs 6,7,14,15 at the lowest priority; containers through the
# pinning docker shim (first on PATH)
export PATH="$SRC/serving/m0e_20261116_v30/tests/out/run_final/pinbin:$PATH"
SGL_REPO="$S/sgl" LINT_BIN="$S/lintvenv/bin" PY="$M/.venv-judge/bin/python" taskset -c 6,7,14,15 nice -n 19 ionice -c 3 bash serving/m0e_20261116_v30/tools/run_tests_v30.sh "$W" "$L"
rc=$?
echo "RUNNER_RC=$rc"
date -u
cp -a "$L" "$DEV_JOB_ARTIFACTS/run_$TAG" 2>/dev/null || true
exit 0
