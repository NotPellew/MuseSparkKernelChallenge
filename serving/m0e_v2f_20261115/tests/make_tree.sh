#!/usr/bin/env bash
# Build a scratch tree: a FULL git archive of SGLang 297e54fd (v0.5.23) + this patch, applied with
# git apply --whitespace=error-all (after --check). Refuses unless the patch touches exactly the expected files:
# the 5 base files (modified, present in 297e54fd) and the 14 package files (new, absent from 297e54fd).
#   SGL_REPO=<git repo that has commit 297e54fd> \
#     bash serving/m0e_v2f_20261115/tests/make_tree.sh <empty dir> [patch]   (prints nothing on success)
# V2: a copy of serving/m0e_rebase_297e54fd_20261110/tests/make_tree.sh; only the default patch path changed (the file list is the same 14)
# V2E: 17 files: scheduler.py and models/muse_spark.py are modified too, and the package gains finalize.py
# V2F: 19 files: the package gains decode.py and gemm.py
set -euo pipefail
BASE=297e54fd105e974cdf401e5b4d20253a22c16f90
REPO="$(cd "$(dirname "$0")/../../.." && pwd)"
OUT="$1"; PATCH="$(realpath "${2:-$REPO/serving/m0e_v2f_20261115/patch.diff}")"
[ -d "$OUT" ] && [ -z "$(ls -A "$OUT")" ] || { echo "want an empty directory: $OUT" >&2; exit 2; }
: "${SGL_REPO:?set SGL_REPO to a git repo that has commit $BASE}"
[ "$(git -C "$SGL_REPO" rev-parse "$BASE^{commit}")" = "$BASE" ] || { echo "SGL_REPO lacks $BASE" >&2; exit 2; }
MODIFIED="python/sglang/srt/environ.py
python/sglang/srt/layers/muse_spark/muse_spark_fp4_moe.py
python/sglang/srt/layers/muse_spark/muse_spark_nvfp4_moe.py
python/sglang/srt/managers/scheduler.py
python/sglang/srt/models/muse_spark.py"
P=python/sglang/srt/layers/moe/muse_spark_wgs
ADDED="$P/__init__.py
$P/admission.py
$P/build.py
$P/csrc/wgs_api.h
$P/csrc/wgs_common.cuh
$P/csrc/wgs_kernel.cuh
$P/csrc/wgs_launch.cu
$P/csrc/wgs_pipeline.cuh
$P/decode.py
$P/finalize.py
$P/gemm.py
$P/packing.py
$P/runner.py
$P/selftest.py"
git -C "$SGL_REPO" archive "$BASE" | tar -x -C "$OUT"
cd "$OUT"
want="$(printf '%s\n%s\n' "$MODIFIED" "$ADDED" | sort)"
got="$(git apply --numstat "$PATCH" | cut -f3 | sort)"
[ "$got" = "$want" ] || { echo "patch touches other files than expected:"; diff <(echo "$want") <(echo "$got") || true; exit 3; } >&2
for f in $MODIFIED; do [ -f "$f" ] || { echo "base file missing in $BASE: $f" >&2; exit 3; }; done
for f in $ADDED; do [ ! -e "$f" ] || { echo "new file already in $BASE: $f" >&2; exit 3; }; done
git apply --check --whitespace=error-all "$PATCH"
git apply --whitespace=error-all "$PATCH"
