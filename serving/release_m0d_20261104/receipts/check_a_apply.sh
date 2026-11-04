#!/usr/bin/env bash
# Receipt script: apply the frozen patch to a clean export of base a55ab7d5 in /tmp. Read-only on serving/sglang.
set -u
REPO=/home/yannic/Documents/Repos/MuseSparkKernelChallenge
R=$REPO/serving/release_m0d_20261104
S=/tmp/opencode/rel_m0d_apply
rm -rf "$S"; mkdir -p "$S/base"
date -u
echo "patch md5: $(md5sum $R/patch.diff)"
git -C $REPO/serving/sglang rev-parse a55ab7d5
git -C $REPO/serving/sglang archive --format=tar a55ab7d5 | tar -x -C "$S/base"
echo "export files: $(find $S/base -type f | wc -l)"
cd "$S/base"
git init -q . && git add -A >/dev/null 2>&1 && git -c user.name=x -c user.email=x@x commit -q -m base >/dev/null 2>&1
echo "scratch base commit tree = $(git rev-parse HEAD^{tree})"
echo "upstream a55ab7d5 tree   = $(git -C $REPO/serving/sglang rev-parse a55ab7d5^{tree})"
echo "--- git apply --check"
git apply --check "$R/patch.diff"; echo "check rc=$?"
echo "--- git apply --stat --summary"
git apply --stat --summary "$R/patch.diff"
echo "--- git apply"
git apply "$R/patch.diff"; echo "apply rc=$?"
echo "--- changed files (git status --porcelain)"
git status --porcelain
echo "--- paths not under python/sglang/ :"
git status --porcelain | awk '{print $2}' | grep -v '^python/sglang/' || echo "(none)"
echo "--- module md5 vs overlay"
md5sum python/sglang/srt/layers/moe/muse_spark_fast_moe.py $REPO/serving/m0_20261103/out_m0d/overlay/python/sglang/srt/layers/moe/muse_spark_fast_moe.py
echo "--- other 3 files vs overlay"
for f in python/sglang/srt/environ.py python/sglang/srt/layers/muse_spark_fp4_moe.py python/sglang/srt/layers/quantization/muse_spark_nvfp4_moe.py; do
  cmp "$f" "$REPO/serving/m0_20261103/out_m0d/overlay/$f" && echo "IDENTICAL $f $(md5sum <$f)"
done
