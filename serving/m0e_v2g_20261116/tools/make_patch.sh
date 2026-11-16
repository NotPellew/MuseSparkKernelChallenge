#!/usr/bin/env bash
# make_patch.sh <tree with the changed files> <out patch>: the diff of the tree's patched files against SGLang 297e54fd
# (v0.5.23, the serving base since 2026-11-09; V2E: five base files, scheduler.py and models/muse_spark.py added; V2G: six, layers/layernorm_sp.py added), in git's own format (new files as "new file mode 100644"), from a
# throwaway git repo. Only the six base files the patch touches plus everything under
# python/sglang/srt/layers/moe/muse_spark_wgs/ are taken.
#   SGL_REPO=<git repo that has commit 297e54fd> bash make_patch.sh <tree> <out patch>
# (serving/sglang is a shallow a55ab7d5 clone and lacks 297e54fd; a blobless clone of sgl-project/sglang works.)
set -euo pipefail
BASE=297e54fd105e974cdf401e5b4d20253a22c16f90
tree="$(cd "$1" && pwd)"; out="$2"
: "${SGL_REPO:?set SGL_REPO to a git repo that has commit $BASE}"
[ "$(git -C "$SGL_REPO" rev-parse "$BASE^{commit}")" = "$BASE" ] || { echo "SGL_REPO lacks $BASE" >&2; exit 2; }
w="$(mktemp -d)"; trap 'rm -rf "$w"' EXIT
BASE_FILES="python/sglang/srt/environ.py python/sglang/srt/layers/muse_spark/muse_spark_fp4_moe.py python/sglang/srt/layers/muse_spark/muse_spark_nvfp4_moe.py python/sglang/srt/managers/scheduler.py python/sglang/srt/models/muse_spark.py python/sglang/srt/layers/layernorm_sp.py"
git -C "$SGL_REPO" archive "$BASE" $BASE_FILES | tar -x -C "$w"
git -C "$w" init -q && git -C "$w" add -A && git -C "$w" -c user.name=x -c user.email=x@x commit -qm base
for f in $BASE_FILES; do cp "$tree/$f" "$w/$f"; done
mkdir -p "$w/python/sglang/srt/layers/moe"
cp -r "$tree/python/sglang/srt/layers/moe/muse_spark_wgs" "$w/python/sglang/srt/layers/moe/"
find "$w" -name __pycache__ -prune -exec rm -rf {} +
git -C "$w" add -A
git -C "$w" -c core.abbrev=7 diff --cached --no-renames --no-color > "$out"
