#!/usr/bin/env bash
# make_patch.sh <tree with the changed files> <out patch>: the diff of the tree's patched files against a55ab7d5, in
# git's own format (new files as "new file mode 100644"), from a throwaway git repo. Only the files the original
# patch touches (base) plus everything under python/sglang/srt/layers/moe/muse_spark_wgs/ are taken.
set -euo pipefail
tree="$(cd "$1" && pwd)"; out="$2"
REPO="$(cd "$(dirname "$0")/../../.." && pwd)"
w="$(mktemp -d)"; trap 'rm -rf "$w"' EXIT
BASE_FILES="python/sglang/srt/environ.py python/sglang/srt/layers/muse_spark_fp4_moe.py python/sglang/srt/layers/quantization/muse_spark_nvfp4_moe.py"
git -C "$REPO/serving/sglang" archive a55ab7d5 $BASE_FILES | tar -x -C "$w"
git -C "$w" init -q && git -C "$w" add -A && git -C "$w" -c user.name=x -c user.email=x@x commit -qm base
for f in $BASE_FILES; do cp "$tree/$f" "$w/$f"; done
mkdir -p "$w/python/sglang/srt/layers/moe"
cp -r "$tree/python/sglang/srt/layers/moe/muse_spark_wgs" "$w/python/sglang/srt/layers/moe/"
find "$w" -name __pycache__ -prune -exec rm -rf {} +
git -C "$w" add -A
git -C "$w" -c core.abbrev=7 diff --cached --no-renames --no-color > "$out"
