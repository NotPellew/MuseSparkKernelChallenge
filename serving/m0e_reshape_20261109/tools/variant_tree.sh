#!/usr/bin/env bash
# variant_tree.sh <base tree> <csrc body dir> <new tree>: copy the base tree, then replace each csrc file's body
# (everything after its '// clang-format off' header line) with the body file of the same name.
set -euo pipefail
base="$1"; bodies="$2"; out="$3"
[ ! -e "$out" ] || { echo "exists: $out" >&2; exit 2; }
cp -a "$base" "$out"
c="$out/python/sglang/srt/layers/moe/muse_spark_wgs/csrc"
for f in "$bodies"/*; do
  n=$(basename "$f")
  head_end=$(grep -n '^// clang-format off$' "$c/$n" | cut -d: -f1)
  { head -n "$head_end" "$c/$n"; cat "$f"; } > "$c/$n.new"
  mv "$c/$n.new" "$c/$n"
done
