#!/usr/bin/env bash
# bisect_variant.sh <base tree> <edits.json for csrc files, {"file": [[old, new], ...]}> <new tree> <out dir> [labels...]
# Copies the base tree, applies exact-string edits (each must match once) to its csrc files, compiles the given
# labels with sass_build.py (default sc6_main) and compares them with the before dumps.
set -euo pipefail
base="$1"; edits="$2"; tree="$3"; out="$4"; shift 4
labels="${*:-sc6_main}"
T="$(cd "$(dirname "$0")" && pwd)"; REPO="$(cd "$T/../../.." && pwd)"
cp -a "$base" "$tree"
python3 -B - "$tree/python/sglang/srt/layers/moe/muse_spark_wgs/csrc" "$edits" <<'PY'
import json, sys, pathlib
d = pathlib.Path(sys.argv[1]); spec = json.load(open(sys.argv[2]))
for f, pairs in spec.items():
    s = (d / f).read_text()
    for old, new in pairs:
        if s.count(old) != 1:
            raise SystemExit(f"{f}: {s.count(old)} matches for {old[:70]!r}")
        s = s.replace(old, new)
    (d / f).write_text(s)
PY
PYTHONDONTWRITEBYTECODE=1 "$REPO/.venv-judge/bin/python" -B "$T/sass_build.py" "$tree" "$out" $labels
