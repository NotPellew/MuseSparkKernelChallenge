#!/usr/bin/env bash
# Round 2 (2026-10-28): CONSUME-before-arrive without a fence (the zero-cost fix candidate) and fence.acq_rel.cta only,
# variants 41..57, plus same-run controls (dirtiest no-fence cell, its full-fence twin). Two passes.
set -uo pipefail
cd "$(dirname "$0")"
OUT=${OUT:-out2}; mkdir -p "$OUT"
nvcc --version | tail -1
nvcc -O3 -arch=sm_90a -o "$OUT/stress90" stress.cu || exit 1
"$OUT/stress90" --list | sed -n '42,58p'
# --only takes ONE index (atoi): loop. (0430 passed "41,42,..." and ran only variant 41.)
for r in 1 2; do
  echo "== run $r =="
  for idx in $(seq 41 57); do
    "$OUT/stress90" --json "$OUT/r${r}_$idx.json" --target-ms 1200 --reps 2 --graph-reps 2 --only "$idx" 2>&1 | grep -E "eager|error|internal" | head -3
  done
done
python3 - "$OUT" <<'PY'
import json, sys, os, glob
for r in (1, 2):
  for fn in sorted(glob.glob(os.path.join(sys.argv[1], "r%d_*.json" % r)), key=lambda p: int(p.rsplit("_", 1)[1][:-5])):
    J = json.load(open(fn))
    for v in J["variants"]:
        e, g = v["eager"], v["graph"]
        print("%-6s %-52s new %d/%d  words %.1f G" % ("DIRTY" if e["n_new"] + g["n_new"] else "clean", v["name"],
              e["n_new"], g["n_new"], (e["words"] + g["words"]) / 1e9))
PY
echo "== done =="
