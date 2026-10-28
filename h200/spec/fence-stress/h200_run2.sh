#!/usr/bin/env bash
# Round 2 (2026-10-28): CONSUME-before-arrive without a fence (the zero-cost fix candidate) and fence.acq_rel.cta only,
# variants 41..57, plus same-run controls (dirtiest no-fence cell, its full-fence twin). Two passes.
set -uo pipefail
cd "$(dirname "$0")"
OUT=${OUT:-out2}; mkdir -p "$OUT"
nvcc --version | tail -1
nvcc -O3 -arch=sm_90a -o "$OUT/stress90" stress.cu || exit 1
ONLY=$(seq -s, 41 57)
"$OUT/stress90" --list | sed -n '42,58p'
for r in 1 2; do
  echo "== run $r =="
  "$OUT/stress90" --json "$OUT/results$r.json" --target-ms 1200 --reps 2 --graph-reps 2 --only "$ONLY" 2>&1 | tail -25
done
python3 - "$OUT" <<'PY'
import json, sys, os
for fn in ("results1.json", "results2.json"):
    J = json.load(open(os.path.join(sys.argv[1], fn)))
    for v in J["variants"]:
        e, g = v["eager"], v["graph"]
        print("%-6s %-52s new %d/%d  words %.1f G" % ("DIRTY" if e["n_new"] + g["n_new"] else "clean", v["name"],
              e["n_new"], g["n_new"], (e["words"] + g["words"]) / 1e9))
PY
echo "== done =="
