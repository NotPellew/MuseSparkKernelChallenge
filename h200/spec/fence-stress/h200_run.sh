#!/usr/bin/env bash
# VM-side driver for the H200 run (single GPU lane). Builds, dumps the SASS gate, runs the full matrix twice.
# Invoked through h200/remote_dev.sh queue, e.g.
#   bash h200/remote_dev.sh queue okc-h200p --timeout 20m --label fence-stress -- \
#        bash /home/okc/MuseSparkKernelChallenge/h200/spec/fence-stress/h200_run.sh
set -uo pipefail
cd "$(dirname "$0")"
OUT=${OUT:-out}
mkdir -p "$OUT"
TARGET_MS=${TARGET_MS:-1200}

echo "== host =="
nvcc --version | tail -1
nvidia-smi --query-gpu=name,compute_cap,memory.total,clocks.max.sm --format=csv,noheader
echo "== build =="
nvcc -O3 -arch=sm_90a -o "$OUT/stress90" stress.cu || exit 1
nvcc -O3 -arch=sm_90a -cubin -o "$OUT/stress90.cubin" stress.cu || exit 1

echo "== SASS gate =="
if cuobjdump -sass "$OUT/stress90.cubin" >/dev/null 2>&1; then
  python3 sass_check.py cuobjdump "$OUT/stress90.cubin" --json "$OUT/sass.json" | tee "$OUT/sass.txt"
else
  echo "cuobjdump -sass failed; trying nvdisasm"
  python3 sass_check.py nvdisasm "$OUT/stress90.cubin" --json "$OUT/sass.json" 2>/dev/null | tee "$OUT/sass.txt"
fi

echo "== run 1 =="
"$OUT/stress90" --json "$OUT/results1.json" --target-ms "$TARGET_MS" --reps 2 --graph-reps 2 2>&1 | tee "$OUT/results1.txt"
echo "== run 2 (repeatability) =="
"$OUT/stress90" --json "$OUT/results2.json" --target-ms "$TARGET_MS" --reps 1 --graph-reps 1 2>&1 | tee "$OUT/results2.txt"

echo "== summary =="
python3 - "$OUT" <<'EOF'
import json, sys, os
d = sys.argv[1]
for fn in ("results1.json", "results2.json"):
    p = os.path.join(d, fn)
    if not os.path.exists(p):
        print(fn, "MISSING"); continue
    J = json.load(open(p))
    print("--", fn, "device", J.get("device", "?"))
    bad = 0
    for v in J["variants"]:
        e, g = v["eager"], v["graph"]
        n = e["n_new"] + g["n_new"]
        if n:
            bad += 1
            print("  DIRTY %-52s eager new=%-11d graph new=%-11d st=%-6d unk=%-6d  %.1f Gword"
                  % (v["name"], e["n_new"], g["n_new"], e["n_stale"] + g["n_stale"], e["n_unk"] + g["n_unk"],
                     (e["words"] + g["words"]) / 1e9))
    print("  %d/%d variants with new-data mismatches" % (bad, len(J["variants"])))
EOF
echo "== done =="
