#!/usr/bin/env bash
# SUPERSEDED by run_synccheck_pf3.sh (fail-closed gate for cand_hard3_pf3.py). Kept as the pf2 triage runner.
# Next H200 session: compute-sanitizer synccheck of cand_hard3_pf2.py, one shape per process (the sanitizer aborts a
# launch at its first barrier error), then classify every report against the built extension's SASS.
# Run from the repo root on the box:  bash problems/attention_decode/finalpush_20261102/synccheck/run_synccheck_pf2.sh
# Expected (CLAIMED from local nvcc 13.0.88 sm_90a SASS of the same TU; hard3's +0x153a0 reproduced exactly):
#   shapes 0, 1: "Divergent thread(s) in block" at attn_kernel<8,true,0>+0x162c0 (producer segment-start bar.sync 0;
#                hard3's +0x153a0), possibly +0x17c20 (producer end) / +0x4920 / +0x13510 (consumer copies)
#   shape 2:     the same class in attn_kernel<1,true,0> (+0x9c90 / +0xbde0 producer, +0x2b60 / +0x9860 consumer)
#   shapes 3-6:  0 errors (per-request kernels: every bar.sync 0 is one shared call site)
set -uo pipefail
CAND=${1:-problems/attention_decode/finalpush_20261102/cand_hard3_pf2.py}
OUT=${2:-h200/results/synccheck_pf2_$(date -u +%Y%m%dT%H%M%SZ)}
SAN=${OKC_SAN:-compute-sanitizer}
HERE=problems/attention_decode/finalpush_20261102/synccheck
mkdir -p "$OUT"
export TORCH_EXTENSIONS_DIR=${TORCH_EXTENSIONS_DIR:-$OUT/ext}
md5sum "$CAND" | tee "$OUT/cand.md5"
python3 "$HERE/pf2_sync.py" "$CAND" 3 > "$OUT/warm.log" 2>&1   # build the extension once, outside the sanitizer
for i in 0 1 2 3 4 5 6; do
  "$SAN" --tool synccheck --kernel-name regex=attn_kernel --print-limit 200 \
    python3 "$HERE/pf2_sync.py" "$CAND" "$i" > "$OUT/sync_$i.log" 2>&1
  echo "SYNC_RC $i $?" | tee -a "$OUT/summary.txt"
  grep -E "SYNC_DONE|ERROR SUMMARY" "$OUT/sync_$i.log" | tee -a "$OUT/summary.txt"
done
SO=$(ls "$TORCH_EXTENSIONS_DIR"/okc_attn_v298h3pf2*/okc_attn_v298h3pf2*.so | head -1)
cat "$OUT"/sync_*.log > "$OUT/all.log"
python3 "$HERE/classify_synccheck.py" "$OUT/all.log" "$SO" | tee -a "$OUT/summary.txt"
