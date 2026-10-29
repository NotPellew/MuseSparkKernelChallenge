#!/usr/bin/env bash
# np2rr Problem 4 discriminating job (LAB ONLY, one box job, ~10-15 min, exclusive GPU). From the repo root:
#   bash problems/decode_layer/np2rr_p4/p4_job.sh
# 0. existing data: per-kernel dur / incr / gap of pr, route, moe at T 1 / 8 / 16 from 0493 / 0504's nsys CSVs (no GPU);
# 1. prebuilt p4 extension dirs (local judge-image builds) into the extension cache, if shipped in ext_cache/;
# 2. %globaltimer stamps (sk2f per CTA, _route_split per program, MoE per CTA and phase), p4_w then p4_rr;
# 3. rr minus w per quantity.
set -uo pipefail
P=problems/decode_layer/np2rr_p4; R=problems/decode_layer/rebase; F=$R/lab/results/fusion
echo "== 0. existing 0493 / 0504 spans (dur | incr | gap per kernel)"; date -u
for t in $(ls $F 2>/dev/null | sed -n 's/^\(rr_[a-z0-9]*\)_nsys_cuda_gpu_trace.csv$/\1/p'); do
  echo "-- $t"; python3 $R/lab/fusion_analyze.py $F $t 2>&1 | grep -A11 -E "^### (decode 1 sliding|verify 1 sliding|decode 16 sliding|decode 16 full) " \
    | grep -E "^###|\| (pr|route|moe) " | cut -c1-150
done
echo "== 1. extension cache"; D=${TORCH_EXTENSIONS_DIR:-/okc_cache/torch_ext}
if [ -d $P/ext_cache ]; then for d in $P/ext_cache/*/; do n=$(basename $d); [ -d $D/$n ] || { cp -a $d $D/$n && rm -f $D/$n/lock && echo "installed $n"; }; done; fi
echo "== 2. stamps"; date -u
for v in p4_w p4_rr; do timeout 900 python3 -u $P/p4_stamps.py $v.py 12 2>&1 | grep -E "^p4_|P4 STAMPS|Error|error|Traceback" ; done
echo "== 3. rr - w"; python3 $P/p4_compare.py
date -u; echo "P4 JOB DONE"
