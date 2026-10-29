#!/usr/bin/env bash
# Per-kernel timelines for KernelLab's kernel map (agreed with Yannic 2026-10-29 03:46 Berlin; existing box only).
# judge_replica --kernels (torch.profiler / CUPTI, 3 cold-L2 replays per shape, ours AND SGLang's baseline), 3 runs ->
# median per kernel. MoE: best candidate hard5 at the 6 scored shapes. Decode: gld_hw2 at T = 1 / 16 / 32 (scored,
# sliding + full) + T = 33 (ad hoc, sliding + full).
set -uo pipefail
O=h200/results/kernelmap; mkdir -p $O   # under h200/results: the box repo tree is re-rsynced on restarts (0536 outputs were lost)
MOE=problems/moe_w4a16/rebase/cand_vj_hard5.py
DEC=problems/decode_layer/gemm_largeT/cand_gld_hw2.py
echo "== md5 $(md5sum $MOE | cut -c1-8) $(md5sum $DEC | cut -c1-8)"
for r in 1 2 3; do
  timeout 1500 python3 h200/judge_replica.py $MOE --problem moe --no-tests --kernels --json $O/moe_r$r.json > $O/moe_r$r.log 2>&1
  echo "moe run $r rc=$?"
  timeout 2100 python3 h200/judge_replica.py $DEC --problem decode --no-tests --kernels \
    --shapes-re 'load=decode (1|16|32) ' \
    --shape "batch 33, ctx 80000, layer sliding, page 1, spread agentic, dist soft" \
    --shape "batch 33, ctx 80000, layer full, page 1, spread agentic, dist soft" \
    --json $O/dec_r$r.json > $O/dec_r$r.log 2>&1
  echo "decode run $r rc=$?"
done
python3 dev/research/kernelmap/to_csv.py $O
for f in $O/kernels_*.csv; do echo "=== CSV $f"; cat "$f"; done
echo "KERNELMAP JOB DONE"
