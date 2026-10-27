#!/usr/bin/env bash
# H200 dev session, first batch for r20 (~20 min): run INSIDE the dev container from the repo root:
#   bash h200/remote_dev.sh sync okc-h200 problems/moe_w4a16 h200
#   bash h200/remote_dev.sh run okc-h200 --timeout 40m -- bash problems/moe_w4a16/r20/h200_first.sh
#   bash h200/remote_dev.sh fetch okc-h200 h200/results/dev_r20
# 1. r20d engine lab (FULL A/B of every stage vs the board, K1 / K2 alone, producer probes) -> r20d_lab.log
# 2. ncu (fast + full set) of the fused wsk kernel at bs16 / bs1 / bs32 / bs128 (cand_r20_ncu.py: fused at 1-128)
# 3. nsys of the fused graph at bs16 (K1 -> K2 phase transition, combine, ramp / tail)
# 4. ncu fast set of the separate wsk K1 / K2 at bs16 (cand_r20_ncu2.py) for per-GEMM attribution
set -u
R=problems/moe_w4a16/r20
OUT=h200/results/dev_r20
mkdir -p "$OUT"
nvidia-smi --query-gpu=name,clocks.sm,clocks.mem,power.limit --format=csv | tee "$OUT/gpu.txt"
echo "=== 1. r20d lab $(date -u +%T)"
python3 $R/run_lab.py $R/cand_r20d_lab.py 2>&1 | tee "$OUT/r20d_lab.log" | grep -E "^bs|\[lab\]|\[wsk\]|run_lab"
for i in 1 0 2 4; do
  echo "=== 2. ncu fused index $i $(date -u +%T)"
  bash h200/ncu.sh --cand $R/cand_r20_ncu.py --problem moe --index $i --kernel 'wsk_gemm' --set both --out "$OUT" \
    --name "wsk_fused_i$i" 2>&1 | tail -5
done
echo "=== 3. nsys fused bs16 $(date -u +%T)"
bash h200/nsys.sh --cand $R/cand_r20_ncu.py --problem moe --index 1 --out "$OUT" --name nsys_fused_i1 2>&1 | tail -5
echo "=== 4. ncu separate K1 / K2 bs16 $(date -u +%T)"
bash h200/ncu.sh --cand $R/cand_r20_ncu2.py --problem moe --index 1 --kernel 'wsk_gemm' --set fast --out "$OUT" \
  --name wsk_sep_i1 2>&1 | tail -5
echo "=== done $(date -u +%T)"
