# H200 requests for the vjeux MoE rebase

Run from the repo root. `h200/vjeux_cmp/vjeux/muse_moe_w4a16.py` is byte-identical to `/home/yannic/okc_ext/okc-2026/muse_moe_w4a16.py` (SHA-256 `fadb138dcf234f2d07fb0a5d0a6f2d098dcdfe7fc969e2b5a91b0214fbf1ddb8`). Do not enable `DIAG` or `DIAG_BW`.

The existing `h200/vjeux_cmp` harness already covers scored-shape timing, correctness, and per-call kernel traces, so those are not repeated here. These requests are for profiling, sanitizers, and replay stress only.

## 1. ncu at every scored bucket

Indices are the scored order: 0 = bs1, 1 = bs16, 2 = bs32, 3 = bs8, 4 = bs128, 5 = bs256. Each command has its own timeout. Run sequentially.

```bash
for I in 0 1 2 3 4 5; do
  bash h200/remote_dev.sh run okc-h200 --timeout 12m -- bash h200/ncu.sh \
    --cand h200/vjeux_cmp/vjeux/muse_moe_w4a16.py --problem moe --index "$I" \
    --kernel moe_fused --set both --out h200/results/vjeux_r21k --name "vjeux_i${I}"
done

for I in 0 1 2 3; do
  bash h200/remote_dev.sh run okc-h200 --timeout 12m -- bash h200/ncu.sh \
    --cand problems/moe_w4a16/r20/cand_r20_fc.py --problem moe --index "$I" \
    --kernel moe_gemm --set both --out h200/results/vjeux_r21k --name "r20_i${I}"
done

for I in 4 5; do
  bash h200/remote_dev.sh run okc-h200 --timeout 12m -- bash h200/ncu.sh \
    --cand problems/moe_w4a16/r20/cand_r20_fc.py --problem moe --index "$I" \
    --kernel wsk_gemm --set both --out h200/results/vjeux_r21k --name "r20_i${I}"
done
```

Read graph totals for end-to-end time/bytes, then per-kernel register allocation, stall reasons, and SASS. In particular, do not assume WGS is 96 registers: its actual launch bound is 113, and its allocation must come from the trace.

## 2. nsys timelines at every scored bucket

```bash
for I in 0 1 2 3 4 5; do
  bash h200/remote_dev.sh run okc-h200 --timeout 8m -- bash h200/nsys.sh \
    --cand h200/vjeux_cmp/vjeux/muse_moe_w4a16.py --problem moe --index "$I" \
    --out h200/results/vjeux_r21k --name "vjeux_i${I}"
done

for I in 0 1 2 3 4 5; do
  bash h200/remote_dev.sh run okc-h200 --timeout 8m -- bash h200/nsys.sh \
    --cand problems/moe_w4a16/r20/cand_r20_fc.py --problem moe --index "$I" \
    --out h200/results/vjeux_r21k --name "r20_i${I}"
done
```

Use these to separate xA gather, stream-K fixups, grid-barrier/final work, launch gaps, and DFL overlap. ncu's cold-cache per-kernel durations are not enough to judge the persistent kernel's final pass.

## 3. Sanitizers for every normal build family

The six-shape pass covers TINY (bs1), TINY2 (bs8), MID (bs16), and MAIN/WGS (bs32/128/256), with one replay per shape.

```bash
bash h200/remote_dev.sh run okc-h200 --timeout 25m -- \
  compute-sanitizer --tool memcheck --kernel-name regex=moe_fused \
  python3 h200/vjeux_cmp/cmp.py --problem moe --files vjeux --reps 1

bash h200/remote_dev.sh run okc-h200 --timeout 25m -- \
  compute-sanitizer --tool synccheck --kernel-name regex=moe_fused \
  python3 h200/vjeux_cmp/cmp.py --problem moe --files vjeux --reps 1
```

Any error is a rebase blocker. If full-harness memory is insufficient, split the same command into individual shapes rather than skipping the WGS shapes; do not substitute the failed sm_120 result.

## 4. Fresh-input graph soak and counter reset checks

`vjeux_soak.py` compares queued replays bitwise and checks the actual dynamic-pool, doneA, xready, and doneAs counters. It does not confuse the generation counter or the live sum-of-squares copy with scratch that should be zero.

```bash
bash h200/remote_dev.sh run okc-h200 --timeout 25m -- \
  env SOAK_REPS=4000 SOAK_SYNC=20 SOAK_POOL=4 SOAK_FLUSH=0 \
  python3 problems/moe_w4a16/vjeux_soak.py h200/vjeux_cmp/vjeux/muse_moe_w4a16.py

bash h200/remote_dev.sh run okc-h200 --timeout 25m -- \
  env SOAK_REPS=2000 SOAK_SYNC=20 SOAK_POOL=4 SOAK_FLUSH=3 \
  python3 problems/moe_w4a16/vjeux_soak.py h200/vjeux_cmp/vjeux/muse_moe_w4a16.py \
  "4:normal,5:normal,8:skewed,9:normal,16:skewed,17:normal,33:normal,64:normal,65:normal,257:normal,384:normal,385:normal,128:skewed"
```

Required: `SOAK ALL OK`, no counter-nonzero syncs, and no `DIAG`/`DIAG_BW` enablement. A bitwise mismatch, counter failure, or launch failure blocks rebase and goes back for fence/workspace review, not performance tuning.
