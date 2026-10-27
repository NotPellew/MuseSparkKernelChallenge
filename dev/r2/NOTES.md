# bf16_r2 NOTES (score-first; muse_bf16_proj round 2)

**07:12 UTC — bf16_proj scored run 4b919c39fb194d30 (cand_r2g.py): 1.270× [1.251, 1.289], passed, ≥ board 1.192 → KEEP; bf16 rank 98; overall 98.**

**Orchestrator 04:25 UTC — returned checks (queue now empty):** cand_r2g 90e5719608d64036 1.270× (passed).

**Orchestrator 01:53 UTC — returned checks:** cand_r2e c54b7bc2b4cc4b5e 1.276× (passed).

**Orchestrator 01:25 UTC — returned checks:** cand_r2d 21c7e67a5d3846d3 1.278× · cand_r2f fe4ba0d57bdb47b5 1.265× (passed).

**Orchestrator 23:15 UTC — checks that returned after the agents were cut off by the session limit (~22:10 UTC):** cand_r2c b157635cb08b4108 **1.279×** (passed; board 1.192×). Still queued: cand_r2d 21c7e67a5d3846d3, cand_r2e c54b7bc2b4cc4b5e, cand_r2f fe4ba0d57bdb47b5, cand_r2g 90e5719608d64036.

**ORCHESTRATOR 20:25 UTC — JUDGE THROUGHPUT (read before launching any check):** our whole team gets ONE judge slot every ~12 min (≈4.6 jobs/hour for all tracks together), strictly first-come-first-served by creation time, no cancel. ~26 of our jobs are queued now, so a check launched now starts around 02:00 UTC — after your stage deadlines — and every extra check also delays tomorrow's first results. From now on: launch a new check only if it is (a) the final verification of the exact frozen file you will propose for submission, or (b) one decisive experiment you cannot answer locally; at most ONE new check per track until the queue drains. Prefer folding experiments into checks you were going to run anyway. Record every pending job in NOTES.md so a later round can collect results; do not sit polling for hours — implement locally meanwhile, and return on time with pending job ids listed.**


Start 2026-10-23 16:37 UTC. Server checks left 11 -> my budget 9 (2 reserved for the fix stage).
Incumbents: board 1.192x (root submission.py == dev/cand_v2_fixed.py, 4b1fbcd40e464cb7); best check 1.202x [1.184, 1.220]
(dev/tough/cand_best.py table, b45fa91cfced4a00). Leader 1.447x. Base snapshot: dev/r2/base_tough_best.py (tough cand_best
incl. its fix-stage PREC_GUARD + split-K slots, md5 85fe090d at 16:47 UTC; re-diff before freezing).

## Round-2 plan (ranked by expected geo-mean gain; each line names the check that tests it)

Load model (judge us, b45f): d1 51.3, d16 63.0, d32 65.3, v1 51.2, v16 75.2, v32 94.6. Split-1 Triton kernels sit at
~1.1 us + bytes/4.3 TB/s above the empty graph; every split-K / under-occupied shape pays +0.9..2.3 us on top.

| # | item | shapes | expected | check |
|---|---|---|---|---|
| 1 | lean cluster split-K CUDA kernel (no producer warp, no mbarrier ring, W fragments straight to registers, constexpr everything, DSMEM reduce) -- only if the icache/fixed-cost diag says a lean kernel can reach Triton's ~1.1 us | qkv m<=32, unpooler-1024, router m<=32, pooler m<=32 | +3..8% if fixed cost ~Triton's; 0 otherwise | A (diag), B (sweep) |
| 2 | library battery never timed: cuBLASLt heuristic algo list (flashinfer module, TN +-bias), cuDNN, tinygemm2, DeepGEMM bf16_gemm_nt, SGLang hopper_bf16_gemv (m=1) | all BF16; mainly m64..256 | +0.5..2% (m128/256 at cuBLAS parity now) | A |
| 3 | Triton deeper pipelines (ns 5-8, BK 128/512, nw 8) for the split-K shapes | qkv/pooler/unp-1024/router m<=32 | 0..+1% | A |
| 4 | router m128/256 (8.8/10.7 us vs ~5 floor): Triton orientation/tile variants, fewer atomics | router m128, m256 | +0.5..1% | B/C |
| 5 | fold winners, precision-guard any new cuBLASLt algo (BF16 split-K reduction check as in tough PREC_GUARD) | - | - | C.. |

Lab (H200-only questions riding on checks): icache / fixed-cost diag (1 vs 2 launches in one graph, 2nd on a different
cold weight, Triton vs wstream vs cuBLAS; straight-line code-size probe kernel 8/32/128 KB SASS) -> check A.

## Restart 2026-10-23 18:23 UTC (agent restarted after a session limit)
Server checks left 9 -> my budget 7 (2 reserved for the fix stage). Checks used by me so far: 0 of 7.

### Round-2 plan v2 (ranked, expected geo-mean gain; which check tests it)
Overheads above bytes/4.3 TB/s (judge us, ca88): o ~2.4 (split 1); qkv ~4.6, pooler ~4.0, unp-1024 ~4.8, router ~4.2
(split-K / under-occupied). The L8 size ramp (Triton, grid 264, cold) says ~1-1.8 us of that is removable per shape.
| # | item | shapes | expected | check |
|---|---|---|---|---|
| 1 | lsk lean kernel (W fragments global->regs, no smem ring, 8 K-split warps, optional cluster DSMEM split-K, 10-16 KB SASS); in-prepare sweep adopts winners at >=0.15 us | m<=32 all layers (router w/o zero-fill) | +2..8% if it reaches the ramp; 0 if not | A |
| 2 | fold ca88 library winners: tinygemm2 unp1/unp8, cuBLAS W^T unp16/32, addmm poo32 (PREC_GUARD per m) | 5 shapes | +1.0..1.3% | A |
| 3 | router m64/128/256 Triton tile/split sweep (adopt) | rou128/256 | +0.3..0.6% | A |
| 4 | freeze A's winners (TUNE=False) + verify | - | - | B/C |
| 5 | lsk follow-ups from A's per-shape data (variants for m=32 x-reuse, deeper D, 1 CTA/SM) | m<=32 | ? | B |

## Check log
- **A: 126c2749871c45e4** launched 18:35 UTC, file cand_r2a.py = base_tough_best + lsk.py + lsk_sweep.py (LSK_TUNE, ROUTER_TRI_TUNE: adopt winners) + fold.py (items 1-3). Local gate ALL OK (mocks), lsk memcheck/synccheck 0 errors.

- **B: 6139a01c36284bd0** launched 18:43 UTC, file cand_r2b.py = base_tough_best + fold.py + tma.py + post_b.py: Triton TMA-descriptor GEMM (tl.dot -> wgmma on sm_90, fixed-order split-K / router atomics) swept + adopted (margin 0.2 us) on all 35 shapes (m>=64 first). No lsk (hedge vs A). Local gate ALL OK.

## Orchestrator note (agent stopped by a session limit)
- ca88fb481a864e6f (cand_libs.py): 1.196× [1.178, 1.214], passed; battery results summarised in ../h200_lab/RESULTS.md (tinygemm2 wins unpooler-1024 m1/m8 by ~1.2 µs; icache: 128 KB SASS costs ~31 µs cold; cubt/addmm small wins on unpooler16/32/64, poo32).

## Restart 2026-10-23 18:46 UTC (agent restarted after the host OOM)
Server checks left 7 (A, B already counted) -> my budget 5 new checks (2 reserved for the fix stage). Used by me: 0 of 5.
A (126c2749871c45e4) and B (6139a01c36284bd0) still queued at 18:52 UTC.
### Plan v3 (ranked; expected geo-mean gain; which check tests it)
| # | item | shapes | expected | check |
|---|---|---|---|---|
| 1 | fold A (lsk) + B (Triton TMA) winners (adopted in-run) into one frozen table | m<=32 / m>=64 | A: 0..+8%, B: 0..+3% | C (sweep, re-verify) -> final |
| 2 | router without the fill kernel: FP32 atomics into a self-resetting zeroed workspace, last-arriving CTA per tile copies the tile out and re-zeroes it (one kernel, no memset) | router all m | +0.3..0.8% | C |
| 3 | Triton stream-K (exactly 132 CTAs, even k-block ranges across tile boundaries, same self-resetting atomic fixup) | qkv m<=32 (36 tiles), unp-1024, pooler, router | 0..+1.5% | C |
| 4 | frozen verification of the best table (TUNE off, no lab) | all | - | D/E |

### A RESULT 126c2749871c45e4 (cand_r2a.py, lsk sweep adopted in-run) -> **1.275x [1.256, 1.294]**, 9/9, 3787.8 us (was 1.196-1.202)
- lsk (lean CUDA: W fragments global->regs, 8 K-split warps, cluster DSMEM split-K) wins every m<=16 shape except o16 (and unp16 cublas_t):
  judge us qkv1 13.38->11.69, qkv8 13.72->11.41, qkv16 13.58->12.35, poo1 19.61->17.66, poo8 19.73->17.55, poo16 19.41->18.53,
  unp1 6.74->4.68, unp8 6.20->4.83, rou1 6.17->5.10, rou8 5.84->4.71, rou16 6.39->5.25, rou32 7.01->6.41, o1 6.34->5.94.
- m=32 BF16: lsk NB=4 (RBW=1 only) loses (x traffic 2x W per warp): qkv32 19.90 vs inc 17.41 (in-sweep ev); poo32 tie addmm.
- Router Triton re-tile: rou128 T64/64/128/s16 (11.87 vs 12.26), rou256 T64/64/128/s8 (13.70 vs 14.24).
- Loads: d1 1.318, d16 1.252, d32 1.195, v1 1.682, v16 1.173, v32 1.107. Weakest now: v32, v16, d32 (m=32 and m>=128).
- Winners table: o1 L0:16x1d2e; poo1 L0:16x2d2e; poo8 L1:16x1d4e; poo16 L4:32x2d2e; qkv1 L0:16x2d2; qkv8 L0:16x2d2e; qkv16 L4:32x2d2;
  rou1 L10:16x8d2; rou8 L10:16x8d2e; rou16 L12:16x8d2e; rou32 L13:16x8d1e; rou128 T64/64/128/s16/st4ea; rou256 T64/64/128/s8/st4ea; unp1 L0:16x4d2; unp8 L0:16x4d2e
- Decision: freeze this table; next check adds m=32 lsk variants (RBW 2/4 at NB=4, two CTA rows of NB=2) + sk (router m>=64 without memset).

- **C: b157635cb08b4108** launched 19:15 UTC (my check 1 of 5), file cand_r2c.py = base_tough_best + table_a.py (A's router m128/256
  Triton re-tiles) + lsk2.py (lsk + new variants 8/9/15/16/17 (NB4 RBW2/4, NB2 RBW4) and HILO 11/18, MINB template param;
  2 CTA rows allowed) + lsk_sweep2.py (A's lsk winners FROZEN in LSK_TABLE, narrow sweep on m16/m32 + o8 incl. 2-row configs)
  + fold.py + sk.py (one-kernel Triton split-K/stream-K: parallel fixed-order reduce or self-resetting atomic ws, no memset;
  swept on rou64/128/256, qkv32, poo32) + post_c.py + lab_c.py (LAB lskrows: lsk at m 64..256 with 2-8 CTA rows).
  Local: lsk2_test 912 ok (only var15 S=8 fails locally: smem>99KB), memcheck 0 errors, sk_test ALL OK, gate (FORCE_LSK, mocks) ALL OK.
  Hypothesis: qkv32/poo32/rou32 gain 1-2 us each from RBW>=2 or 2-row lsk (d32 load 1.195 -> ~1.23); rou128/256 -0.5 us w/o memset.

### B RESULT 6139a01c36284bd0 (cand_r2b.py, Triton TMA-descriptor sweep adopted in-run, no lsk) -> **1.221x [1.202, 1.239]**, 9/9, 3957.9 us
- TMA (tl.dot -> wgmma) never beats cuBLAS for BF16 m>=128 (qkv128 23.5 vs 20.0 addmm; poo128 28.4 vs 26.5; qkv256 33.4 vs 23.1;
  poo256 38.1 vs 33.0; unp/o 128/256 lose 0.5-5 us) -> BF16 m>=128 stays cuBLAS.
- TMA wins: router every m (atomic split-K + fill): rou256 D128/64/64/s16 13.09 vs 14.40 (judge 8.78 vs A's 9.38), rou128
  D128/64/64/s33 11.62 vs 12.48 (judge 7.73 vs A's T64/64/128/s16 7.53: cross-run, unclear), rou64 D64/64/64/s33 10.18 vs 10.43,
  rou32 D32/64/128/s16/st5 10.08 vs 10.88 (A's lsk L13 9.98), rou1/8/16 ~9.7 (lsk in A ~8.8-9.1: lsk better);
  o8/o16 D16/64/256/s1/st4S 9.66 vs 10.08/9.95 (judge o8 6.00 vs 6.16), o32 D32/64/256/s1 10.02 vs 10.30 (judge 6.36 vs 6.63), o64.
- Decision: fold TMA o8/o16/o32 (vs lsk o8/o16 from C, same-run compare in D) and TMA router m64/128/256; next: TMA + self-resetting
  atomic workspace (no fill kernel) for router m>=64.

- **D: 21c7e67a5d3846d3** launched 19:43 UTC (my check 2 of 5), file cand_r2d.py = base + table_a + lsk2 + lsk_sweep2 (LSK_TUNE off:
  A's LSK_TABLE frozen) + fold + sk (SK_TUNE off) + tma2.py (B's TMA kernel + ATOMIC=2 self-resetting workspace, no fill kernel) +
  fin.py (B's TMA winners frozen: o8/o16/o32/o64, rou64/128/256; then a same-run FINALISTS sweep, margin 0.15 us, on rou256/128/64/32,
  qkv32, poo32, o8/16/32, qkv16, poo16, unp16/32, rou16: lsk (all variants incl. new + 2-row) vs TMA vs TMA-aws vs sk vs Triton).
  Superset of C's sweep (C = same lsk/sk candidates without the TMA ones). Local gate (FORCE_LSK, mocks) ALL OK; TMA-aws eager+graph test OK.

- **F: fe4ba0d57bdb47b5** launched 20:04 UTC (my check 3 of 5), file cand_r2f.py = base_lean.py (base minus the dead wstream/tune/harvest
  code; identical tables locally) + same modules as D + cdn.py (flashinfer mm_bf16 cuDNN choice) + fsweep.py: D's finalists sweep
  PLUS (1) lsk m<=16 with cluster split S=3/5/6/7, (2) cuDNN/cuBLAS/addmm for BF16 m128/256, (3) router m>=64 TMA with 32-row tiles
  (+aws). Finalist sweep now also rejects PREC_GUARD choices less precise than F.linear at the bucket m. Local gate ALL OK.
  Plan: E = frozen(D's table) as soon as D returns (safe final); G = frozen(F's table) if F beats D.

- **E: c54b7bc2b4cc4b5e** launched 20:15 UTC (my check 4 of 5), file cand_r2e.py = FROZEN (no sweeps, no lab): base_lean + modules with
  tables_e.py = per-shape best of A (lsk m<=16 + rou1/8/16) and B (TMA o8/16/32/64, rou32/64/256), rou128 = A's Triton re-tile,
  picked by the judge per-shape times of A and B. Queue is >1 h (all tracks), so the safe frozen candidate goes in now instead of
  after D. Local gate ALL OK (TMA entries exercised with fewer stages locally). Expected ~1.278 (A 1.275 + B's o/router gains).

### Status 20:48 UTC
- Queue is ~1.5 h behind (team-wide FIFO; newest finished job was submitted 19:08). C/D/F/E all still queued; D/F/E likely return
  after 22:00, E possibly after my 22:45 return. E (c54b7bc2b4cc4b5e) is the frozen candidate; G (frozen from D/F's in-run finalists)
  only if those return in time.
- fork_fix.py (for any final with sk / TMA ATOMIC=2 entries): fork_state also clones the zeroed self-resetting workspaces. Local 2-stream
  stress, same bucket (router m256||m200, m128||m100): 0/240 bad with fork_state, 98/240 bad sharing one state (expected; same hazard
  class as round-1 F1). E has no such entries (its TMA router entries zero a fresh output + atomics), so E is unaffected.
- mkfinal.py <log> <out.py>: frozen build (base_lean + modules + fork_fix + tables parsed from the log's last [table+]) with --nolab.

### C RESULT b157635cb08b4108 (cand_r2c.py) -> **1.279x [1.260, 1.298]**, 9/9, 3776.9 us (A's lsk table frozen + narrow sweeps)
- **qkv32: sk MODE 0 (Triton split-K 3 with one-round-trip fixed-order reduce, no memset) 16.83 vs Triton s2 18.24 in-run; judge 12.94
  vs 13.94 (A).** poo32: lsk L5:16x1d1e 22.66 vs addmm 22.82 in-run; judge 18.97 vs 19.76 (A) / 19.44 (B). d32 load 1.195 -> 1.234.
- New lsk variants (RBW 2/4 at NB=4, 2-row grids) win nothing (qkv32 L8 17.98 vs 17.82; o16/o32/unp16/unp32 lose 0.2-1 us).
  lsk var15/16 with 1-CTA/SM padding fail to launch on H200 (cuda error 1; caught by the sweep) -- unexplained, unused.
- **sk MODE 1 (self-resetting atomic workspace, no fill kernel) LOSES to atomics + fill for the router**: m128 12.77 vs 11.84,
  m256 14.08 vs 13.28, m64 11.30 vs 10.34 -> the counter atomic + .cg reload + re-zero tail costs more than the fill node.
- LAB lskrows: lsk with 2-8 CTA rows at m>=64 is far slower (rou128 14.8+ vs 12.0; qkv128 47+ vs 19.9; poo128 75+ vs 26.8) -> dead end.
- Decision: G = E's table (A+B) + qkv32 sk-R s3 + poo32 lsk L5 + fork_fix, frozen; launch now (queue ~1.5 h).

- **G: 90e5719608d64036** launched 20:58 UTC (my check 5 of 5; server left 2 = the fix-stage reserve), file cand_r2g.py = FROZEN
  (--nolab: no LAB flag/hook, no sweeps run): base_lean + table_a + lsk2 + lsk_sweep2 + fold + sk + tma2 + fin + fork_fix + tables_g.py
  (= E's table + qkv32 sk-R s3 + poo32 lsk L5). Local gate ALL OK (also with every TMA/sk entry exercised at fewer stages).
  Expected ~1.285-1.29 (C 1.279 + B's o8/o32/rou32/rou256 TMA gains). **G is the proposed final once it passes; E is the fallback.**

### cand_best.py (21:15 UTC) = cand_r2g.py (md5 above in shell log; identical copy). Its own check G 90e5719608d64036 is PENDING (queue).
- Fallbacks if G fails: E (cand_r2e.py, c54b7bc2b4cc4b5e, pending) = same minus qkv32-sk/poo32-lsk; then dev/tough/cand_best.py (1.198-1.202x).
- Every table entry of G was measured on the H200 in a passing check: lsk m<=16 + rou1/8/16 (A 126c2749), TMA o8/16/32/64 + rou32/64/256
  (B 6139a01c), qkv32 sk-R + poo32 lsk (C b157635c), rou128 Triton re-tile (A), the rest = round-1 table (tough cand_best).

### Round-2 summary (21:35 UTC; queue head is at jobs submitted 19:18, so D/F/E/G will return after this agent's 22:45 cut-off)
Results (real checks): A 126c2749 **1.275x [1.256, 1.294]** (lsk); B 6139a01c 1.221x [1.202, 1.239] (Triton TMA, no lsk);
C b157635c **1.279x [1.260, 1.298]** (A frozen + qkv32 sk + poo32 lsk). Round-1 best was 1.202x (check) / 1.192x (board).
Pending: D 21c7e67a (finalists sweep), F fe4ba0d5 (D + lsk S=3..7, cuDNN m>=128, TMA 32-row router), E c54b7bc2 (frozen A+B),
G 90e57196 (frozen A+B+C = cand_best.py).
Decision rules for whoever fetches them (okc status <job> --json; profiles land in dev/r2/profiles/):
- G passed -> cand_best.py (== cand_r2g.py) is the final proposal. G failed -> read the failing case; E passed -> copy cand_r2e.py
  to cand_best.py; both failed -> dev/tough/cand_best.py remains the verified frozen file.
- D/F: their FIN lines are same-run finalist timings. If a shape's winner differs from G's entry by > 0.3 us (in-run), a frozen G2 =
  `python dev/r2/mkfinal.py <log> dev/r2/cand_r2g2.py` (R2_EXTRA=cdn.py if a cdn entry won) needs one more check. Expected only
  small items there (TMA-aws for the router will likely lose, as sk-aws did in C).
Remaining gaps (judge us vs ~bytes/4.3 TB/s + 2.3): BF16 m>=128 at cuBLAS parity (qkv128 ~16.5 vs ~11.7, poo128 ~22.8 vs ~18.6,
qkv256 ~19.5, poo256 ~29.5) -- Triton TMA, deep_gemm, cuDNN, cuBLASLt algos and multi-row lsk all lose or tie; needs a real
Hopper wgmma + cluster-split-K kernel (CUTLASS/CuTe DSL). Router m128/256 ~7.6/9 vs ~5. m<=16 shapes are within ~0.3-0.6 us of the
practical floor. Lossless compression (parked) remains the biggest lever for m<=32.
