# bf16_proj on the H200 rental (Sat 2026-10-24 / Sun 2026-10-25)

Manifest `h200/experiments/bf16_proj.py` (names `bf16.sat.*` / `bf16.sun.*`, `plans=("saturday",)` / `("sunday",)`;
select with `go.sh N -- --plan-name saturday`). `experiments/bf16.py` is now a stub (its untagged entries would
have run in every plan, the Saturday one included); its docstring says where each old entry went.
Pins: `h200/candidates/bf16_proj/` (`PINS.json`: source, sha256, okc job, okc content hash verified).

## State (2026-10-24 00:00 UTC)
- Board: submission.py 1.192x (4b1fbcd4). Round 2 checks: A 1.275 (lsk), B 1.221 (Triton TMA), **C 1.279x
  [1.260, 1.298] (b157635c)**, **D 1.278x [1.259, 1.297] (21c7e67a, returned 23:34 UTC, passed)**. Queued: E c54b7bc2,
  F fe4ba0d5, **G 90e57196 (= dev/r2/cand_best.py, the track's proposed final)**.
- What C changed: A's lsk table frozen + narrow in-prepare sweeps. It is NOT frozen (TUNE=False globally, but
  LSK_TUNE=True, SK_TUNE=True, LAB lskrows run in prepare). Its new winners: qkv m32 = one-kernel Triton split-K s3
  with a one-round-trip fixed-order reduce (judge 12.94 vs 13.94 us), pooler m32 = lsk L5 (18.97 vs 19.76).
- The frozen variant of C's winners already exists: **G** = A's lsk table + B's TMA entries (o8/16/32/64, router
  32/64/256) + C's two winners + fork_fix, all TUNE flags off. A separate freeze of C alone would be a subset of G
  except router m32 (C kept lsk L13; G has TMA; D's same-run finalists: lsk 9.82 vs TMA 10.02 us). D's in-run
  `[table+]` = G except router32 lsk and router128 TMA (tie): frozen mechanically as `20_r2g2.py` (mkfinal; the same
  build pipeline reproduces cand_r2g.py from tables_g.py except one comment line).

## Before the rsync
`export PATH=$HOME/.okc/bin:$PATH; for j in 90e5719608d64036 c54b7bc2b4cc4b5e fe4ba0d57bdb47b5; do okc status $j --json >/dev/null; done`
(read-only; saves the profiles to dev/r2/profiles/). The manifest reads them at load time:
G passed -> `bf16.sat.calib.r2g` (calibration, no re-test); G pending -> `bf16.sat.tournament` (G with tests vs the
calibrated board file, compared with C's profile); G failed -> `bf16.sat.r2g_tests_only` + E as lead (alt/r2e.py).
Then `run_all.py --dry-run --track bf16 --plan-name saturday` shows which branch is active.

## Saturday (~5.5 min test block + 2.2 min in the calibration block)
| order | entry | est | decides | rule |
|---|---|---|---|---|
| P1 | sat.calib.submission | 130 s | replica bias per shape (board file, paired SGLang); fills the SGLang cache, incumbent run of the tournament | median abs d% <= 3% and speedup within 2% of 1.192 -> numbers judge-equivalent after bias; > 5% -> bias table only, Sunday runs flushgate first |
| P1/P2 | sat.calib.r2g (G passed) or sat.tournament/10_r2g (G pending) | 110 / 140 s | lsk/TMA/sk family bias; or: G correct on H200 and >= C | calib: family offset > 3% -> judge Sunday files only vs the lead in-session. Tournament: tests pass and bias-corrected >= 1.272 -> G stays the submit proposal (Yannic decides); a test fails -> no G submit, fall back to E/C; < 1.265 -> fix shapes > 0.3 us slower than C's judge times |
| P3 | sat.ncu.r2g_multi | 150 s | DRAM/SM/tensor %, grid, stall_no_instruction on qkv1 (lsk), qkv32 (sk), qkv/pooler m128 + m256 (cuBLAS), router256 (TMA+fill) | cuBLAS m>=128 tensor < 60% and DRAM < 75% (or splitK reduce > 1 us) -> Sunday #1 = wgmma cluster split-K GEMM; both > 80% -> go to router m>=64. no_instruction > 10% on lsk/sk/TMA -> SASS shrinking Sunday; < 5% -> icache closed. sk qkv32 < 3.5 TB/s -> stream-K variant |
| P3 | sat.battery_topo | 45 s | cluster capacity of the rental die vs the judge's (S8 15, S4 30 at 116 KB) | same -> lsk timings comparable; fewer -> lsk offsets are die effects, prefer S<=4 lsk configs within 0.1 us |
| extra | sat.nearby.r2g | 160 s | 40 nearby shapes, 20 reps, paired | geomean >= 1.10 and min >= 0.97 -> submit-safe; else fix that (layer, m-bucket) before the final submit |

ncu: one process for all 7 shapes (`candidates/bf16_proj/tools/ncu_multi.py`, ncu.sh's fast metric set; a
`torch.cuda._sleep` marker kernel opens each shape's range, the export is split per shape). ncu.sh would need 7
processes x a ~40 s prepare. Exit 3 when counters are blocked (verified locally).

**Demoted to Sunday P4: wstream icache diag** (`h200_battery.py diag`). wstream is dead code since lsk (A 1.275x);
m<=16 shapes sit within 0.3-0.6 us of the practical floor; ca88's SASS-size probe already measured the icache cost
(128 KB ~ +31 us, 32 KB ~ +2 us); the Saturday ncu reads stall_no_instruction on the live lsk/sk/TMA/cuBLAS kernels,
which is the part that can still change a bf16 decision. Its result is lab data for the big MoE/decode kernels.
Note: the battery's suggested `ncu -k regex:'wstream|_skinny' -c 9` only catches the first Triton launches (launch
order); profile wstream with its own regex if it is ever run under ncu.

## Sunday (prioritised; refine with Saturday's results)
1. sun.calib.submission (+ sun.calib.r2g): fresh-session bias; incumbent run of the tournament.
2. sun.tournament vs the lead: 20_r2g2 (+ alt/r2f_sweep.py if F's check never returned; + any 30_*/50_* frozen file
   dropped later), paired duel at > 0.3%. Adopt only with vs_incumbent >= 1.003 and duel >= 1.003, tests passing.
3. **needs_code: Hopper wgmma swap-AB GEMM with cluster split-K / stream-K for BF16 m>=128** (qkv/pooler/unpooler 128
   and 256; CuTe DSL 4.8 or CUDA wgmma + TMA, 2-4 CTA cluster with x multicast, DSMEM reduce). Gap of C's judge times
   vs the judge's SOL + 2.3 us: pooler256 ~10 us, qkv256 ~7.5, qkv128 ~6, pooler128 ~6, unp256 ~4.5 (pooler256 is
   compute-bound: 17.2 GFLOP; cuBLAS reaches ~600 TF there). v32 1.107x and v16 1.17x are the
   weakest loads; -10 us on v32 is worth ~+2% geo-mean). Prototype on the rental (sm_120 has no wgmma), drop as
   50_*.py. Adopt per (layer, bucket) at >= 0.3 us in-run win with PREC_GUARD parity vs F.linear.
4. **needs_code: router m>=64 hi/lo kernel** (7.7 / 9.6 us at m128 / 256 vs ~2.2 / 2.7 SOL): wgmma FP32-accumulate
   hi+lo with fewer atomics, or PDL to hide the ~1 us fill node. Only after the Saturday ncu splits atomics / MMA / fill.
5. sun.nearby_full.r2g (judge repetitions) before any final submit.
6. sun.ncu full set on pooler256 (nvjet), qkv32 (sk), router256 (TMA + fill); sun.ncu.sglang_poo256.
7. needs_code (mechanical): G3 = `python dev/r2/mkfinal.py <F log> h200/candidates/bf16_proj/30_r2g3.py`
   (R2_EXTRA=cdn.py if a cuDNN entry won) if F's FIN lines show a winner > 0.3 us over G's entry.
8. needs_code (small): lsk var15/16 launch failure on H200 (cuda error 1 at 120832 B dynamic smem with 1-CTA/SM
   padding, C's log): probe cudaFuncGetAttributes / max dynamic smem / cluster occupancy for those configs.
   Low value (those variants lost or never ran), but it is H200-only.
9. P4: battery diag (above), flushgate (P1, only if Saturday missed by > 3%), flush128 / nogate / writeflush.
Lossless compression stays parked (Yannic's call); the compression track has its own manifest.

## Toolkit observations (for the Integrate / Fix stages)
- Tournaments drop candidate files whose name starts with `_` even when listed explicitly (tournament_files):
  conditional fallbacks therefore live in `candidates/bf16_proj/alt/` under plain names.
- Old untagged manifests run under every `--plan-name` (entries without `plans` are never filtered) -> stubbed bf16.py.
- Re-verified locally after the fix stage: `judge_replica.py` on the 5070 Ti (G, shapes 0/10/29, 9/9 tests, stand-in
  SGLang from C's profile, REPLICA_SUMMARY parsed; G2 tests-only 9/9), run_all `--validate` 0 errors for bf16,
  `--dry-run --plan-name saturday|sunday` plans as above, ncu_multi driver on all 7 shapes + blocked-counter exit 3,
  battery topo (parse regexes match). Not testable here: ncu counters (RmProfilingAdminOnly=1), SGLang baseline.

## Integrate stage, 2026-10-24 00:30 UTC
- Saturday order (h200/order_saturday.txt): calib.submission first in the calibration block (calib.r2g right after
  it when G passed), tournament / r2g_tests_only at test position 4, ncu multi at 10, battery_topo at 15, nearby at
  18 (inside the 40-min cut). G/E/F all still queued at 00:30 UTC; prep_rental.sh fetches them before the rsync.

## Fix stage, 2026-10-24 01:15 UTC
- bf16 G rule restated: the rental run is a correctness gate (tests + every rep checked); the speed decision is G's
  own okc check (90e57196). The 1.272 vs 1.279 margin was finer than the board-file bias transfer (different kernel
  families). Only a gross miss (< 1.24 bias-corrected) produces a Sunday fix list.
- Branch G and E both failed -> lead C has in-prepare sweeps (LSK_TUNE / SK_TUNE): calib.r2c and nearby.r2c are now
  dropped in that branch (they would time out) and the ncu multi runs on G's frozen file (`NCU_FILE`).
