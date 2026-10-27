# prefill_layer: rental plan (Sat 2026-10-24 test block, Sun 2026-10-25)

Manifest: `h200/experiments/prefill_layer.py` (toolkit track key `prefill`; names `prefill.sat.*` / `prefill.sun.*`).
`experiments/prefill.py` is now an empty stub (old entries kept as `_SUPERSEDED`), so nothing double-schedules.
Pinned files: `h200/candidates/prefill_layer/` (`PINNED.json` = source path + sha256). Helpers in `tools/`, outside the
tournament and preflight globs.

## Where we stand (00:00 UTC Oct 24)
- Board: submission.py = cand_sweep1, check f41c1f67 **1.013x** (Marlin MoE everywhere; MoE is 65-70% of every shape).
- Root cause of every deq-path failure (check 2, r2c at T=3012, the r2b/r2d guard reverts): `_align_kernel` zeroed `cnt`
  while other warps were still loading it. That fails about 1 replay in 3 on H200 and was never seen on sm_120.
  It's fixed in cand_f1 / r2b_fz / r2c-f (local test_align_race: 0/1500).
- **cand_f1** (pinned `10_f1.py`, identical bytes) = frozen: deq scratch + Triton bf16 grouped GEMMs at T=3012/16384,
  Marlin at 753, fa3c on full shapes with context. prepare() replay-validates and falls back to Marlin per bucket
  (prints `[validate] moe T... -> ok|FALLBACK`; the manifest parses it as `val_moe16k` / `val_moe3012`). Expected if it
  holds: first-turn ~1.45x, turn 4 ~1.1-1.2x, turn 1 ~1.02x, so geo ~1.2x.
- Queued checks: **e15271ba (F1)**, 9268a22a (r2e as launched, i.e. racy, but its sweep tables answer "TMA deq
  GEMMs?"), 6114f0df (F0, racy).

## Saturday (switches on F1's check; refresh `check_state.json` LOCALLY before the rsync)
`PATH=$HOME/.okc/bin:$PATH python3 h200/candidates/prefill_layer/tools/check_state.py` (read-only okc status;
override with `OKC_PREFILL_F1=pending|pass|fail`). Run: `-- --only 'prefill.sat.*'`. If the block is tight, cut
from the bottom.

| F1 check | entries (order) | min |
|---|---|---|
| pending | f1_gate (tests + shapes 5,2 paired, every rep checked, kernel tables) → moe_port_probe → ncu_f1_moe16k | 6.7 |
| pass | f1_nearby_deq (T=2048 / T=4096 nearby shapes, deq bucket) → moe_port_probe → ncu_f1_moe16k | 5.0 |
| fail | f1_replay_debug (12 judge-like replays of the failing shape) → f1_replay_marlin (MoE forced to Marlin) → moe_port_probe → ncu | 7.0 |

Rules:
- **f1_gate**: ask Yannic to submit cand_f1.py if all of these hold:
  - tests 5/5
  - all 12 checked reps pass
  - `val_moe16k=ok` and `val_moe3012=ok`
  - paired speedup ≥1.30 on shape 5 and ≥1.08 on shape 2

  If it passes but shows a FALLBACK or runs slower, keep submission.py and go to Sunday r2e sweep + ncu. Any failed check means no submit; go to the debug entries.
- **moe_port_probe** (no code; the moe_w4a16 incumbent has the same expert dims, timed paired vs Marlin at bs 753 normal/skewed and bs 3012 skewed):
  - ≥1.20x at bs753: build prototype D (port it into the T=753 bucket; turn 1 is ~65% Marlin).
  - ≥1.65x at bs3012 skewed: it also beats F1's deq there.
  - <1.10x: drop D.
- **ncu_f1_moe16k** (fast set, G1/G2/dequant at shape 5):
  - tensor pipe ≥80%: the GEMMs are near the roof, so put Sunday code into D/B.
  - <70% with long_scoreboard/barrier/wait stalls: TMA / warp-specialized deq GEMM (C).
  - dequant <3 TB/s: use wider dequant tiles.

## Sunday (prioritised; all `needs` gpu+sglang; refine after Saturday)
1. `sun.f1_full8` (420 s): all 8 shapes + tests, paired. Skipped automatically if F1's check passed.
2. `sun.r2e_moe_sweep` (150 s): battery MoE sweep of r2e with the fix (TMA, pre-gather, Marlin bsm). A config ≥3%
   faster that validates → freeze F2. Skip if 9268a22a's log already has clean tables.
3. `sun.tournament_new` (incumbent F1, shapes 5/4/2/0, paired duel >1%): the slot for new code. Drop files as
   `h200/candidates/prefill_layer/4*_*.py`.
4. `sun.ncu_f1_g1_full` (180 s): only if Saturday's tensor pipe was <75%.
5. `sun.ncu_sglang_marlin753` (150 s), `sun.f1_nearby` (200 s), `sun.nsys_f1_s5` (150 s).
6. `sun.tournament_r2f_dg` (P4): only if the dg path looks competitive (check 9018aaf0's LAB dg ran at 182 TF on the
   padded layout).

needs_code (build between Sat and Sun; drop the result as `4*_*.py`):
- **A. F2 freeze**: run `problems/prefill_layer/tests/freeze_r2.py cand_r2e.py <log> cand_f2.py` from the rental's
  r2e sweep log (or 9268a22a's log), check it with `tests/test_frozen_mock.py`, pin it as `40_f2.py`.
- **D. moe_w4a16 kernel for T≤3012** (if the probe says go): call the moe track's frozen W4A16 path as a new MoE
  choice ("w4", ...) in F1's dispatch for bucket 753 (and 3012 if it wins). Keep F1's align/wsum contract; it must go
  through `_validate_frozen`.
- **C. deq GEMM, wider/TMA**: add `--deq-wide` to tools/battery.py, monkeypatching `_deq_cfgs`:
  - BM 128/256, BN 128/256, BK 64/128, stages 3-5
  - GM 4/8/16, TMA 0/1/2, warp_specialize

  Target ≥700 TF: G1 3.0→2.5 ms and G2 1.5→1.25 ms, about −7% on shape 5.
- **B. dequant on the router's side stream** (after routing, overlapping the pooler GEMM): −0.25 ms at T=3012 (~8% on
  shape 2) and −0.4 ms at T=16384, *if* cuBLAS leaves SMs free. sun.nsys_f1_s5 tells. May need an SM carve-out for
  the pooler GEMM.

## Local verification (RTX 5070 Ti, through dev/gpurun)
- `run_all.py --validate`: 0 errors (1 warning: tournament_new has no files yet). The `--dry-run` plans for all
  three F1 states and for Sunday print the tables above.
- judge_replica on `10_f1.py`:
  - shape 0, stand-in SGLang, `--check all --kernels`: ok
  - `--tests-only`: 5/5
  - the fields cache misses on the first run and hits 2/2 on the rerun

  On sm_120 the deq configs need 147 KB smem (limit 101 KB), so F1's guard falls back. That's expected; H200 has
  227 KB.
- `run_all.py --only prefill.sat.f1_nearby_deq` end to end: ok; `val_*` parsed; every rep of both nearby shapes passes.
- tools/battery.py:
  - `--what replay` on F1: eager + 2 replays PASS, METRIC line OK
  - `--what moe` with r2e: sweep runs; local smem/OOM rejections only
- moe_port_probe command (moe incumbent, ad-hoc bs 753/3012): ok.
- ncu.sh with the sat.ncu args: the driver reaches the profiled kernels, then exits 3 (counters admin-only here).
- No CUDA was added, so there was nothing to nvcc.

## Toolkit notes (for Integrate / Fix)
- Track naming: the toolkit uses `prefill` (experiments/prefill.py, candidates/prefill/) but this stage uses
  `prefill_layer`. I stubbed prefill.py rather than delete it. preflight's per-track candidate count still looks at
  `candidates/prefill/`.
- preflight.sh checks EVERY `candidates/*/*.py` for the `# okc:` first line, including `_`-prefixed helpers that the
  README says are ignored. That's why helpers live in `candidates/prefill_layer/tools/`.
- go.sh always passes `--plan-name 60|120`, so an entry with `plans=("saturday",)` alone is dropped even with
  `--only`. I tag `plans=("saturday"|"sunday", "60", "120")`. Override the plan with `go.sh N -- --plan-name saturday`
  (the last value wins).
- The `ncu()` helper has no switch for ncu.sh's whole-graph pass (one more full process). I appended
  `--no-graph-totals` by hand; a `graph_totals=False` parameter would be cleaner.

## Integrate stage, 2026-10-24 00:30 UTC
- check_state.json refreshed (h200/prep_rental.sh runs tools/check_state.py): F1 e15271ba still pending, old racy r2e
  9268a22a FAILED (expected: built before the align fix), F0 pending. So prefill.sun.r2e_moe_sweep stays on Sunday's
  list (no clean judge tables for the TMA question).
- Saturday order: f1 branch item first in the whole test block, moe_port_probe third, ncu after the 30-min cut.

## Fix stage, 2026-10-24 01:15 UTC
- `tools/check_state.py`: a pass at < 1.05x or with a FALLBACK `[validate]` line is now `pass_fallback`; the manifest
  runs the F1 gate for it (like pending), not the nearby check.
- F1 gate rule: read `sglang_time_median_dpct` first (replica uses the default router, not the judge's router_load
  targets); |d| > 5% -> the 1.30 / 1.08 thresholds are not judge-comparable, the okc check decides speed. est 200 ->
  260 s (cold Triton JIT + tests + validation replays).
- MoE port probe: the 3012 comparison (moe problem's synthetic skew vs F1's prefill-router 1.59x) is indicative only.

## Plan refresh, 2026-10-24 ~05:00 UTC (every queued check returned)
F1 e15271ba passed 1.197x and is the prefill submit candidate (pinned 10_f1.py, content_hash MATCH); r2e 9268a22a and
F0 6114f0df failed (racy pre-fix builds). check_state.json refreshed -> F1_STATE "pass". `sat.f1_nearby_deq` (2 shapes)
became `sat.f1_nearby_tsweep`: all 6 nearby shapes + T 1536 / 7000 / 7168 at the bucket edges (_t_bucket: 753|3012 at
T=1506, ties to 753; 3012|16384 at T~7025), 4 reps each, every rep checked, one process (230 s). `sat.ncu_f1_moe16k`
moved in front of the 30-minute cut. Rules: PLAN_SATURDAY.md section 3 items 2, 6, 10.
