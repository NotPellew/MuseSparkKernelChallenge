# moe_w4a16 on the H200 rental (track agent, 2026-10-24 ~00:00 UTC)

Manifest: `h200/experiments/moe_w4a16.py` (toolkit track key `moe`; `experiments/moe.py` is now an empty stub so
nothing runs twice). Day tags: `plans=("saturday"|"sunday", "60", "120")`, `sat_`/`sun_` in every name,
`[saturday]`/`[sunday]` at the start of every `decides`. Select with `go.sh N -- --plan-name saturday --only 'moe.*'`.
Pinned files and provenance: `h200/candidates/moe_w4a16/SOURCES.json`.

## State going in
- Incumbent = submission.py = `cand_tune3_frozen_bf16nw.py` (sha 153b2575..., check 296cb762 **1.578x**; scored
  run 516a7e8d still queued). The rental runs its frozen copy `h200/calib/moe/cand_tune3_frozen_bf16nw.296cb762.py`.
- Overnight checks: r4a_lab 1ec77642 1.572x, r2a 1.548x, r3a 1.547x. None beats the incumbent overall, **but r4a's
  cp.async-ring (CPA) table won big at bs128/bs256**: judge 271.4 / 359.8 us vs 281.8 / 378.4 for the incumbent.
  It lost overall because its code was bloated (knob code compiled in) and its bs1/bs32 picks were noise.
- Still queued at 23:40 UTC (read-only `okc status`): r6_c3t 3166ada8 (lean r6 build on the F1 table), r5a_lab
  25c33973 (compact CPA sweep), r6c8_lab f868e0f2 (lean reg vs CPA sweep). Check them before the block. If they are
  back, r6_c3t answers the hybrid's bs1/8/32 entries (same build, same entries), and r6c8 may give a better table.

## Candidates (built with the track's own `freeze_r6.py`; the track dir was not touched)
| file | what | local gate |
|---|---|---|
| `10_hyb_r6_c6big.py` | lean r6 (all knobs compiled out, BF16 norm weight, dup-expert fix, harness stripped): F1 table at bs1/8/32, C6 winners at bs16 (k4d1m3c3+k2d2m2c2) and CPA k2r2n2s2m2 for both GEMMs at bs128/256 | eager all x2 46/46, graph all x2 46/46, duplicate experts OK, bs 1100/1024/640-skewed/48 PASS, sm_90 build 24 s, SASS 25-40 KB (bs256 K1 **37.6 KB**, incumbent 75 KB) |
| `20_hyb_r7_c6big.py` | the same table on r7 (CPA kernels prefetch x XD=2 chunks ahead in registers) | same, all PASS |
| `sunday/r7c8_lab.py` | LAB sweep file (TUNE=True), the C8 sweep on the r7 source; for Sunday only | sm_90 build OK (36 s) |
| `lab/bulkring_probe.py` | NEW: cp.async.bulk + mbarrier weight-ring bandwidth/overlap probe vs a register double buffer | nvcc -arch=sm_90a -c OK; ran on sm_120 |
| `lab/import_probe.py` | NEW: does `humming` / SGLang `FusedPostExpertNormWeightedSumTRTLLM` import, with signatures | ran locally (both missing locally, as expected) |

Expected hybrid gain from the judge's own numbers: geo 1.578 -> ~1.605 (+1.7%; +1.5% from bs128/256 alone).

## Saturday (~8.5 min of my share + the 3.5-min calibration in the calibration block)
| order | entry | est | decides / rule |
|---|---|---|---|
| P0 | `moe.lab.sat_imports` | 25 s | humming=1 -> code the humming A/B tonight; k3_trtllm=1 -> code the K3 A/B; else drop them |
| P1 | `moe.calib.sat_bf16nw` | 210 s | calibration block: replica-vs-judge bias; fills the SGLang cache; stands in for the tournament's incumbent run |
| P2 20 | `moe.tournament_sat_hyb` (+ duel) | 120 + 110 s | **submit decision**: adopt `10_hyb_r6_c6big.py` (one okc check of that exact file, then Yannic submits) if tests 5/5 and the paired duel (all shapes, every rep checked) gives >= 1.005 with CI low > 1.0; otherwise keep the incumbent. If hybrid bs16 is >= 1% slower than the incumbent's bs16 in replica.json, refreeze without `--override 16=...` first |
| P2 30 | `moe.lab.sat_bulkring` | 75 s | Sunday direction. VERDICT S1_GO (bulk read >= 4.0 TB/s at <= 2 CTAs/SM, W8 overlap <= 1.15 x max, reg/bulk >= 1.15) -> Sunday code = bulk weight ring in K1; S1_WEAK -> only the W2 prefetch + deeper CPA stages; S1_NO_GO -> dequant-once / table work |
| P3 20 | `moe.ncu.sat_inc_bs32` | 90 s | bs32 K1/K2 fast set: long_scoreboard on top and DRAM < 70% -> bytes in flight (S1); issue > 60% or math/mio on top -> S2; no_instruction > 10% -> icache |
| P2 60 | `moe.sat_xd_r7_vs_r6` | 90 s | if time allows: r7 vs r6 hybrid, paired, shapes 4,5, tests included; >= 1.010 with CI low > 1.0 -> r7 file replaces r6 as the submit candidate |

## Sunday (runnable now; priority >= 60, in this order of value)
1. `moe.nearby.sun_hyb_vs_inc`: paired nearby guard for the hybrid (keep it submitted only if the nearby geomean is
   >= 0.98 and no shape is < 0.90 vs the incumbent).
2. `moe.ncu.sun_hyb_bs256`, `moe.ncu.sun_inc_bs1`: what bounds the bs256 CPA kernels; how much of bs1 K2 waits for
   weights, which sizes the W2-prefetch win.
3. `moe.lab.sun_r7c8_sweep` (420 s): a fresh lean table for all buckets. Run it if C8 has not returned or if XD won.
   Then freeze with `freeze_r6.py --src moe_cuda_src_r7.py --drv driver_r7.py --noknobs --strip`, run final_gate.sh,
   and do one okc check.
4. `moe.ncu.sun_sglang_bs32`, `moe.nsys.sun_hyb_bs128`, `moe.nearby.sun_incumbent` (comparison / record).

needs_code (listed in `SUNDAY_NEEDS_CODE` in the manifest; to be built Saturday evening, nvcc sm_90a + final_gate.sh):
1. S1 K1 bulk weight ring, if the probe says GO or WEAK. One producer warp, cp.async.bulk 8-32 KB stages,
   full/empty mbarriers, and the existing dequant + mma.sync. K2 follows.
2. S3: K2 starts its W2 ring before `griddepcontrol.wait`. Most of the gain is at bs1/bs8.
3. K3: A/B against SGLang `FusedPostExpertNormWeightedSumTRTLLM`, if it imports. Keep BF16 weights and the
   duplicate-expert crediting.
4. humming A/B lab script, if it imports. This is a reference point only.
5. S2 dequant-once for bs >= 32, if ncu says the kernels are issue-bound.

## Local verification (sm_120, correctness and tooling only)
- `run_all.py --validate`: 0 errors from moe. Dry-runs: Saturday 12.0 min incl. calibration (8.5 min my share);
  Sunday 26 min.
- Real local `run_all --plan-name saturday --track moe`:
  - calib ok, 5.5 s.
  - Tournament reused the calibration (same sha) and ran the hybrid with 5/5 tests.
  - The ranking was written. No duel ran: the local vs_incumbent was 0.99, and local timings mean nothing.
  - The XD A/B (paired `--vs`) was ok, 5/5 tests.
- With `--caps +h200,+sglang,+ncu`, the import probe and the bulk-ring probe both ran ok (VERDICT parsed into the
  metrics). The ncu entry reached ncu and was recorded "skipped (rc 3)", because the counters are blocked locally.
- `judge_replica.py` on the hybrid, shape 0, `--reps 4` with the okc-profile stand-in: ok, 5/5 tests.
- `profile_one.py --list`: the kernel regex `moe_gemm` matches K1 and K2 for both the incumbent and the hybrid.

## Toolkit notes (for Integrate/Fix)
- `analyze.py` puts shell experiments in its metrics table only for P0/P4 (`section_other`). The P2 bulk-ring
  VERDICT therefore shows up only in results.jsonl and the logs, not in REPORT.md.
- `preflight.sh` counts candidates per old track dir (bf16/attention/moe/decode/prefill), so it shows 0 now that
  tracks use problem-named dirs. It currently FAILS on `candidates/decode_layer/_make_variants.py`, which has no
  `# okc:` header; that file belongs to the decode track, not this one.
- Passing `duel_est_s=` to `common.tournament()` through **kw would raise a duplicate-keyword TypeError, so the
  manifest sets it after the call.
- The all-track `--plan-name saturday` dry-run selects about 106 min of work for a 45-min block. Here the moe
  bulk-ring probe and the ncu entry fall out, so the Integrate stage has to trim.

## Integrate stage, 2026-10-24 00:30 UTC
- **r5a_lab 25c33973 returned 1.0003x: its prepare self-test FAILED on the judge's H200** (`self-test failed bs=40
  normal: rel err 4.531e-01` -> SGLang Marlin fallback; build 80.8 s, 68 variants). The pinned hybrids (r6 / r7
  compact CPA ring family) run the same self-test (bs 1/5/40/128/257) and would fall back the same way: tests pass,
  ~0.6x of the incumbent. moe.tournament_sat_hyb now parses `fused=` (fused path ok | using SGLang Marlin fallback) and
  `selftest_fail=` from each file's log; read them first. If the fallback reproduces on the rental, the hybrid is out
  for Saturday and the bs=40 case (which bucket / variant serves it in r6) is the first Sunday debugging item.
- common.tournament() now takes duel_est_s= (the manifest's post-call assignment still works); ncu() takes
  graph_totals=False. analyze.py now reports shell experiments of every phase (bulk-ring VERDICT included).
- Bucket detail: bs=40 maps to bucket 32 (nearest in log space). r5a's bucket-32 DEFAULTS entry is K1 (8,2,1,1,1,0,3)
  s3 / K2 (8,1,1,1,2,0,2) s2, the same tuple as 10_hyb_r6_c6big's bucket 32 (r5a adds 9 lab-knob fields, all 0).
  So the failing case is the hybrid's own bs32 path on a different kernel build (r5 lab vs r6 lean): if r6 shares the
  r5 code path for that tuple, the fallback will reproduce. Worth a local diff of the r5 vs r6 bucket-32 kernels
  before the block.
- The judged incumbent (tune3 bf16nw, 296cb762) has the same bucket-32 tuple and passed the same self-test on the
  judge, so the tuple is fine on the old kernels: the r5a failure comes from the r5 kernel code (or r5a's lab
  knobs). The risk for Saturday is exactly how much r6 shares with r5 on that path.

## Fix stage, 2026-10-24 01:15 UTC
- Duel rules (hybrid adopt, XD A/B) now read the UNFLOORED bootstrap CI: `ci_raw_lo` in progress.log,
  `speedup_ci_raw` in replica.json. The judge-style CI keeps its +-1.5% floor and could never confirm the expected
  +1.7% reliably. Point thresholds unchanged (1.005 / 1.010).
- New branch on check 3166ada8 (r6_c3t: same lean r6 build, same bucket-32 tuple, same prepare self-test):
  `experiments/moe_w4a16.py` `c3t_state()` reads its saved log/json. fallback -> `moe.tournament_sat_hyb` disabled,
  `moe.sat_hyb_selftest_repro` (hybrid prepare on shape 2, no tests, 100 s, parses fused= / selftest_fail=) runs
  instead; fused_ok / pending -> tournament as planned. Tested on synthetic logs (r5a's log -> fallback).
- bs16 refreeze rule now uses the duel's per-shape paired_ratio (< 0.99), unpaired times only without a duel.
- Builds now persist: go.sh sets TMPDIR=/okc_cache/tmp (host disk), so moe_w4a16_<hash> build dirs survive a resume
  and Sunday; stale `lock` files there are cleared at container start and after a killed experiment.

## Plan refresh, 2026-10-24 ~05:00 UTC (every queued check returned)
- r5a 25c33973 1.000x, r6c8 f868e0f2 1.002x, r6_c3t 3166ada8 1.001x: all three ran SGLang Marlin after
  `self-test failed bs=40 normal: rel err 0.45-0.54`. r4a 1ec77642 passed with the same DEFAULTS, the same self-test
  and the same bucket-32 K1/K2 variants (`[regs]`: K1k2r1n1d1m3 80r0L3o, K2k1r1n1d2m2 128r0L2o in both). The r4 -> r5
  source diff is only the CPA ring's runtime stage index and moe_combine's duplicate-expert gate crediting.
- Local sm_120 does not reproduce: all bs 1-257, every bucket choice at bs=40, the H200 grid emulated (132 SMs x 3
  CTAs/SM), NaN-poisoned inter/y/out, pdl 0/1, x5 repeats, single-expert routing and the kernel-by-kernel split all pass.
- Saturday: `moe.tournament_sat_hyb` and `moe.sat_xd_r7_vs_r6` are off (both hybrids run the failing self-test);
  `moe.sat_hyb_selftest_repro` is superseded by `moe.lab.sat_selftest_diag` (`lab/selftest_diag.py`, 110 s): the
  hybrid's prepare as the judge runs it, then bs sweep, per-bucket choices, K1/K2 cross, kernel-by-kernel split (y rows
  vs an fp32 per-slot reference, combine vs a torch combine of the same y), pdl / CTAs-per-SM / emulated-SM grid,
  poisoned scratch, repeats, single-expert routing, and the incumbent through the same steps as the control. Rules:
  PLAN_SATURDAY.md section 3 item 1.
