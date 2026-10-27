# Pre-submit review: cand_r14_fm.py (check 3c73ea2804d64be1 = 1.694x [1.669, 1.720], 5/5)

- **Reviewer:** Opus pre-submit agent, 2026-10-24, 15:20-15:35 UTC.
- **Board file:** cand_r11_f3.py (1d9780b0f6f24c10 = 1.677x, 36d19a1c051a4cf7 = 1.677x).
- **Budget:** no okc check or submit spent; only read-only `okc status`.
- **Files:** candidate not edited. Scratch scripts and logs in /tmp/presub_r14/ (jl.py, forced.py, race_forced.py,
  abtime.py, mkkern.py, sassan.py, k90.sass / k90a.sass / kf3_90.sass, an_*.txt, *.log).

## Verdict: CLEAN. No blocker, no major; 5 minor (cosmetic / info)

Submit `problems/moe_w4a16/cand_r14_fm.py` as is (the round5 pin `10_r14_fm.py` is byte-identical, either works).

## Hash proof
- `python3 dev/okc_hash.py 3c73ea2804d64be1 problems/moe_w4a16/cand_r14_fm.py` -> **MATCH** (status done), re-run after
  all tests (15:32 UTC): still MATCH. Same MATCH for `h200/candidates/moe_w4a16/round5/10_r14_fm.py`.
- sha256 fcd6ff0db01a...4c114088fe5780 (cand_r14_fm.py = r14/cand_r14_fm.py = round5/10_r14_fm.py).
  okc content_hash 1693ece93fdc...6a856aa. File mtime 15:05:50 UTC, job created 15:05:51 UTC.
- Judge result: checks ok, flagged [] / rejected [], flags []; log: `fused path ok, self-test worst rel err 4.96e-04`,
  no `WARNING self-test failed`, no graph-capture fallback; prepare 52.5 s. Profile confirms the table:
  bs1 K1 2050 / K2 18945, bs16 10242 / 17025, bs32 65 / 25218, bs8 2049 / 18945, bs128/256 2049 / 18945 (RB2).
- Per shape vs F3 (1d9780b0): bs1 35.31 -> 34.34 us, bs16 121.6 -> 120.75, bs32 163.45 -> 156.45, bs8 87.5 -> 91.4
  (sglang side 142 vs 150 in that run; ratio 1.623 -> 1.642), bs128 265.7 -> 262.4, bs256 353.6 -> 355.2.
  Table M timed 1.699 / 1.694 / 1.698 / 1.694 vs F3 1.677 / 1.677: consistent +1.0-1.3%.

## Diff against the board file (244 diff lines, read line by line)
Python side: only `_K1_SHAPES` / `_K2_SHAPES` / `DEFAULTS` (dss codes) changed; FEATURES, prepare, self-test,
`_validate_table`, kernel_fn, guards, repack are byte-identical to F3. CUDA side:
- **PW** (dss + 16384, K2 only): `phase_start<..., PRE>` issues the prologue ring stages through `ldg_w_pre` =
  `ld.global.L1::no_allocate.v4.u32` (weak, not `.nc`, asm volatile + memory clobber). Weights only (wp/sp from
  `set_task`); K1's output is never touched by it. Used by every table K2 (17025, 25218, 18945 x2).
- **U2** (dss + 8192): UNR = 2*DSS, slots `i % DSS`, `issue_u` loads unconditionally; when `ok` is false (super-step
  g + DSS >= total) it reads `a.wq[0..96]` / `a.wsf[0]` (in bounds) and does not advance the cursor -- identical
  cursor semantics to the old `if (...) issue_dyn(...)`; the garbage stage is never consumed because consumption of that
  slot would be super-step g + DSS >= total, after the loop. `static_assert(NSS % UNR == 0)` holds (bs16 K1: NSS 8,
  UNR 4; bs32 K2: NSS 16, UNR 4). Used on K1 10242 and K2 25218 only. x ring (xs, XR=2) indexing uses ss0+i, unchanged.
- **LH** (dss + 32768), **PR** probes (dss + 65536/131072): compile-time 0 in every compiled variant (all dss < 32768).
- **PL2** (K2 pre-wait `bulk_prefetch_l2` of the first task's weights): compiled into every non-CPA K2 (because
  MOE_PF=0) but runtime-dead: needs `a.pfd > 0`, and pfd = pf2 = 0 for every table entry, fallback3 and sfgen ids
  (KNOBS0). Even if live it only prefetches weight addresses.
- Host: `xr_ = (v.dss / 1024) % 4` -- the needed fix so the smem size ignores the new high dss bits; no other dss
  decoder in host or device misreads bits >= 4096 (checked every `dss` / `DSSE` use; Python `_fmt_v` is log-only).

## Lesson 1 (no widened BF16 / weights)
Repack unchanged from F3: codes/scales lossless, `post_norm_w` stored BF16 (1 + w formed in FP32 in-kernel), `*_gs`
are the FP32 inputs x 256 (exact). No FP32 or wider copy of any weight. Precision path unchanged (exact NVFP4 -> BF16
dequant, FP32 accumulate, BF16 inter, FP32 y/norm). Probe paths (PR) that would skip dequant are compiled out.

## Lesson 2 (PDL): sm_90 and sm_90a SASS, CFG-based
- mkkern.py -> FEATURES + CUDA_SRC + explicit instantiations of all 17 VARIANTS + moe_combine<true/false>; nvcc 13.4
  `-O3 -std=c++20 --expt-relaxed-constexpr -lineinfo`, `compute_90,sm_90` and `compute_90a,sm_90a`; `cuobjdump -sass`.
  sm_90 and sm_90a SASS are instruction-identical for all 19 functions; register counts match the judge's `[regs]` line
  (K1 10242 124r0, K2 17025 96r0, 25218 128r8, 18945 KS4 79r0, 18945 RB2 128r16).
- sassan.py (CFG from BRA/EXIT, only the `if (a.pdl)` skip edge removed) and an address-order tally agree:

| K2 kernel | before ACQBULK | K1-output (inter) loads |
|---|---|---|
| 17025 (bs16) | 5 LDG.E.CONSTANT (ids, build_routing), ATOMS.OR, **5 LDG.E.NA.128 (PW weights)**, 2 UBLKPF.L2 (dead PL2) | 16 LDG.E.128 plain, all after |
| 25218 (bs32) | ids, ATOMS, **10 LDG.E.NA.128 (PW)**, 2 UBLKPF (dead) | 40 LDG.E.128 plain, all after |
| 18945 KS4 (bs1/8) | ids, ATOMS, **5 LDG.E.NA.128 (PW)**, 2 UBLKPF (dead) | 24 LDGSTS.E.128 (cp.async.ca), all after |
| 18945 RB2 (bs128/256) | ids, ATOMS, **10 LDG.E.NA.128 (PW)**, 4 UBLKPF (dead) | 48 LDGSTS.E.128, all after |
| 513 / 514 / 658 (1024 bucket, fallback3, sfgen, 512 bucket) | ids, ATOMS, .nc weight loads / weight LDGSTS.BYPASS (as F3), UBLKPF (dead, non-CPA) | all after |
| moe_combine<true> | ids/topw LDG.E.CONSTANT | all y loads after |

- `LDG.E.NA.128` (non-CONSTANT) can only come from `ldg_w_pre` (the only non-`.nc` `L1::no_allocate` asm in the
  file), i.e. weights. **No `.nc` load of inter in any K2; no inter load and no global store reachable before the
  wait.** Versus F3: the prologue loads in 2561/641 were sunk below ACQBULK by ptxas and are now above it (the
  intended fix); same total weight-load count (5/10 prologue + loop).
- SASS vs F3 (sm_90): 11 of 19 functions instruction-identical (the 8 K1s other than the U2 10242, K2 658, both
  combines); 513 KS2/KS4 and 514 differ only by the dead PL2 block + rescheduling (same load counts).

## Lesson 3 (cp.async / racecheck)
No new cp.async or shared-memory code in the table kernels (PW/U2 are register-ring changes; the xs x ring is F3's).
compute-sanitizer on every table kernel, incl. forced configs at off-bucket bs:
- racecheck `1@1,8@8,16@16,32@33,32@32,128@128,256@64,256@256,16@40,16@5,32@12,32@100,1@5,8@3,128@20,1024@33`
  + prepare self-test (bs 1/5/16/40/128/257): **0 hazards**, 16/16 correct.
- synccheck (8 configs): 0 errors. memcheck (10 configs incl. 16@3, 32@1, 32@200, 16@257 -- U2 past-end loads,
  short task lists): **0 errors**.

## Lesson 4 (span / shape guards, judge-like replays, nearby perf)
Local RTX 5070 Ti sm_120, every job via dev/gpurun:

| probe | result |
|---|---|
| harness_local --shapes all --seeds 3 (eager) / dev_graphcheck | 69/69 / 69/69 PASS |
| **jl.py judge-like** (captured once, fresh inputs copied per replay, flush > L2, output NaN-poisoned, reference check every replay): bs 1,2,3,4,5,8,9,12,16,17,20,24,31,32,33,40,48,128 skewed,128,200,256,256 skewed,257,300 x100; 6,7,10,15,28,64,96,100,160,362,363,450,600 x40; 724,725,900,1024 x30; 1100 x20; 2048 x10 | **all pass**, table unchanged after prepare (no fallback) |
| **forced.py** (each bucket's choice forced, judge-like, 40 replays, 1/3 skewed): bucket 16 (U2 K1 + PW K2) at 19 bs in 1..257; bucket 32 (U2+PW K2) at 17 bs in 1..257; 1/8/128/256 at 9-10 bs each | **71/71 configs, 2840 replays pass**, all native (no smem fallback) |
| review_check (eager, extreme, determinism 30 replays bitwise = eager, chunk 1025-2049, stream/back-to-back, dup ids) / sfgen / scales | 182/182, 15/15, 14/14 PASS |
| **abtime.py** paired CUDA-graph span F3 vs FM, 5 rounds (sm_120, relative only) bs 1..300 | FM/F3 0.984-1.000 at all 22 bs (bs24-40 -0.6..-0.9%) |
| same at bs 400/600/725/900/1024, 3 rounds | 1.003 / 0.994 / 0.998 / 1.000 / 1.000 (neutral) |

Guards unchanged from F3 (kernel_fn shape/config checks, BS_CHUNK, `_smem_ok` fallback, per-bucket self-test fallback,
graph-capture validation). Nearby shapes use the same kernels as their bucket; nothing bs-dependent was added.

## Lesson 5 (rules)
CUDA-graph capturable (validated in prepare and by every replay test); fresh inputs per replay pass; NVFP4 weights stay
NVFP4, BF16 stays BF16, no lossless compression; no router change; no timing in prepare (`time.time()` for log lines
only, TUNE=False, no tune code path), no harness/reference import (`nvfp4` is the judge's), no subprocess/network,
no output caching. MOE_TIM timer compiled out (carry-over). The file is frozen (fixed table, no in-prepare search).
Upstreamability: PW (keep a PDL kernel's weight prologue above griddepcontrol.wait by using weak loads, since ptxas
sinks `.nc` loads below it) is a real, general technique; U2 is a codegen-only unroll.

## Findings (all minor; none needs a check)
- **m1. Dead lab code ships in the file (cosmetic).** PL2 (`bulk_prefetch_l2` before the wait, runtime-dead because
  pfd = 0 everywhere), PR load-only / compute-only probe branches and the LH hint template (both compile-time off), plus
  the MOE_TIM carry-over. None is reachable, but a human reviewer may ask about "probe" code that skips the dequant/MMA.
  PL2 also perturbs the SASS of the non-table K2s 513/514 vs F3 (1024 bucket, fallback3, sfgen); local timing neutral.
  Strip at the next freeze.
- **m2. Stale comments / logs (cosmetic).** DEFAULTS still says "= the F1 frozen table (C3 ...)"; `_fmt_v` ignores
  the U2/PW bits, so the `[regs]` names of 10242 / 17025 / 25218 / 18945 look like their F3 counterparts.
- **m3. U2 tail loads (info).** At each warp's last DSS super-steps U2 re-reads `a.wq[0..1.5 KB]` / `a.wsf[0..16 B]`
  (in bounds, memcheck clean, L2-resident): ~2.3 KB per warp of wasted traffic; negligible.
- **m4. bs32 K2 25218 (info).** STACK 8 with 2 STL (F3's 642: 1 STL), no LDL in the loop; judge timed it faster
  (163.5 -> 156.5 us at bs32).
- **m5. Coverage (info, carry-over).** The 512-bucket kernels (146/658) are SASS-identical to F3 and still run
  natively only on the H200 (local 99 KB smem); the r11 review's suggestion (jl at bs 400-724 on the rental) stands.
