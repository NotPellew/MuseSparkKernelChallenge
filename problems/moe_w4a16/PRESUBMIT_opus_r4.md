# Pre-submit review: cand_r11_f3.py (check 1d9780b0f6f24c10 = 1.677x [1.652, 1.702], 5/5)

- **Reviewer:** Opus pre-submit agent, 2026-10-24, 12:14-12:27 UTC.
- **Board file:** cand_r8_f1cpa.py (B 22f682fdee9147f0 = 1.635x, submitted as c1922c6d80554022).
- **Budget:** I spent no okc check or submit. The only okc command I ran was the read-only `okc status`.
- **Files:** I did not edit the candidate. Scratch files and logs are in /tmp/presub_r11/:
  - jl.py: judge-like replays;
  - forced.py: each bucket's config forced onto other batch sizes;
  - race_forced.py: sanitizer driver;
  - poison.py: per-bucket fallback test;
  - mkkern.py: standalone sm_90/sm_90a build;
  - plus the *.log files.

## Verdict: CLEAN. No blocker or major finding; 6 minor (cosmetic, coverage and perf notes)

- **Submit `problems/moe_w4a16/cand_r11_f3.py` as it is.** Do not submit the H200 pin; see m1.
- **What is clean:**
  - The file is byte-identical to what C6 ran.
  - No BF16 weight is widened.
  - No K2 load of K1's output can run before griddepcontrol.wait in the sm_90 / sm_90a SASS. The check is CFG-based.
  - Every new shared-memory/async kernel is race-free under compute-sanitizer: 0 hazards, 0 sync errors, 0 memcheck errors.
  - Judge-like replays pass on every scored and nearby shape, with 100 replays on the risky ones. They also pass with every bucket's config forced onto other batch sizes.
  - The new per-bucket self-test fallback works.

## Hash proof
- `python3 dev/okc_hash.py 1d9780b0f6f24c10 problems/moe_w4a16/cand_r11_f3.py` prints **MATCH** (status done, content_hash c92cd948387f...).
  - I re-ran it at 12:25 UTC, after all the tests. Still MATCH.
- File sha256: a55d3c879574...0e713ece2.
- File mtime: 11:52:53 UTC. Job created_at: 12:02:05 UTC.
- Judge result:
  - static checks ok, flagged [] / rejected [];
  - flags [];
  - log_tail shows `fused path ok, self-test worst rel err 5.25e-04`, with no `WARNING self-test failed` line;
  - prepare took 43.1 s.
- The profile confirms the table: bs16 runs K2 `<8,1,1,1,641>`, bs1/8 run K2 `<8,4,1,1,2561>`, bs128/256 run `<8,2,2,2,2049/2561>`.

## Diff against the board file (300 diff lines, read line by line)
Only additions or replacements; nothing was removed. The changes:
- **x ring (XR=2, "xs2").** A shared-memory ring of x super-steps, one per k-slice group, filled by `cp.async.ca`. Per super-step: `cp.async.wait_group 0`, then `bar.sync 1+ks, RBG*32`, then the refill of the other slot.
- **XD register prefetch.** XD = 2/4 chunks.
- **K2 load flavor (XLD).** K2 now uses plain `ld.global` or `cp.async.ca`, never `.nc`.
- **Fallback variants.** The fallback3 and generic-scale K2 variants use XLD2 too.
- **New buckets.** 512 uses cp.async x4 (146/658). 1024 uses the bf16nw shapes.
- **Self-test.** Now covers bs16 and b-23 for every bucket above 256 (bs 489, 1001), with a per-bucket fallback.
- **Lab timer.** The MOE_TIM timer is compiled out; the `g_tim` const is nullptr and there is no setter.
- F3 differs from F1 only in the bs16 K2 entry (641 instead of 642) and that one extra compiled shape.

### x-ring logic (lesson 3), verified by reading and by test
- **Slot and parity.** At every super-step xsg, slot `xsg % 2` holds super-step xsg:
  - the prologue fills slot 0 with task 0's first super-step;
  - each step refills slot `(xsg+1) % 2` with the next super-step, which at a task's last step is the next task's first;
  - xsg is a global index, so parity is consistent across tasks.
- **Read-after-write.** Each thread's `wait_group 0` comes before the group barrier, so every warp's copies of the slot have landed and are visible before the `lds128`.
- **Write-after-read.** The slot refilled at step xsg was last read at step xsg-1, and every group warp passed the barrier after those reads.
- **Copy ownership.** Warp r copies chunks j with j % RBG == r for all 32 lanes, at the same lane offsets the readers use.
  - xp/xpn depend only on the task and the lane, never on the warp.
  - c_begin depends only on ks.
  - So the copier's address equals the reader's.
- **Barriers.**
  - IDs 1..KS (KS ≤ 4) do not collide with barrier 0 (`__syncthreads` in the k-slice reduction).
  - Every warp of a group runs the same number of named barriers: my_nt × NSS.
  - No group is outstanding at exit: the last super-step commits an empty group.
- **Shared-memory layout.** The device offset `align16(s_fred + NW*8 + 8)` plus `(warp/RBG)*2*NT8*4096` matches host `smem_bytes`: `ks * 2 * nt8 * 4096` after the same base.
- **Adaptive widths.** Within a task, W tiles are copied and read. For the next task, NTS tiles are copied.
- **XD ring.** Chunk k sits in slot k % XD, and the invariant holds across tasks because 8 % XD == 0. The tail reads of zrow for the last task stay below HD.

## PDL (lesson 2): CFG-based check on sm_90 **and** sm_90a SASS
**Method.**
- mkkern.py writes FEATURES + CUDA_SRC + explicit instantiations of all 17 VARIANTS + moe_combine<true/false>.
- I compiled that with nvcc 13.4, `-O3 -std=c++20 --expt-relaxed-constexpr`, for `compute_90,sm_90` and `compute_90a,sm_90a`, then ran `cuobjdump -sass`.
- The SASS of all 19 functions is **instruction-identical** across sm_90, sm_90a and the cached load_inline .so (/tmp/moe_w4a16_bf048e4ffe97, the judge's build recipe).
- The judge's `[regs]` line matches the local sm_90 build. Examples: K2 641 96r0, 642 128r8, 513 KS2 128r32, 1024-bucket K1 239r0.
- I analyzed the SASS with /tmp/presub_r8/sassan.py:
  - it builds the CFG from BRA/EXIT;
  - it removes only the `@!P BRA` that skips ACQBULK (the `if (a.pdl)` branch);
  - it lists every memory op reachable from the entry without passing ACQBULK.

**Result, all 8 K2 variants:**

| kernel | reachable before ACQBULK | inter loads |
|---|---|---|
| K2 2561 xs2 (KS4; r2n2) | 5x LDG.E.CONSTANT (ids, in build_routing), ATOMS.OR (smem) | 24 / 48 LDGSTS.E.128 (`cp.async.ca`), **all after ACQBULK** |
| K2 641 / 642 / 513 (KS4, KS2) / 514 sfgen | ids LDG.E.CONSTANT, ATOMS.OR; 642 also has 2 weight loads, LDG.E.NA.128.CONSTANT (`ldg_w`) | LDG.E.128 (plain, not .CONSTANT), all after ACQBULK |
| K2 658 (512 bucket, cp.async weights) | ids, ATOMS.OR, 20 weight LDGSTS.E.**BYPASS**.128 (`cp.async.cg`, `cp_async16`) + LDGDEPBAR | LDG.E.128 plain, all after ACQBULK |
| K3 moe_combine<true> | 16x LDG.E.CONSTANT (ids, topw) | all y loads after ACQBULK (0x12a0) |

- **No K2 variant contains a single `LDG.E.128.CONSTANT` (nc) load.** The only nc 128-bit loads are in K1, on hidden_states. K1 is launched without PDL, and that is correct.
- `r10/sass_dep10.py` (linear order) agrees: 0 hoisted loads, 0 nc K2 variants.
- **No global store is reachable before the wait** in any K2. `MOE_FUSE=0`, so the fused-combine `fout` zeroing is compiled out.

## Rules / integrity
- **Lesson 1:** I checked every `.float()` and dtype site:
  - `post_norm_w` is stored as BF16, and 1+w is formed in FP32 inside the kernels;
  - `w13_gs`/`w2_gs` are FP32 inputs, multiplied by 256 (exact);
  - codes and scales are repacked losslessly; zero-scale groups' codes are zeroed, and their value is 0 either way.
  - **No FP32 or wider copy of any weight.**
- **Precision:** NVFP4 is dequantized exactly to BF16 inside the kernels; accumulation is FP32; inter is BF16 (as in SGLang); y is FP32, wider than SGLang's BF16; the norm and weighted sum are FP32.
- **Timing and prepare:** No timing in prepare. `time.time()` only stamps log lines. The self-test and `_validate_table` are correctness-only. TUNE=False.
- **Lab timer:** compiled out (MOE_TIM 0), and `a.tim` is a const nullptr.
- **kernel_fn:**
  - branches on mode, shape and config only;
  - `torch.empty` sizes depend only on bs;
  - occupancy is precomputed in prepare for every used variant at bs 1..1024;
  - no host syncs and no CUDA queries.
- **Imports:** torch, the judge's `nvfp4`, `load_inline`, `tempfile` and the standard library; sglang only inside the fallback. No reference import, subprocess or network.

## Local tests (RTX 5070 Ti sm_120, every job through dev/gpurun)
| probe | result |
|---|---|
| harness_local.py --shapes all --seeds 3 (eager) | 69/69 PASS (rel err ~2.5e-3) |
| dev_graphcheck.py --shapes all --seeds 3 | 69/69 PASS |
| **jl.py judge-like**: captured once, fresh inputs every replay, flush write > L2, output NaN-poisoned before each replay, reference check every replay. bs 1,2,3,5,8,12,16,20,24,32,33,48,64,128 skewed,128,200,256,257,300,362 at **100 replays each**; 363/450/600/724 at 40; 725/900/1024 at 30; 1100 at 20; 2048 at 10 | **all pass**. bs 363-724 run fallback3 locally (99 KB smem cap); bs ≥ 725 runs the 1024 bucket natively. |
| **forced.py**: each bucket's config forced at other bs, judge-like, 40 replays (1/3 skewed). 512 bucket (cp.async x4, 146/658) at bs 1..300; 1024 bucket at 1..500; buckets 1/8/16/32/128/256 at 1..257 | **all pass** (bs 331 hit the local smem cap, so fallback3 ran) |
| review_check.py: eager, extreme (incl. bs 1024, no-local-pairs gives exact zeros), determinism (30 replays bitwise = eager), chunk (1025/1100/2048/2049 + graph), stream / back-to-back, dup | 182/182 PASS |
| review_check sfgen (generic-scale variants) / review_scales.py (wide, zero, subnormal and negative E4M3 scales) / r11/dup_test.py | 15/15, 14/14, 6/6 PASS |
| **compute-sanitizer racecheck**, `kns=moe`, on prepare's self-test (bs 1/5/16/40/128/257) plus every bucket's config forced (1@1, 8@8, 16@16, 32@33, 128@128, 256@64, 512@40, 512@200, 1024@33, 1024@130, 16@40, 1@5) | **0 hazards**. Every compiled table kernel ran, including all xs2 and cp.async variants. |
| synccheck / memcheck (same driver, subsets) | 0 errors / 0 errors |
| poison.py: bucket 16's K2 output ×2 during prepare | `WARNING self-test failed bs=16 ... bucket 16 -> fallback3`. Only bucket 16 switched; mode stays fused. kernel_fn is correct at bs 8/12/16/22/32, eager and graph. |

## Findings (all minor; none needs a check)

### m1. The H200 pin is not byte-identical to the checked file. Info.
- `h200/candidates/moe_w4a16/round4/15_r11_f3.py` has an inserted comment on line 2 (sha b4a3cbe6...).
- Its content hash therefore differs from c92cd948..., so it would be a new, unverified job.
- **Submit `problems/moe_w4a16/cand_r11_f3.py`** (sha a55d3c87...).

### m2. Lab-only timer code is still in the source. Cosmetic.
- **What:** the `#if MOE_TIM` `%globaltimer`/`%smid` record, the `GemmArgs::tim` field and `static unsigned long long* const g_tim = nullptr`.
- **Why it is harmless:** it is compiled out, cannot be enabled at runtime, and does not touch the harness.
- **Risk:** a human reviewer might still ask why a submission contains timer code.
- **Fix, next freeze:** strip it, along with the carry-over code in m3.

### m3. Carry-over from the r8 review (m4): dead FP32-norm mega path. Cosmetic.
- **What:** host `mega()` sets `a.nw = nw.data_ptr<float>()`; there are also `moe_mega` and the SSQ epilogue.
- **Why unreachable:** `MVARIANTS = []`, and `_fused` never calls `ext.mega`.
- **Status:** not a violation, since no FP32 copy is stored. Delete at the next freeze.

### m4. Stale comments. Cosmetic.
- `DEFAULTS` says "= the F1 frozen table (C3 304f643c1aef4ac6 winners)".
- `_K1_SHAPES` says "Compiled set: ... C3's sweep (304f643c1aef4ac6)".
- Both predate r11.

### m5. The 512 bucket is only partly covered by tests. Coverage note.
- **What:** the 512-bucket kernels (K1 146 / K2 658, cp.async x4) run at bs 363-724 on the H200.
- **Local coverage:** they ran natively only through forcing at bs ≤ 300, because of the local 99 KB smem cap. They passed there, judge-like and under racecheck.
- **H200 coverage:** only prepare's eager self-test at bs 489, plus the C1/C2 nearby labs (timing).
- **Risk: low.** The kernel logic does not depend on bs beyond the smem size, and the host smem formula matches the device layout.
- **Suggestion:** on the H200 rental, run `jl.py cand_r11_f3.py 400,489x100,600,724x100,725,1024`.

### m6. Nearby perf for bs 257-362. Perf note, not measured for this config.
- **What changed:** bucket 256 is now the xs2 register ring r2n2 instead of the board's cp.async (CPA) config.
- **Where it is faster:** at bs 256 it is ~3% faster in-sweep (C2: 333 vs 340 µs).
- **Where it may be slower:** at bs 384, the register ring without xs2 was 5.5% behind CPA (C1: 498.9 vs 472.9). F3's exact config has no H200 point between 257 and 362, so the upper end of that span could be ~0-3% slower than the board. That is not drastic.
- **The other nearby ranges are fine:**
  - bs 363-768 (cpaX4) ≈ board;
  - bs ≥ 725 (1024 bucket) is 15-24% faster than the board at ≥ 896;
  - small-bs nearby shapes are within ~4-5% across buckets (C4 nearby: bs2 42.4 vs 40.3, bs12 97.0 vs 93.3), which is the board's bucket rule unchanged.
- **Suggestion:** time bs 300/362 for xs2 against CPA on the rental.

## Noise note
- F3 at 1.677 [1.652, 1.702] and the F1-family runs (1.672, 1.657) all beat the board's 1.635 [1.610, 1.659].
- The bs16 gain from K2 641 repeated across two judge runs: 1.545 (C5) and 1.539 (C6), against 1.49 for F1.
- F3 against F1 overall is within noise. F3 against the board is a consistent ~+2-2.5%.
