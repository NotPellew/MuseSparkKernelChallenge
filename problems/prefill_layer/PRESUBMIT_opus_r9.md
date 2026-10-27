# Pre-submit review: r9/cand_r9_f2.py (check 921000ff885942a4 = 1.410x [1.389, 1.431], 5/5)

- **Reviewer:** Opus pre-submit agent, 2026-10-25, 03:15-05:02 UTC.
- **Board file:** cand_r8_f2.py (board 1.393x, scored 25f816511f41480a; Opus + Kimi CLEAN). I re-ran its hashes:
  `okc_hash 773bf78c3cb44b0e cand_r8_f2.py` and `okc_hash 25f816511f41480a cand_r8_f2.py` both MATCH. The diff
  below is therefore against the real board file.
- **Budget:** I ran no okc check and no submit. The only okc command was the read-only `okc status 921000ff885942a4`.
- **Files:** I did not edit the reviewed file. My scripts and logs are in /tmp/presub_r9pf/:
  - extract_ck.py, ck_f2.cu, ck_sm90{,a}.{cubin,sass}, ptxas_90{,a}.log
  - san_ck.py, run_san.sh, san_{memcheck,synccheck,racecheck,initcheck3}.log
  - controls: ctl_norace.py, run_ctl.sh, ctl_{racecheck,memcheck}.log
  - poison_r9.py, fakefa3.py, run_poison.sh, poison_main.log
  - twin_s4.py (byte-identical to r9/cand_r9_f2_twin.py)

## Verdict: CLEAN

`problems/prefill_layer/r9/cand_r9_f2.py` can be submitted as is. The pin
`h200/candidates/prefill_layer/round9/01_cand_r9_f2.py` is byte-identical.
- No BLOCKER, MAJOR or MEDIUM findings. Two LOW items (coverage, not defects) and five INFO notes (§8). None of them
  needs a code change before submitting.
- The submission is the board file plus the ck cold-expert kernel pair at the 3012 bucket (threshold 256) and the 16K
  bucket (threshold 128). The T <= 1506 code path is unchanged from the board.
- LESSONS 1-9 all hold (§4). The ck pair reported 0 errors under memcheck (with padding, caching allocator off),
  racecheck and synccheck, at 7 routing extremes. Positive controls confirm that racecheck and memcheck really
  instrument the ck kernels (initcheck does not see cp.async reads; §5).
- Graph replays (NaN-poisoned, cold L2, fresh inputs, reference check on every replay): **890 judge-like layer
  replays over 17 shapes from T=1 to T=8192 gave 0 bad.** Separately, **46 MoE-level replays with crafted routings at
  the thresholds gave 0 bad.** Each MoE-level graph was captured once and replayed with different counts, so the
  on-device split runs with a fixed grid.

## 1. Hash proof and judge facts
- `python3 dev/okc_hash.py 921000ff885942a4 problems/prefill_layer/r9/cand_r9_f2.py` -> **MATCH** (status done).
  - sha256 ba2e8c4a4238429b851984091b9998bed7176b3db0686fa8f683055ddf1e6cc9, md5 43a141ed.
  - File mtime 23:12:38 UTC Oct 24. The job was created 00:00:34 and finished 00:12:21 UTC Oct 25.
- Judge result:
  - passed 5/5; checks ok, flagged [], rejected [], flags [].
  - **prepare_s 96.1** (limit 300; guidance <= ~220).
  - Log lines:
    - `[fx] build 43.2s sm_90`
    - `[ck] build 38.0s sm_90 #0(8, 2, 16, 8, 1, 0, 1, 1):255r16L/occ1 #1(...0...):255r16L/occ1`
    - `[ck] self-test ok, worst rel err 4.93e-03`
    - `[validate]` ok at T16384, T3012 (`/0/132`) and T753, so no ck drop and no FALLBACK.
  - **The judge's `[plan]` line equals the frozen TUNED literal, compared string for string.**
  - The judge profile shows `ck::ck_gemm<8,2,16,8,...>` K1 + K2 at both t4 shapes and all four 16K shapes. The t1
    shapes run the fx kernels (moe::moe_gemm), as intended.
- Judge test errors (r9_f2 vs r8_f2 773bf78c). Only the 1x4096 test reaches ck; the others take the unchanged 753
  path, so their differences are input draws.

  | test | r9_f2 | r8_f2 |
  |---|---|---|
  | 1x300 | 3.24e-2 / 0.067 | 2.97e-2 / 0.063 |
  | 1x753 | 7.02e-2 / 0.150 | 6.97e-2 / 0.150 |
  | 2x753 | 6.68e-2 / 0.150 | 6.67e-2 / 0.150 |
  | 3x200 | 6.47e-2 / 0.150 | 6.28e-2 / 0.150 |
  | 1x4096 (ck) | 4.87e-2 / 0.117 | 4.73e-2 / 0.113 |

- Per shape (speedup, with our median in parentheses): r8 check 773b | r8 scored 25f8 | r9 check 921000ff.

  | shape | r8 check 773b | r8 scored 25f8 | r9 921000ff |
  |---|---|---|---|
  | t1 s | 1.304 (862) | 1.257 (856) | 1.206 (843) |
  | t1 f | 1.200 (1256) | 1.112 (1305) | 1.162 (1210) |
  | t4 s | 1.453 (2306) | 1.444 (2321) | **1.516 (2173)** |
  | t4 f | 1.274 (3897) | 1.277 (3795) | **1.304 (3666)** |
  | ft 0 | 1.673 | 1.642 | 1.692 |
  | ft 32k s | 1.705 | 1.685 | 1.694 |
  | ft 32k f | 1.506 | 1.486 | 1.512 |
  | ft 64k | 1.411 | 1.387 | 1.425 |

  - **t4 is faster in absolute time:** 2173 vs 2306 / 2321 us, and 3666 vs 3897 / 3795 us.
  - The low t1 ratio is a baseline draw. Our own t1 time (843 us) is at or below r8's, but SGLang drew 1016 us.

## 2. What changed vs the board (diff cand_r8_f2.py -> r9/cand_r9_f2.py: 5 hunks, 599 lines)

| hunk | r9 lines | content |
|---|---|---|
| 1 | 2999-3575 | new ck block: `_CK_CUDA` (ck_pass / ck_gemm / ck_setup / ck_scatter + host wrappers), `CK_VARIANTS`, `_ck_build`, `_ck_y`, `_wsum_hc_kernel`, `_ck_choice`, `_moe_hybrid_ck`, `_ck_prepare` |
| 2 | 3593-3595 | `_moe_hybrid_fx`: after the shape-only fx checks, `ckv = _ck_choice(state, T)` -> `_moe_hybrid_ck` |
| 3 | 4559 | TUNED: + `('ck', 3012): (0, 1, 256)`, `('ck', 16384): (0, 1)` (thr = choice[1] = 128) |
| 4 | 4619-4623 | `_validate_frozen`: if a bucket fails with ck, drop ck and revalidate the same choice with the fx cold path |
| 5 | 4708-4719 | prepare: build + self-test ck only if fx_ok and fx_sf_fast and a ck key exists; any exception -> ck_ok False |

- **No other line changed.** For T <= 1506 (`_t_bucket` -> 753, which has no ck key) `_ck_choice` returns None, so
  kernel_fn runs the board's code. Locally, the path counters show T=1..1506 calling only fx (+ quack).
- **Bucket map (`_t_bucket`, geometric nearest):**
  - T <= 1506 -> 753; T = 1506 is a log tie and min() picks 753.
  - 1507..7024 -> 3012, with ck threshold 256 (always < T in this range).
  - T >= 7025 -> 16384, with ck threshold 128.
  - The all-ck branch `thr >= T` (line 3515) is unreachable with the shipped table.

## 3. ck kernels, line by line

**Layout (lines 3074-3184).**
- Stage = [16 n8 token tiles x 2 k32 chunks x 32 lanes x 16 B] (16 KB) + [8 warps x RB 2 x 512 B] weight codes
  (8 KB). STB = 24 KB, S = 8, so 192 KB dynamic plus 128 B static: 1 CTA/SM. That is under the 227 KB opt-in.
- The cp.async source index c -> (n = c>>6, cc2 = (c>>5)&1, ln = c&31) and the smem offset c*16 equal the consumer's
  lds offset `(n*2+cc2)*512 + lane*16`.
- The K permutation of the B fragment (xv.x/y for the first mma, xv.z/w for the second) is the fx repack's
  convention. It is numerically confirmed:
  - judge self-test 4.93e-3;
  - my per-route check on the real judge weights: worst row 6.1e-3 against an FP32 torch reference (§5).
- `idx < cn` routes read x rows; padded slots read `fx_zrow`. The largest offset is k64*64 + 32 + 24 + 8 = 4096, so
  it stays inside the 4096-element zrow.
- Epilogue rows match `_fx_row_order`: gated rows g / g+8 = gate / up of feature rb*8+g; W2 rows rb*16+g / +8.

**Pipeline (lines 3132-3184).**
- The prologue commits S-1 groups. Iteration k does:
  - `cp_wait<S-2>` (group k complete);
  - `__syncthreads`;
  - refill of slot (k-1)%S, the slot consumed in iteration k-1 by every warp before this barrier;
  - an unconditional commit, which keeps the group count exact;
  - then the reads of slot k%S.
- The pass ends with `cp_wait<0>`. Before the next pass (`if (c0 > 0) __syncthreads()`, line 3247) or the next task
  (barrier at the loop top, line 3237), every warp is past its smem reads.
- In SASS (sm_90 = sm_90a, identical apart from the target line), every NTT variant's loop body runs DEPBAR -> BAR ->
  LDGSTS (refill) -> LDGDEPBAR -> LDS/HMMA.
- Scale prefetch: `scn` is loaded at k%4 == 0 only while k+4 < 64, so it never reads super-step 16 (no OOB), and it
  is swapped at k%4 == 3.

**Dispatch (lines 3227-3256).**
- `s_task` is protected by barriers on both sides.
- `t >= ntask` and `cnt` are uniform per CTA, so every `__syncthreads` is reached by all threads.
- The per-pass NTT selection (16/12/8/4, or 2 with T2) always gives NTT >= nt.
- Copies cover `nt` tiles (NTT > 4) or all NTT tiles (NTT <= 4, the padding reads zrow). MMAs and the epilogue use the
  same predicate.
- There are no inter-CTA waits; the dynamic counter is the only shared state. A fixed persistent grid (132 x occ 1)
  therefore cannot deadlock beside quack's persistent kernels on the other stream.

**Plan (ck_setup, line 3261; one warp, N_LOCAL = 32).**
- Cold = 0 < cnt <= thr, the same predicate as `_hsplit_kernel` (line 1039; hot = cnt > thr).
- The rank is a strict total order (count desc, id asc), so active experts get ranks 0..na-1 exactly.
- ck_setup also zeroes both task counters and the scatter cursors on every call, which makes it graph-replay safe.

**Scatter (line 3295).**
- `slot < count && q < cap` guards every store, and posc is written for every route (-1 if not cold).
- `cnt` is the routing kernel's exact histogram of the same `lid` (distinct experts per token), so every cold
  position gets an xrow entry.
- P = min(8T, 32 thr) can never be exceeded: 32 experts x <= thr routes.

**Streams (lines 3506-3545).**
- `_hsplit` and `_hcnt` run on main before the fork. ck runs on `fx_stream` beside the quack hot path, and
  `main.wait_stream(ss)` joins them before `_wsum_hc_kernel`.
- record_stream is applied only outside capture. This is the same fork/join and lifetime pattern the board used for
  its fx cold path.
- ck uses its own `cur`, `ctr` and plan buffers. The only shared reads are `state["cnt"]` and `pn`.
- `_wsum_hc_kernel` reads hot rows by posmap (-1 for non-hot, see `_qscatter_kernel`) and cold rows by posc.

## 4. LESSONS 1-9

| # | lesson | finding |
|---|---|---|
| 1 | no weight wider than given | **holds.** ck reads the board's lossless fx repack (`fx_w13_q/_s`, `fx_w2_q/_s`: the same NVFP4 bytes permuted) and the FP32 per-expert global scales. No new weight state; decode is in registers. inter_c is BF16 (as SGLang), y_c FP32 (wider is allowed for activations). |
| 2 | PDL / predecessor loads | **holds.** ck launches with `<<<>>>` and no programmatic attribute. SASS of all four ck kernels has no ACQBULK / griddepcontrol. Its `ld.global.nc` loads (LDG.E.CONSTANT: scales, `xrow`, `pe`, `cnt`) all read data written by earlier kernels in plain stream order or in prepare. No PDL secondary follows a ck kernel (`_wsum_hc` is Triton). |
| 3 | cp.async / barrier discipline, racecheck | **holds.** Wait -> barrier before cross-thread use, no refill before release (§3). On the S=4 and S=3 twins: racecheck 0 hazards, synccheck 0, memcheck 0 (§5). Positive control: removing the one barrier yields RAW memcpy_async hazards on ck_gemm. |
| 4 | shape guards, nearby shapes, judge-like replays | **holds** for correctness: 17 shapes incl. both bucket edges (1506/1507, 7024/7025), page 64 outliers, T > FX_MAX_T, 100 replays on each risky ck shape (§6). Timing on nearby shapes: see LOW-2. |
| 5 | rules | **holds.** Graph-capturable (no sync / .item / host branching on values; P and grids depend on T only). Fresh inputs (setup re-zeroes counters each call; nothing derived from data is cached). NVFP4 stays NVFP4; the router, attention, KV cache and FP8 query path are unchanged from the board. load_inline only, no processes / network / harness access. |
| 6 | build-failure fallback = board path | **holds.** ck build, self-test or occupancy failure sets ck_ok False, so `_ck_choice` returns None and the bucket runs r8_f2's exact fx code. A validation failure drops ck and revalidates the fx path (lines 4619-4623). fx_sf_fast False skips ck entirely. |
| 7 | noise / paired evidence | t4 gain repeats across 3 judge samples with ck at 3012 (1.512, 1.501, 1.516 vs r8 path 1.444-1.482) and in absolute us (-6%). The in-prepare paired A/B LABs R9-2 / R9-3 (in NOTES) agree. t1 differences are draws on unchanged code. |
| 8 | prepare budget | **holds.** prepare_s 96.1 on the judge (2 load_inline builds: fx 43 s + ck 38 s). |
| 9 | judge nvcc strictness | **holds.** Every host brace-init element is cast (`ck_variant_info`, line 3325), and the CK_VARIANTS initializers are int-to-int. The judge's nvcc built this exact source (`[ck] build 38.0s sm_90`, same hash). |

SASS / ptxas (sm_90 = what the judge builds, from `compute_90 -> sm_90`):
- K1 and K2: 255 registers, 1 barrier, 16 B stack.
- Spills: 12 B / 20 B. They sit in the task/pass setup (STL/LDL at 0x01a0-0x07c0, plus one at the pass end), not in
  the k64 loop.
- No ACQBULK / griddepcontrol.
- Shared memory is touched only through LDGSTS.E.BYPASS.128 (cp.async.cg), LDS.128 and one STS (s_task).
- Global stores: STG.E (K2 FP32) and STG.E.U16 (K1 BF16).

## 5. Sanitizers (ck kernels on the real judge weights, crafted routings)

The driver is san_ck.py. It runs ck_setup + ck_scatter + K1 + K2 through `_ck_y` on `generate_weights(5353)`
repacked by the file's own `_fx_repack`. It checks every cold route's y row against an FP32 torch reference, and it
checks the posc map and the uniqueness of positions.

The S=8 ring needs 192 KB of shared memory, and sm_120 has 99 KB. I therefore used the S=4 twin (identical apart
from that one tuple) plus an extra S=3 pair, which covers a ring depth that is not a power of 2.

| set | T | thr | counts | what it hits |
|---|---|---|---|---|
| A | 400 | 256 | 256, 300(hot), 129, 128, 17, 16, 9, 8, 2, 1 | 2-pass 256, NTT 16/12/8/4/2 classes, hot expert excluded |
| B | 900 | 256 | 32 experts: 1..257, 400, incl. 255/256/257, 127/128/129, 96/97, 64/65, 32/33, 24/25 | every NTT class, 30 active |
| C | 600 | 256 | 300, 500 (all hot) | na = 0: both kernels exit immediately |
| D | 500 | 128 | 128, 129(hot), 127, 1, 64, 300(hot) | 16K threshold |
| E | 50 | 256 | 1 | single route |
| F | 300 | 256 | 32 x 8 | all experts cold, every rank tied |
| G | 2100 | 256 | 32 x 256 | P = 32 thr exactly (cap), 2 passes each |

- **Plain run:** ALL OK, worst per-route row 6.1e-3 (vs FP32), posc map and positions exact, both variant pairs.
- **memcheck** (`--padding 4096`, `PYTORCH_NO_CUDA_MEMORY_CACHING=1`, so each tensor is its own allocation and OOB
  inside torch's pool is caught), sets A-G: **0 errors**.
- **synccheck** (A, C-F): **0 errors.**
- **racecheck** `--racecheck-report all` (A, C-F): **0 hazards.**
- **initcheck**, unfiltered (every kernel tracked, caching allocator on, `empty_cache()` before the ck buffers so
  they come from fresh segments), sets A and C-G: **0 errors** (san_initcheck3.log). Its coverage is limited
  (see the notes below).
- **Positive controls:**
  - ctl_norace.py (the barrier after `cp_wait` removed): racecheck reports RAW "invalid memcpy_async synchronization"
    hazards in ck_gemm.
  - zrow shortened to 2048 elements: memcheck reports invalid 16-byte global reads in ck_gemm.
  - So the `--kernel-name regex=ck` filter instruments the ck kernels. The functional output of the no-barrier
    control was still "ALL OK", which shows why the sanitizer run matters.

initcheck notes:
- A ck-filtered initcheck is meaningless. Writes by the unfiltered torch kernels are not tracked, and all of its
  reports were host memcpy false positives in the repack (san_initcheck2_filtered_invalid.log, discarded). I reran it
  unfiltered.
- The poisoned replays (§6) cover the same property functionally. Every ck buffer comes from a NaN/-123456-filled
  torch.empty, so a read of an unwritten xrow, plan, inter or y entry would fail the reference check or crash.
- initcheck positive control (ctl_initcheck.log): zrow came from a never-written fresh segment and set E reads it
  through cp.async, yet initcheck reported **0 errors**.
  - So initcheck does not see the cp.async (LDGSTS) source reads.
  - Its clean result covers only ck's ordinary loads: plan, xrow, pe, cnt, scales, gsc.
  - The cp.async-sourced reads (x / inter rows, zrow, weight codes) are covered by the NaN-poisoned replays in §6,
    which would turn any unwritten inter or x row into NaN. They are also covered by the bounds checks of memcheck.

## 6. Judge-like replays (local, S=4 twin)

Setup (poison_r9.py):
- kernel_fn is captured ONCE per shape. Every torch.empty / empty_like inside it is NaN (floats) or -123456 (ints)
  filled, and the fill is captured too.
- Each replay copies a fresh `generate_input` in (new seed, judge `local_start`), dirties 256 MB to cold-start L2,
  replays, and runs `reference.check_implementation`.
- Mocks:
  - FA3 is mocked by the graph-capturable stand-in.
  - Marlin is mocked only on the fallback path, which was never taken.
  - quack runs with sm_120 tile configs.
- The local prepare validated all three buckets with ck kept, so the `[plan]` matches the judge's.
- Path counters (wrappers on `_moe_hybrid_ck`, `_fx_y`, `_quack_y`, `_moe_hybrid`) record which path each shape
  really ran.

Harness deviations (local only):
- (a) The 16K validation and the compile pass run at T=8192, which is the same bucket.
- (b) On sm_120, fx b1024 does not fit at the compacted bs=4096 that `_moe_hybrid_fx` checks before its ck branch.
  The harness therefore returns an unusable sentinel pick there (24 times). ck never uses the pick, and any fx use
  would raise. On the H200 that pick exists: the judge ran ck at all 16K shapes.

| shape | B x L (ctx, layer, page, dist) | bucket / path | replays | bad |
|---|---|---|---|---|
| T=3012 | 4x753 (2000, sliding) | 3012 / ck + quack | 100 | 0 |
| T=1507 | 1x1507 (500, sliding) | 3012 / ck + quack | 100 | 0 |
| T=4096 | 1x4096 (4096, sliding) | 3012 / ck + quack | 100 | 0 |
| T=5000 | 1x5000 (1000, sliding) | 3012 / ck + quack (T > FX_MAX_T) | 100 | 0 |
| T=8192 | 1x8192 (0, full) | 16K / ck + quack | 100 | 0 |
| T=6000 | 3x2000 (500, sliding, page 64, outliers) | 3012 / ck + quack | 40 | 0 |
| T=3012 | 4x753 (2000, full) | 3012 / ck + quack | 40 | 0 |
| T=3012 | 1x3012 (1000, full) | 3012 / ck + quack | 40 | 0 |
| T=7024 | 1x7024 (0, full) | 3012 / ck + quack | 30 | 0 |
| T=7025 | 1x7025 (0, full) | 16K / ck + quack | 30 | 0 |
| T=1 | 1x1 (100, full) | 753 / fx | 30 | 0 |
| T=8 | 1x8 | 753 / fx | 30 | 0 |
| T=300 | 1x300 (0, sliding) | 753 / fx | 30 | 0 |
| T=513 | 1x513 (2000, full) | 753 / fx + quack | 30 | 0 |
| T=753 | 1x753 (3000, full) | 753 / fx + quack | 30 | 0 |
| T=1000 | 1x1000 (1000, sliding) | 753 / fx + quack | 30 | 0 |
| T=1506 | 2x753 (1000, full) | 753 / fx + quack | 30 | 0 |
| T=12000 | 1x12000 | - | - | local OOM (16 GB card) |

- **Total: 890 replays, 0 bad.**
- Large T on the H200: the judge's own run covers it. It validated the 16K bucket with ck at T=16384 (6 MoE-only
  replays plus 3 layer replays) and passed every timed replay of the four 16384 shapes.

**MoE-level fixed-grid replays with crafted routings (MOE_EDGE).**
- `_moe_ours` is captured once per T with the bucket's real choice, and torch.empty is poisoned.
- Each replay copies in a new `lid` / `topk_w` / x. The histogram is recomputed inside the graph. The output is
  compared against `_moe_reference`.
- 2 rounds per T:
  - T=1600: all-cold 32x90; all-hot 4x700 (na = 0); edge 257/256/255/129/128/127/2/1/1/3/600/1000; no local route;
    one expert with all 1600; 32x256 (cap); 1500 + 257 + 256 + 29x40.
  - T=3012: edge, all-cold 32x200, all-hot, none, cap, one route.
  - T=5000 (T > FX_MAX_T): edge, all-cold 32x250, all-hot, none.
  - T=8192 (thr 128): edge 129/128/127/1/2/64/4000/3000, all-cold 32x128 (cap), all-hot, none, one route,
    8000 + 10x129 + 21x128.
- **46 replays, 0 bad.** rel 4.6e-3..5.3e-3; the empty-routing output is exactly 0. The split (hot vs cold, both
  empty, P at the cap) is decided on device under the same fixed grids.

## 7. Rules lens
- Nothing new touches the timing, the harness, the reference, processes or the network.
- No caching across calls: ck state is rebuilt per call, and the counters are re-zeroed inside the graph.
- Every key is still attended (attention unchanged).
- Precision:
  - weights stay NVFP4, decoded exactly to BF16 x E4M3 scale;
  - FP32 accumulation;
  - inter in BF16, like SGLang's Marlin path;
  - y in FP32.
- I see nothing a reviewer could read as gaming. The change is a real algorithmic one: each cold expert's weights are
  decoded once per call instead of once per 16-token task. It is upstreamable as a cold-expert MoE kernel.

## 8. Findings

| sev | where | finding | how confirmed | fix |
|---|---|---|---|---|
| LOW-1 (coverage) | r9/cand_r9_f2.py:3384 | The shipped S=8 ring was never run under compute-sanitizer: sm_120 has 99 KB of smem, S=8 needs 192 KB. | S=4 and S=3 twins clean (§5). S only changes the ring depth and the wait count. The H200 ran S=8 through the judge's self-test, 2x3 MoE-only validation replays per bucket (spread skew 0.5 gives about 170 routes per expert at 3012, so the 2-pass path ran), the 1x4096 test and all timed replays, with no failure. | none before submit. Rental: racecheck/memcheck S=8 on sm_90 (prefill ck item). |
| LOW-2 (perf, nearby) | 3012 bucket T=1507..7024 except 3012; 16K bucket T != 16384 | H200 timing of ck on nearby shapes is unmeasured. At T near 1507 the cold experts carry fewer routes, closer to the 753 regime where ck tied or lost (in-layer 1x753 thr 256: -5.2%..+1.6%). | LAB R9-2/3 in NOTES: 2x1506 -1.8%, 4x753 -1.2..-4.4%, 16K -1.4%. No evidence of a drastic slowdown anywhere. | none. Rental: time 1x1507 / 1x2000 / 1x5000 against r8_f2. |
| INFO-1 | :3586-3595 | The ck branch is reached only after `_fx_pick(state, choice[4], C)` succeeds, and ck never uses that pick. On a GPU where fx b1024 does not fit at bs 4096, the bucket would drop to Marlin 'hy' although ck could run. On the H200 the pick exists (the judge ran ck at all 16K shapes). | local sm_120 run (needed a harness sentinel) | later versions: test `_ck_choice` before the fx pick. Do not touch the frozen file. |
| INFO-2 | ck kernels | 255 registers with 12 / 20 B spills (outside the k-loop). K1 writes BF16 with per-element 2-byte stores (STG.E.U16). Performance only. | ptxas -v, SASS | optional (staged epilogue) |
| INFO-3 | :3361-3372 | ck launches have no cudaGetLastError. A failed launch would show up as wrong output, which the prepare self-test and validation catch; the fx launches are the same. | read | none |
| INFO-4 | prepare | Two load_inline modules, prepare_s 96 s. Merging fx and ck into one module would save about 38 s; not needed. | judge JSON | none |
| INFO-5 | t1 | The lower t1 ratio of this check is a baseline draw on unchanged code: our t1 times 843 / 1210 us vs r8's 856-862 / 1256-1305 us. | judge JSON | none |

## 9. Reproduce
```bash
cd /tmp/presub_r9pf
python3 extract_ck.py <file> ck_f2.cu    # + nvcc -cubin sm_90 / sm_90a, cuobjdump -sass
dev/gpurun ./run_san.sh                   # memcheck / synccheck / racecheck on san_ck.py (twin_s4.py, + S=3 pair)
dev/gpurun ./run_ctl.sh                   # positive controls
dev/gpurun ./run_poison.sh                # 17-shape poisoned judge-like replays + MOE_EDGE fixed-grid replays
```

## 10. Context and process notes
- **Newer lead (NOTES handoff at 04:45 UTC):** `r10/cand_r10_f4.py` = r9_f2 + "ckw" (RS-wgmma decode-once at the 753
  and 3012 buckets). Its check 06a520c9 scored 1.484x.
  - This review covers r9_f2 only. ckw is a different kernel and needs its own pre-submit review.
  - r9_f2 remains a reviewed, CLEAN fallback. It is +1.2% over the board on its own check, with t4 -6% in absolute
    time.
- **Process note (my mistake):** stopping the ck-filtered initcheck with `pkill -f "tool initcheck"` killed only the
  sanitizer front end.
  - Its python child kept the inherited GPU flock fd from about 03:49 to 04:10 UTC, until I killed it by pid.
  - That stalled the shared dev/gpurun queue for about 20 minutes.
  - Lesson for later stages: kill the whole process tree (TreeLauncherSubreaper and its python child), not the
    front end.
