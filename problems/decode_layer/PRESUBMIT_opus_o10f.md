# Pre-submit review (Opus): cand_o10f_cz_frozen.py and cand_o10f_frozen.py (decode_layer, round 11)

- **Reviewer:** Opus pre-submit agent, 2026-10-26, about 09:00 to 10:30 UTC.
- **Budget:** no `okc check` or `okc submit` was spent. Only read-only `okc status` calls were made (through dev/okc_hash.py). No reviewed file was modified.
- **Independence:** Kimi's o10f review (dev/research/kimi_presubmit_decode_o10f*.md) was not read. Kimi's o9i report was used only for the blocker definition.
- **Scratch:** everything is in /tmp/rev_o10f/.
  - Scripts: stress.py, cz_decode.py, budget_model.py, sass_pdl.py, sass_win.py, route_edge.py, route_h.py, pair.py, build_sass.py.
  - Logs: *.log; SASS dumps: ms.sass, swv.sass, csl2.sass, lsk.sass, cz.sass.
  - Every GPU job ran under dev/gpurun. The SASS builds ran CPU-only (OKC_NOLOCK=1) with the RAM cap.

## Verdict

- **cz twin cand_o10f_cz_frozen.py (md5 7990f973): CLEAN.**
- **Plain cand_o10f_frozen.py (md5 ef09f708): CLEAN.**
- **Recommendation: submit the cz twin.**

I found no blocker and no major issue. What remains:
- two minor items: a pre-existing routing-tolerance tail, and a latent lskc PDL-mode invariant;
- three nits: documentation, and an unbudgeted corner of the budget logic.

## Hash proof: MATCH (both)

- `python3 dev/okc_hash.py 36c107142f704df7 cand_o10f_cz_frozen.py` returned MATCH (status done).
- `python3 dev/okc_hash.py 8c369cc445424552 cand_o10f_frozen.py` returned MATCH.
- Both files have mtime 08:19:5x UTC, before the jobs were created (08:24:57 and 08:32:26 UTC).
- The pins in h200/candidates/decode_layer/round11/ have the same md5s.

## What I checked, in one line each

- **Byte identity of the reviewed kernels:**
  - _WV9_CU (md5 448f6436) and _MT_CU (318b9589) are byte-identical to attention cand_r10_frozen_e.py.
  - _ms_CUDA_SRC / _ms_HOST_TMPL differ from moe_w4a16/cand_r17_fe.py only in the BF16 post-norm-weight port: `nw` is BF16 as given and 1 + w is formed in FP32. That port is r4c's, and it affects the unused SSQ path plus a TORCH_CHECK.
  - C1, SL, SL2, WV8, LSK, BND and LT sources are byte-identical to o9i and to the board where present.
  - The decode-side TU glue (`nslot = ns + batch`, `tu_bn = _cid9(c) & 255`) matches r10e's.
- **Diff o9i to o10f:** read hunk by hunk. That covers the MS Python block, `_ms_df_check`, `_ms_fused2`, WV9 / merge_t glue, the budget block, prepare, the plans, and the cz block plus its wrapper.
- **SASS:** I rebuilt the exact modules with the file's own builders. MS is sm_90 with 13 variants; lsk / cz / swv / csl2 are sm_90a. Built with nvcc 13.4, CPU only. I then scanned every kernel for global loads before ACQBULK and traced their address registers back to kernel parameters.
- **Judge-like stress:** kernel_fn is captured once; every replay gets a fresh input, a 256 MB L2 flush and the full reference.check_implementation. **1,946 checked calls, 0 bad**:
  - cz twin grid: 41 cases x 21 = 861;
  - cz twin on held-out weights (weights seed 777, router seed 4242): 656;
  - plain o10f, T <= 32: 357;
  - cz window/exception guard weights: 72.
- **Compressed format:** proven bit-exact with my own decoder and with the real kernel on one-hot inputs, on 4 weight seeds. See section 1.
- **Prepare budget:** my own exhaustive model. Worst case is 228.7 / 246.2 / 274.1 s at x1.00 / 1.15 / 1.30 of the slow-node times. See section 4.
- **compute-sanitizer on the lsk + lskc kernels in-layer (sm_120 build):**
  - memcheck: 0 device errors. The 4 reported errors are host-API errors from Triton's loadBinary cuFuncSetAttribute.
  - racecheck: 0 hazards.
  - synccheck: 0 errors.

## 1. Weights: nothing stored wider than given; the compression is lossless (PASS)

**What prepare stores (unchanged from o9i except for cz):**
- The BF16 projections are kept as given, plus the lsk BF16 permutation and the BF16 transposed copies.
- The router is a BF16 hi + lo pair (allowed).
- The (1 + w) norms are rounded to BF16 as SGLang does. MS keeps post_expert_norm in BF16 and forms 1 + w in FP32 inside the kernel.
- The NVFP4 experts use the board's lossless MS repack. DF adds only 32 int32 counters.

**The cz format (12-bit lossless):**
- Each BF16 weight is stored as:
  - an s-plane byte: the low 8 bits, i.e. the exponent LSB plus 7 mantissa bits;
  - a 4-bit code: the sign plus the exponent upper bits minus Q, inside a 16-exponent window [2Q, 2Q + 16).
- Weights outside the window are exceptions. Each one is an int32 `col << 16 | its own BF16 bits` (BF16, not FP32), with per-row offsets per (row tile, K split) group (12632-12707). The kernel patches the output as `v += x * (-Wa); v += x * w`. Each product is exact in FP32; the accumulation stays FP32.

**My own decoder:** /tmp/rev_o10f/cz_decode.py. I wrote it from the CUDA dec8 / prmt / m16n8k16 A-fragment / K-permutation semantics and the epilogue patch, not from `_cz_decode_mirror`.
- Inputs: planes + Q + the ent/off lists.
- Result: the original BF16 bits **bit-exact** for qkv_gate, pooler, unpooler and o:
  - weight seeds 5353, 1, 2 and 12345;
  - every geometry (BN 16/32) x S 1..4;
  - every exception lands on the Wa placeholder, in its CTA's K range, exactly once.

**Kernel probes:** the real lskc kernel on one-hot x, for every config CZ_PLAN adopts:
- configs: T1 / T8 qkv C132 s3, T16 qkv C138 s4, T1 pooler C132 s2, T8 C102 s2, T16 C138 s2, T16 unpooler C104 s1;
- qkv at n = 2304 and the gate-less 1280.
- Result: 0 weights out of 10.5M to 33.6M per config are not exact.

**Storage:** planes are 0.75x BF16, plus about 0.1% for exceptions. Q = 54 and the exception rate is 0.010-0.014% on every seed, the same as the judge logs (Q = 54, 0.0141% / 0.0139% / 0.0096%).

**Guards** (12640-12655), tested with modified weights through the whole prepare and layer:
- pooler x 2^30 gives `pooler: plain (window 2Q-127=11)`;
- qkv_gate with 0.5% zeros gives `qkv: plain (exceptions 5.11e-03)`;
- unpooler stays compressed;
- non-finite weights also fall back to plain, and so does a group with more than 256 exceptions;
- the layer passed 72/72 checked calls with these weights.

## 2. PDL: predecessor outputs are read only after griddepcontrol.wait (PASS, SASS-audited)

Pre-ACQBULK global loads, traced to their kernel parameters:

- **MS K1, all 7 gated builds incl. the newly PDL-launched T32 DFL K1 (8,2,2,1,67110913):**
  - PREEXIT (launch_dependents) comes at the kernel start;
  - the only loads before ACQBULK are `ids` (param 0x210, LDG.E.CONSTANT), the routing output;
  - `x` (0x230, xm from row_norm) is loaded only after the wait;
  - the inter stores are followed by `__syncthreads`, then MEMBAR.ALL.GPU, then REDG.E.ADD.S32.STRONG.GPU (the lazy-flush release).
- **MS K2, all non-gated builds, including the 3 DFL K2 builds and the T32 one (8,2,2,1,67127809):**
  - before ACQBULK: `ids` plus the W2 codes/scales only (0x218 / 0x220, LDG.E.NA.128 weak loads);
  - in the DF path, ACQBULK is skipped (`if (a.pdl && !(DFC && !GATED && a.dflow))`, source 2576). The poll is LDG.E.STRONG.GPU on `rdy` (0x2c8), with CCTL.IVALL after the first load and after the spin.
  - `inter` is first read only after that, by LDGSTS (cp.async.ca, XLD = 2), and the L1 has been invalidated by the acquire;
  - I found no load of `inter` between the skipped ACQBULK and the first poll.
- **combine<true>:** before ACQBULK only `ids` and `topw` (routing outputs) are read; `nw` is sunk below it; `y` and the `rdy` reset come after it.
- **Routing completeness:** the routing kernel's outputs are complete before row_norm / K1, because the side stream joins main before row_norm when k1pdl (6703-6707). The routing kernel is not PDL-launched, so it triggers only at completion.
- **merge_t<4/8/16> and merge_tu<8> (in the combined swv module):**
  - before ACQBULK they read only `v_scale` (0x228), `seq` (0x250, an input) and the gate row of the qkv GEMM output (0x220);
  - the gate row is complete before the non-PDL wv9_kernel starts;
  - ws / wsl are read after the wait. This matches the attention review.
- **lskc, the 5 compressed kernels:** ACQBULK is the first instruction (0x50) when pdl >= 2, with 0 global loads before it.
  - The qkv runs in mode 2: wait, then launch_dependents.
  - pooler and unpooler run in mode 0 and are launched without the PDL attribute, i.e. stream-ordered.
- **Unchanged kernels:**
  - plain lsk mode 1: only W (0x210) is loaded before the second ACQBULK;
  - BND kernels: only weights before the wait;
  - SL2 / WV8 / WV9: unchanged and audited before;
  - C1 has no ACQBULK at all, because it is never PDL-launched.

## 3. DFL in the layer (PASS)

- **Counter reset on every path:**
  - `combine` zeroes `rdy[0..31]` after its griddep_wait, whenever the call ran DF (`nrdy = 32 if df`).
  - Without DF, K1 gets `a.rdy = nullptr` and never touches the counters.
  - The fused combine (`fz`) forces DF off.
  - DF requires both kernels to be DFL builds after every substitution (sfgen, fallback3, smem) in `_ms_fused2` (3578).
- **No stale counters:**
  - K2 waits for `k1_need` = all K1 tasks of each expert it serves. Every expert with tokens has both K1 and K2 tasks, so when K2 completes, every K1 add has been performed. The reset therefore cannot race a late add.
  - Each replay starts from zero, and each call runs one MoE.
  - The only leak would be a host exception between K1 and combine during the prepare DF check. It is self-healing at the next DF combine, and the warm-up re-checks every bucket.
- **Forward progress:**
  - K2 launches only after every K1 CTA has executed PREEXIT, and PREEXIT is at the top of K1. So every K1 CTA is resident before any K2 CTA spins. K1's grid is at most SMs x occupancy, and K1 waits only on row_norm, whose CTAs are all resident already.
  - The side stream has joined, and the pf stream is not forked (pfw2 = pfu = 0, pfa = -1).
  - Combine does not trigger early, so at most K1, K2 and combine are co-resident. Nothing else spins.
- **Behaviour on the layer:**
  - T16 runs DF off with the same DFL builds (dflow 0, so K2 waits).
  - T17-22 use MS bucket 16 (DF off).
  - T23-64 use the bucket-32 DFL entry, PDL K1.
  - T65+ use 128 / 256 DFL with non-PDL K1.
  - All of these ran in the stress at T = 17, 24, 32, 33, 64, 128, 136, 200, 256 and 264: 0 bad.

## 4. Prepare budget (PASS): my own exhaustive model, /tmp/rev_o10f/budget_model.py

**How the model works:**
- It re-implements `_admit` / `_mandatory` / `_optional` / `_admit_a9` / `_admit_warm` and the cz wrapper from the source.
- Durations are the worst slow-node judge values observed: ms 52.1, lsk 22.1, csl2 45.2, swv 40.8, c1 42.9, sl 38.0, sl2 39.1, wv8 37.5, wv9 37.2, lt 14.1 and cz 21.7 s; a9 is 2.6 s for the first check and 0.85 s after that; warm is 1.3 s per bucket.
- Every failing build is charged its full duration (late failure).
- It is exhaustive over all 2^11 failure subsets, at each node speed.

**Results:**
- Calibration: x1.00 with no failure gives 193.8 s, against the judge's R11-2 188.2 s.

| node speed | no failure (plain) | cz twin | worst case (failure set) |
|---|---|---|---|
| x1.00 | 193.8 s | 224.9 s, cz on | 228.7 s (swv late) |
| **x1.15** | 222.6 s | cz skipped | **246.2 s** (swv late; 4 a9 kept) |
| **x1.30** | 251.4 s | cz skipped | **274.1 s** (csl2 late, LEAN) |

- Both requirements are met: <= 270 s at x1.15 and < 300 s at x1.30.
- For comparison, o9i in the same situation reached 285-309 s. This was Kimi's blocker, and it is fixed.
- The cz admission (`plain end + f x (22.5 + 7 x warm) <= 250`) turns cz off from about x1.07 of the slow class upward. A late cz failure costs only its build (215.8 s at x1.00), and the plain plans are kept.
- Beyond the requested envelope: x1.45 with late ms + csl2 failures gives 292.4 s, and x1.60 runs LEAN at 264 s. See nit n3.

## 5. Nearby shapes, judge-like (PASS) and the routing-tolerance edge (MINOR m1, pre-existing)

**Stress grid** (/tmp/rev_o10f/stress.py, `--cz-nocores` so all 7 cz configs run locally as on the H200):
- T = 1, 8, 16, 12, 17, 24, 32, 33, 64, 128, 136, 200, 256 and 264, decode and verify, sliding and full.
- Spreads: fixed, agentic and mixed. Pages 1 / 16 / 64. kv_scale 1 and 1/64.
- The WV9 and TU routes were exercised on mixed spread (B16 / B32 q8 full at ctx 20000 mixed: wv9tu+merge_tu), together with T256s WV9 + merge_t, T8f WV9, T8s WV8, T1f / T32s / T128s SL2, C1, SL and the local FA3 stand-in.
- Results: 0/861 bad (WEIGHTS_SEED), 0/656 bad (held-out weights seed 777 + router seed 4242), 0/357 bad (plain o10f).

**The routing edge:** this is a real judge failure if it is hit, so I measured it.

The failure:
- shape: batch 32, ctx 2000, full, kv 1/64; reproduced at seed 11019 (not 11016);
- verdict: "token 15 dropped expert 3 ... 3.01e-02 > 0.03";
- I found a second one at seed 50029 of the **judge test shape** batch 33, ctx 20000, full, mixed: "token 9 dropped expert 3 ... 3.56e-02".

Pass/fail and KEEP-statistic tails across shapes. The KEEP statistic is the largest gap of a dropped local top-8 expert; the check fails above 0.03.

| shape | seeds | candidate fails | E4M3-query reference fails | tails >0.02 (cand / ref) |
|---|---|---|---|---|
| B32 ctx 2000 full kv 1/64 | 1,032 | 1 | 0 | 2 / 1 (in the 700-seed run) |
| B32 ctx 2000 full | 400 | 0 | 0 | 0 / 0 |
| B33 ctx 20000 full mixed | 200 | 1 | 0 | 1 / 0 |
| B32 ctx 80000 full agentic soft (scored) | 80 | 0 | 0 | 1 / 1 (tails identical) |

The E4M3-query reference is `ref_front(..., float8_e4m3fn)`, routed exactly.

- **Same as the board:**
  - The board cand_o8a_frozen.py gives **identical** tail counts at the 1/64 shape over 700 seeds: 24 / 6 / 2 / 0 / 0, the same as o10f.
  - It fails the same 50029 case with the same numbers.
  - The routing path at T32/T33 (qkv, C1, o, boundary, router) is unchanged by o10f, and cz only touches T <= 16.
- **Cause, by h decomposition** (route_h.py):
  - The mean relative error of the router input h against the BF16 reference is 0.0422 (C1), 0.0416 (E4M3 reference) and 0.0425 (local stand-in with the same E4M3 q8 and FP32 softmax). The mean worst-token errors match too.
  - At both failing seeds, the E4M3 reference and the stand-in pass: KEEP statistic 0.0134 / 0.0066 and 0.0094 / 0.0094.
  - So C1's error is not larger on average. The failures are tail realizations of an h perturbation of the same size, and the KEEP tolerance is fixed at 0.03. Unlike the L2 bounds, it does not scale with the E4M3 error.
  - The implementer's attribution to "C1's E4M3 query rounding" is not quite right. The stand-in rounds q to E4M3 as well. What differs is C1's particular rounding and accumulation, not a coarser precision (see nit n2).
- **SGLang:** baseline.py calls FA3 with `q.to(FP8)`. FA3's FP8 kernel also rounds P to FP8, which is coarser than C1's f16 P, and it has the same BF16 intermediates. I expect SGLang to hit this tail at a similar or higher rate. This cannot be run here (no sgl_kernel).
- **How often it would fire:**
  - At short-context full-attention B32/B33 shapes the rate is about 2/1,632, roughly 0.12% per checked call (95% CI 0.02-0.44%).
  - If each of the 13 tests is one call, the B33 test would fail about 1 run in 200-1,000 on held-out seeds.
  - A held-out short-context B32 shape with 60 checked repetitions would fail about 7% of the time.
  - At the scored ctx-80K shapes, the tail matches the exact-E4M3 reference. The judge has also passed many runs of 60 repetitions x 6 B16/B32 shapes.
- **Risk for this submission:** low, and identical to the board's. It does not block the submission. Do not fix it here.

## 6. Rules (PASS)

- **Graph capture:** fine. kernel_fn has no host syncs. Branches depend on shapes and config only, including `kv_scale` from config. MS occupancy is precomputed for every bs up to 1024.
- **Fresh inputs:** nothing derived from data is cached. Scratch counters reset themselves (mom, c1_cnt, rdy).
- **Precision:** the FP8 KV cache stays FP8. Queries are E4M3 or finer (C1 QK is e4m3 x e4m3, PV is f16). Every key is attended; the kernels and their reviews are unchanged.
- **Forbidden constructs, none found:** no timing patches, harness access or reference import; no subprocess / socket / network use (CUDA events appear only in the TUNE code, which is off).
- **Native code:** load_inline plus Triton only. The cuBLASLt dlopen is unchanged from o9i, which Kimi reviewed as within rules.
- **Frozen:** every TUNE flag is False. The runtime checks (DF check, a9 gate, warm-up, cz checks) can only fall back.

## 7. Fallbacks route to the board path (PASS)

- **DF:** a bucket that disagrees runs DF off with the same kernels (dflow 0, so K2 waits).
- **a9 routes:** an a9 route whose module was not built goes to its `_fb` route, else to the board route (`_a9_prune`).
- **TU / merge_t:** these need the combined swv module. Without it, the T256s route falls back to sl2(7,0), and T128f / T256f fall back to static wv9 + wv_merge or the board route.
- **Budget:** LEAN means board routes. A warm-up bucket that is not admitted gets `_board_route`.
- **cz:** a skip or failure keeps the plain plans. A shape lskc cannot take falls back to its lsk choice.
- **Warm-up mismatch:** the existing fallback chain runs, as on the board.

## 8. cz or plain: recommend cz

This is my own per-load analysis, time-weighted within each load and geometric across loads as the judge scores it (/tmp/rev_o10f/pair.py), over the 3 exact twin pairs.

| pair | cz loads (d1, d16, v1) | unchanged loads |
|---|---|---|
| O9-8 / 9 | x1.0133 | x1.0089 |
| O9-11 / 12 | x1.0117 | x0.9868 |
| R11-2 / 3 | x1.0199 | x1.0046 |
| **pooled** | **x1.0149** | **x1.0001** |

- The standard deviation of one unchanged-load ratio is 1.44%. The pooled cz-load gain is therefore about 3 sigma, and decode 1 alone is about 4 sigma (+2.2 / +3.0 / +5.3%).
- The expected overall gain is about **+0.7%**, close to NOTES' figure.
- There is no correctness downside: the format is bit-exact, it is guarded, and it is budgeted.
- On slower nodes the cz part is skipped and the file runs as plain o10f. The gain therefore depends on the node, but the file is never worse than plain.

## Not covered locally (5070 Ti, sm_120)

- **Emulation:** wgmma WV8 / WV9 ran as emulation builds; the TU config is the BN64 twin locally against BN128 on the H200.
- **SASS only:** MS ran as an sm_120 build locally; the sm_90 SASS was audited but not executed.
- **Not available locally:** FA3 and Marlin. Verify and full shapes off the a9 routes ran the local FP32 stand-in instead of FA3, and SAFE_PLAN warm-up comparisons are skipped. cuBLASLt (LT, sm_90 only) did not run either.
- **H200-only behaviour:** CZ_CORES' single-wave filter (off locally), real H200 DFL timing, and slow-node prepare times (modelled).
- The judge's three o10f runs (R11-1 to R11-3: 13/13 passed, all DF / a9 / cz checks ok) cover the H200 paths for the judge's own inputs.

## Issues

Line numbers refer to cand_o10f_cz_frozen.py. In cand_o10f_frozen.py the same code sits at the same lines up to about 4,280, at -11 lines after that, and at -14 lines after about 10,990.

| id | severity | where | how confirmed | fix |
|---|---|---|---|---|
| m1 | MINOR, pre-existing | KEEP rule in reference.check_routing; C1 route, shared with the board o8a | 2 failures in 1,632 short-context B32/B33 seeds (cand) against 0 for the exact E4M3-query reference. Tail and mean-h statistics are the same as that reference and as the FP32-softmax stand-in. Identical in o8a. | None needed for this submit; do not fix here. A future option is BF16 queries in C1 (finer than SGLang), if the speed allows. |
| m2 | MINOR, latent | cand_o10f_cz_frozen.py:12317-12318 with 12528-12530 | lskc treats PDL mode 1 as "launch with the PDL attribute, never wait". Plain lsk's mode 1 waits after the W prologue. Not reachable: CZ_PLAN (12726-12730) uses only 0 / 2, and `_cz_gemm` (12788) passes the config's mode. | Invariant: never set lskc upd = 1. If the file is touched again, add the attribute only when pdl >= 2 (or map 1 to 2). |
| n1 | NIT | cand_o10f(_cz)_frozen.py:3119; NOTES review guide item 1 | `_ms_DEFAULTS_BOARD` is dead code. The real DF-off fallback (3504-3505) is the same DFL builds with pdl field 1, which is functionally equivalent and exercised by T16. | Fix the docs and comment only. |
| n2 | NIT | NOTES round 11 "Pre-existing routing edge" | The local stand-in also uses E4M3 q and passes, and C1's mean h error equals the E4M3 reference's. The edge is a tolerance tail, not E4M3 rounding as such. The failing seed is 11019, not 11016. | Correct the NOTES wording. |
| n3 | NIT | `_warm_plans` (11177) and `_admit_warm` (10648) | Fallback-chain retries inside one admitted warm-up bucket (extra Triton compiles) are not budgeted beyond the per-bucket 290 s start test. Separately, x1.45 with ms + csl2 late failures models at 292.4 s. Both cases need a real warm-up mismatch or a node at least 45% slower than the slow class. | None for this submit. |
