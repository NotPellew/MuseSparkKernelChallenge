CLEAN

# Pre-submit review: attention_decode R12-C

Candidate: `problems/attention_decode/cand_r12_frozen_c.py`

- MD5: `c7ad99607c04789f5803cfa6b0616158`
- SHA-256: `0ae0caf06d96bee7e39a054e13c1257447d7308dc17f552b849109c1dc34cf46`
- Baseline reviewed against: `cand_r12_frozen_b.py`, MD5 `8b7445a0829234ed52af3668608b255f`
- Supplied judge evidence: exact check `bd62bb2dc1af4b97` (2.157x, with unchanged big shapes noisy), and paired R12-9 `aab4f7013cd44245` (all seven changed shapes faster with CI above 1.00, controls at 1.00, SCORE x1.0153).

## Issues by severity

No BLOCKER, MAJOR, or MINOR correctness, synchronization, routing, precision, or integration issues found. No candidate change is required by this review.

### INFO — coverage and interpretation notes, not defects

- Local execution was on the RTX 5070 Ti (sm_120): SL ran natively, WV9 used its emulation path. I independently compiled the exact sources for sm_90a and compared SASS, but did not execute native wgmma locally. The supplied real-sm_90a gate and judge results cover the native routes.
- The scored UNR route requests NS=16. Local geometry falls back to NS=8; I used that and NS=2/6/7 as extra numerical coverage. All were bitwise clean. On the intended H200 route there is no cluster-size change.
- `_pre_kernel_rb` calls `gdc_launch_dependents` at kernel entry, before its stores. This is valid PDL, not a missing output-write ordering guarantee: CUDA permits work after the trigger, while `griddepcontrol.wait` blocks until the primary has completed and flushed its results. Every dependent read of q8 or the new cache rows is after that wait. The full-layer PW primary has one CTA, so its completion cannot be starved by the dependent grid. See [CUDA's PDL synchronization description](https://docs.nvidia.com/cuda/cuda-programming-guide/04-special-topics/programmatic-dependent-launch.html).

## Evidence

### (a) Exact delta and regeneration — PASS

The documented generator command reproduced the candidate byte-for-byte (`cmp` matched), including the `--sw --unr --pw '14848=8:full' --pf` options and the four PIPE entries. Regenerated MD5 and SHA-256 equal the values above. The full 548-line unified diff was inspected.

An AST comparison found 12 top-level string assignments in each file; only `_SL_CU` and `_WV9_CU` changed. Other embedded CUDA, including `_C1_CU`, `_WV_CU`, `_WV8_CU`, and `_MT_CU`, is byte-identical. Python changes are limited to the expected routing, geometry/launch plumbing, blocked pre-kernel, compact RoPE, and build estimates.

Independent nvcc 13.4/sm_90a compilation showed instruction-identical bodies for every legacy SL instantiation and `sl_merge`, and for every legacy WV9 config and `wv_merge`. Thus WV9's consumer-side `if (!NOFC) fence_async_smem()` is both source-present and machine-code unchanged. New SW/UNR/PW kernels have zero LOCAL memory usage.

### (b) SW tile correctness — PASS

Relevant code: `cand_r12_frozen_c.py:2110-2204` and `2432-2443`, `2531-2544`.

- QK computes S^T: K is the A operand and the single relevant head row is B. The four ldmatrix.x4 operations cover the same 32 keys x 64 dimensions as the base, with the correct key-g/g+8 and virtual-dimension mappings. Eight rather than sixteen HMMAs are sufficient because the duplicate eight head rows are gone.
- Scores map to key `16*mt + 8*hh + g` and heads `2t/2t+1`; masking and xor-4/8/16 reduction therefore cover every key exactly once.
- `movmatrix.trans(pack_h2(...))` yields the PV B fragment. V^T A fragments use the correct dimensions `4g+dm` and `32+4g+dm`, and the eight shared loads/byte permutations per 16-key step select the correct key pairs.
- The scratch write maps each result back to the original `[warp * 8 + head][m, l, 64]` layout, leaving merge, push, PIPE, and epilogue behavior intact.
- An independent fragment model covered all 2,560 QK and 2,304 PV logical operand elements. A separate address model verified every K ldmatrix and V lds32 access lies within the 4,096-byte per-head tile.
- Exact-file A/B runs on ten scored, edge, tail, batched, page-16/64, and kv_scale cases passed the official reference checks. UNR was controlled against the same SW build, avoiding a false mismatch from SW's intended reassociation.

### (c) UNR equivalence and bounds — PASS

Relevant code: `cand_r12_frozen_c.py:2644-2666`.

The real ranks are accumulated in the original ascending order. Past NS, indices clamp to rank 0, lse is excluded from the max, and weights are exactly zero. Rank 0 is always initialized, so no clamped read is out of bounds. A model checked the clamp for every NS=1..16. Zero-weight tail terms do not alter finite results (apart from the possible sign of an exact zero).

Across the ten A/B cases, output plus new cache entries were bitwise identical with UNR on/off at actual NS=2, 4, 6, 7, 8, and 16-requested/8-local geometries. The requested scored route remains NS=16; smaller local geometries were useful additional coverage.

### (d) PW and PDL — PASS

Relevant code: `cand_r12_frozen_c.py:6271-6281`, `7040-7053`, and `7610-7656`.

- Before `griddepcontrol.wait`, loader warps read only true inputs (lengths and page-table entries). q8 issue and every K/V cp.async follow the wait. Consumers and transposers are ordered behind the loader's landed/full barriers, so they cannot bypass it.
- The PW launch uses `cudaLaunchKernelEx` with programmatic stream serialization. The primary's early trigger is safe for the reason stated above; output consumption, not launch timing, determines correctness.
- Independent sm_90a SASS of config 31232 has one `ACQBULK`; every `LDGSTS` is after it. Only input LDGs precede it.
- Full-layer blocked pre-kernel output was bitwise identical to `_pre_kernel_r`: q8 and the complete K/V caches matched at B1/page-1 and B3/page-64/kv_scale=1/64. PW is scoped to full layers, so the blocked kernel's retained accurate-RoPE branch is not used by a sliding PW route.
- WV9's consumer fence remains unchanged, confirmed by identical legacy SASS.

### (e) Compact RoPE numerics and precision rules — PASS

Relevant code: `cand_r12_frozen_c.py:7594-7604`; reference: `reference.py:271-278`.

The pre-kernel forms the same FP32 angle as the reference, converts that exact value to FP64, performs FP64 range reduction with FMA, then evaluates fast FP32 sin/cos on the reduced interval. This is the same approach already shipped by SL's `norm_rope8`. It does not introduce a coarser activation type: q remains E4M3 on WV9, KV remains FP8, and normalization/rotation arithmetic is FP32 apart from the more accurate FP64 reduction. Approximating a transcendental within FP32 is not a prohibited precision downgrade.

Comparisons against F-b12's accurate-libdevice pre-kernel gave q8/key/value byte differences of 0/0/0 at sliding v16 and v32, 2/1/0 at nearby v24, 1/0/0 at page-64 plus kv_scale=1/64, and 0/0/0 at edges and at position 1,048,576. Every corresponding end-to-end result passed the official reference check.

### (f) Routing — PASS

Relevant code: `cand_r12_frozen_c.py:3050-3090` and `3371-3373`.

- Every push-capable table entry starts at NS>=2. Geometry tries NS=2 before NS=1. Since tiles per CTA and shared-memory demand are nondecreasing as NS falls, if NS=1 fits then NS=2 fits earlier; fallback cannot uniquely select push at NS=1. The runtime probe found zero push/NS=1 routes.
- Actual changed routes were SW+PIPE+push at full d1, UNR+push at sliding d1, SW+push at sliding d16/d32, and PW only on full-layer WV9 config 14848. Other pages/batches keep their previous routes.
- Boundary probes entered the new routes at 1,638 and 66,399, retained them at 103,749, and returned to the old routes at 1,637, 66,398, and 103,750. No nearby shape accidentally acquired push, SW, UNR, or PW.

### (g) Local execution — PASS

All correctness calls used the official `reference.check_implementation`, including output rows and new cache entries. GPU work went through `dev/gpurun`; no `okc` command was used.

- Full R12-C gate: 32/32 judge tests, 24/24 scored, and 22/22 nearby (eager plus fresh-input graph cases).
- Stress: 18 shapes x 10 fresh-input, cold-L2 graph replays = 180/180 PASS.
- Gate sanitizers: SL memcheck 0, synccheck 0, racecheck 0; PIPE memcheck/synccheck 0 and racecheck with async tracking off 0; WV9 memcheck/synccheck 0 and normal/sync-load racecheck 0. The gate's race positive control reported 1 hazard.
- Additional explicit UNR sanitizers at NS=16-requested/local-8 and NS=6: memcheck 0, synccheck 0, and racecheck with async tracking off 0.
- Exact-source `SL_SYNC_LOAD` protocol build: five SW/UNR/PIPE cases passed the official check with racecheck 0 hazards. Removing the new-token wait in the corresponding positive control reported 3 hazards, proving the check is sensitive.
- Replay soak: four scored routes x 2,000 queued graph replays = 8,000 total. Synchronization occurred every 20 replays (100 groups per route), with output and new cache entries compared bitwise against a synced replay. Zero mismatches on sliding d1 UNR, full d1 SW+PIPE, full v1 PW, and sliding v16 compact RoPE.
- Prepare simulation with the added build costs: worst 257.5 s, below the 270 s admission deadline.

The candidate's MD5/SHA-256 were rechecked after testing and are unchanged. No candidate or other source file was edited.
