# stack10 vs stack9 numerics: root cause (desk research, 2026-10-31 00:35Z)

Scope: desk only (no box, no okc, git read-only). Inputs: the window A / B box logs and the skew job's saved tensors (`h200/results/s10_skew/cases/pt/*.pt`), the candidate sources, the staged judge-image builds, the gate soak logs, Triton in `.venv-judge`. No GPU job was run.

Labels: **MEASURED** = I read or ran it (box logs and tensors, files, SASS, sources). **DERIVED** = my inference from MEASURED facts or from reading the code. **CLAIMED** = someone else's statement that I did not re-check.

## Bottom line
1. **stack10 runs stack9's device code (MEASURED).** The SASS of the TINY2 / MID builds is byte-identical; only the source-path identifier differs. TINY, main, attention and bfp load the same modules. The only runtime difference is the dynamic shared-memory request of TINY2 / MID: 147,328 B instead of 214,912 B.
2. **stack8d, stack9, stack10 and the board file v2bw4 are all non-deterministic at the bit level (MEASURED).** In every gate soak, about 70 % of repeated same-input calls differ bit-wise from the first call: v2bw4 0.719, stack8d 0.690-0.719, stack9 0.687, stack10 0.680-0.708, with 4,800 calls per gate.
3. **The non-determinism comes from two fp32 atomic reductions whose summation order depends on timing (DERIVED from source; consistent with every observation):**
   - the decode attention's split-KV merge (`red.global.add.v4/v2/f32` into the workspace; the last split finalizes), upstream of the router;
   - the MoE's post-expert RMSNorm sum of squares (`atomicAdd(&ss_cur()[...])`), downstream of the router.

   The bf16 roundings of o_in, h, m, f and hidden turn fp32-ulp differences into occasional 1-ulp bf16 flips.
4. **On the H200, stack10's outputs come from the same small closed set of discrete rounding outcomes as stack9's and stack8d's, at the same frequencies (MEASURED, skew tensors).**
   - For the identical token at S9 + U9, all 41 calls on all 7 sides give only **3** distinct output rows: stack10 208 / 97 / 52 vs old 192 / 96 / 52.
   - The S9 "FAIL" rows are bit-identical to a row that stack9 / stack8d produced 96 times.
   - Out of 1,512 stack10 token-rows, 3 hold values the old stacks never produced; out of 1,440 old token-rows, 18 hold values stack10 never produced.
5. **The B1.3 and window-A bitid FAILs are comparator artefacts, not a V1z effect (MEASURED).** Both comparators assumed a bit-deterministic base and sampled it 3 to 5 times. The T1 O1-on FAIL value **3.2e-4** is identical in stack9's own bitid against stack8d (job 0680), where no V1z is involved.
6. **The memcheck error is Triton's oversized-smem probe, which pre-dates stack10 (MEASURED).**
   - Triton 3.8.0 `loadBinary` probes `cuFuncSetAttribute(..., CU_FUNC_ATTRIBUTE_SHARED_MEMORY_MODE, ALLOW_OVERSIZED)`, gets INVALID_VALUE on the H200, ignores it and falls back.
   - The same single error is in the v2bw4, stack8 and stack8b gate sanitizer logs.
7. **No evidence of a race. A race is not excluded by proof.** The determinism-by-construction test in section 3 would close that.

## 1. What differs at runtime between stack9 and stack10

**Code (MEASURED).** `diff cand_stack9.py cand_stack10.py` has 4 hunks.
- The OKC_SKSM define and guard (cand_stack10.py:5686-5691).
- `okc_smem_bytes()` returns `base + xa` under OKC_SKSM (9060-9063).
- `-DOKC_SKSM=1` is appended to MOE_TINY2_DEFINES / MOE_MID_DEFINES (9219-9220).
- The module-name guard: names over 190 characters get `[:170] + "_" + sha256[:12]` (9264-9268).

The force copies `repro/s10_o1on.py` and `s10_o1off.py` differ from the default file only in the two O1-force lines. That also holds for the s9 copies.

**Builds (MEASURED, `sass_identity.txt`).**
- TINY2 stack9 vs stack10 `build.ninja`: identical `-D` sets apart from `-DOKC_SKSM=1`. The same holds for MID. Both use `-gencode=arch=compute_90a,code=sm_90a`.
- The `cuda.cu` sources differ only in the OKC_SKSM block and the `okc_smem_bytes` lines.
- `cuobjdump -sass` (13.4) of the staged `.so` files: moe_fused<true> and moe_fused<false> are byte-identical, for TINY2 and for MID. The only diff line is `identifier = /okc_cache/torch_ext/<dir>/cuda.cu`.
- Module names (MEASURED):
  - TINY is 189 characters, unchanged.
  - stack9's MID name is 192 characters. It imports fine; only stack10's 202-character `sksm1` names are hashed.
  - Attention `np2b_muse_att_v298w1_90a`, bfp `s9b_dl_okc_bf16proj_v86y4_90a` and the main WGS build (102 characters) keep stack9's names.

  So the TINY, attention, bfp and main modules are the same cached builds, and the hash covers the full name (no aliasing between define sets).
- The TINY2 / MID kernels read only these special registers: `SR_TID.X`, `SR_CTAID.X`, `SR_LANEID`, `SR_CgaCtaId`, `SR_SWINHI` (MEASURED, SASS).
  - There is no `%smid`, no clock and no dynamic-smem-size register.
  - The ring size `OKC_NS` is a compile-time constant (3 in both builds).

  So no control or data path can depend on the smem request or on placement. The only channels left are timing and L1 capacity (DERIVED).

**Smem (MEASURED, `smem.log`).**
- TINY2 / MID: 147,328 B on both moe_fused instantiations, `set err 0`, at every launch at T 5 / 8 / 9 / 16.
- TINY (T 4): 214,912 B. Main (T 17): 231,168 B.
- Grid 132, block 288, 1 CTA per SM in all of them.

**Carveout (CLAIMED + DERIVED).**
- The host requests only `MaxDynamicSharedMemorySize`, with no carveout attribute (cand_stack10.py:9128-9166; cooperative + PDL launch). The driver therefore may pick 164 KB smem / 92 KB L1 instead of 228 / 28 KB when it configures an SM for the MoE.
- In-layer it may not switch at all. KB D-V1Z-INLAYER-T8 (a hypothesis, CLAIMED): the MoE follows the 215 KB pooler / router kernel, whose 228 KB config already fits 147 KB.
- Either way the effect is timing (and possibly L1 hit rates), never different arithmetic (DERIVED from the SASS facts above).

## 2. Why the numerics differ

### 2.1 The base is not bit-deterministic, and this was known (MEASURED)
The gate soaks (`soak_vj.py`: 3 inputs round-robin, queued graph replays, 300 per shape, each compared with the synced reference replay of the same input) count "bit-different" replays. From `soak_bitdiff_out.txt`:

| gate | bit-different / 4,800 | id-flips | output fails |
|---|---|---|---|
| v2bw4 (board file) | 3,450 (0.719) | 169 | 0 |
| stack8d def / on / off | 3,314 / 3,452 / 3,364 | 184 / 127 / 305 | 0 |
| stack9 def | 3,299 (0.687) | 190 | 0 |
| stack10 def / on / off | 3,400 / 3,264 / 3,354 | 160 / 201 / 259 | 0 |

- At T1 sliding: v2bw4 26/300, stack8d 29-79/300, stack9 86/300, stack10 21-65/300.
- The harness docstring (problems/decode_layer/rebase/soak_vj.py:5-7) already says: "vjeux's small MoE builds accumulate with float atomics (non-deterministic summation order), so outputs are compared with a tolerance."
- bitid10 and skew10 were written on the opposite premise ("V1z changes only the smem request, so stack10 must match stack9 bit for bit").

### 2.2 Where it comes from (DERIVED from source)
These are the order-dependent fp32 reductions on the T <= 16 decode path, identical in v2bw4 / stack8d / stack9 / stack10. The attention CUDA source of stack10 and v2bw4 is byte-identical (MEASURED), and all four files have 4 `red.global.add…f32` sites and 9 `atomicAdd(&ss_cur()` sites (MEASURED).

1. **Attention split-KV merge.**
   - cand_stack10.py:3945 says "merge: rescale to the fixed reference 2^0 and accumulate with FP32 atomics".
   - `red_v4` / `red_v2` / `red_f32` into `ws_acc` / `ws_l` are at 4033-4055 (helpers at 1117-1125 and 1401); the last split finalizes.
   - `_plan7` (5322): sliding q_len 1 with fewer than 24 requests → plain split-KV, one workspace copy (5352). Full with several requests → the flat plan with atomics (5327). Full with one request → coop, 252 splits, 8 copies (`_TUNED7`).
   - So every scored decode shape has roughly 16-33 or more fp32 red.adds per output element, in arrival order.
   - The finalizer reads through `__ldcg` (1832-1925), so these reads are coherent.
   - **Upstream of the router.** This is the only order-dependent reduction before the router:
     - qkv, o and pooler + router run on bfp sk2, which has no float atomics (its atomics at 10981-11195 are int counters);
     - `_boundary1` is a single Triton program per token;
     - `rr_xpart` is summed in a fixed order (8771-8790).
2. **MoE post-expert RMSNorm sum of squares.**
   - Each phase-B epilogue adds its block's partial with `atomicAdd(&ss_cur()[st + tk], sq)`: 6474 / 6514 / 6549 / 6782 / 6822 / 6857 / 7657 / 7812. A block is 16 output columns in the 6540-6549 variant, so a (token, expert) row gets ~256 partials; the granularity of the other variants was not checked.
   - In the WS tiny builds (TINY / TINY2 / MID) the units go to CTAs statically. `dyn_pool` returns 0 there (5699): SKDYN needs `!OKC_TINY`. What varies is the order in which the ~256 atomicAdds per (token, expert) reach L2, i.e. when each CTA (or its WS helper warp) reaches the epilogue. That is timing.
   - The final pass reads `ss` (8979) and `ybuf` through `__ldcg` after the grid barrier (8885-8893).
   - The main WGS build does not have this: OKC_WGSFINSS=1 forms each route's sum of squares in the final pass, deterministically.
3. **Everything after the MoE is deterministic.** The unpooler runs on bfp sk2 at T 1 and T 5-16 (`NP_MM_PICK` through `_bucket`), and on Triton split-K into fixed-order partials at T 2-4. `_boundary2` is one program per token.

How a rounding becomes visible: an fp32-ulp change in a sum flips a bf16 rounding of m only rarely. One flipped m element becomes ~100-250 flipped f elements through the bf16 unpooler output, and then ~50-100 flipped hidden elements.

### 2.3 The skew data: one computation, a closed set of rounding outcomes (MEASURED)
Scripts and outputs are in this folder. I catalogued every per-token output row (hidden bf16 + stream fp32 bits) of the identical tokens, over all 7 sides and all calls, eager and graph (`rowcatalog.py` → `rowcatalog_out.txt`):

| case group (same token data) | distinct output rows | stack10 / old per row | rows only one group produced |
|---|---|---|---|
| S9 + U9 (seed 5318, MID) | 3 | 208/192, 97/96, 52/52 | stack10 0/357, old 0/340 |
| S16 + U16 (seed 5301, MID) | 2 | 559/529, 92/91 | 0/651, 0/620 |
| S16F (full; tokens differ by position) | 28 | ≈ equal per row | 3/336, 6/320 |
| S8 O1 on / off (TINY2) | 2 / 2 | 112/76, 0/4 ; 56/72, 0/8 | 0, 4/80 ; 0, 8/80 |

- **S9 FAIL.** The two S9 outliers are `s10on` eager 0 at token 8 and `s10off` graph 0 at tokens 1 / 3 / 5 / 7. Both are row R1: bit-identical to what s9on / s9off / s8d / s8doff produced 96 times at U9 for the same token. S9 favours R0 and U9 favours R1. MID splits the 9-route experts 8 + 1 at S9 but not at U9, which changes unit timing (DERIVED).
- **Router-row FAILs (U9 token 8, S16F token 10).**
  - Ids are identical; the weights differ by 11-500 fp32 ulps, ~3e-5 relative (`rowdiff_out.txt`).
  - The S16F alternate row is bit-identical in s9off eager 1 and s8d eager 4.
  - The U9 alternate appears in 2/21 stack10 calls vs 0/20 old (Fisher p = 0.49). S16F: 6/21 vs 2/20 (p = 0.24); eager only 4/15 vs 2/20 (p = 0.37) (`fisher_out.txt`).
  - A router-row change requires an h change, so these come from the attention merge (2.2.1).
- **Every alternative is a rounding-level change (`sparsity_out.txt`).**
  - Output-only alternatives: |Δstream|/|stream| ≤ 2.6e-4. The top 64 of 8,192 columns carry 93-100 % of the energy, and the remaining columns move by ~5e-7 relative (the rmsnorm echo). That is the signature of ~100-250 bf16 flips in f.
  - A lost or doubled sum-of-squares partial (one of ~256) would rescale that expert's contribution to the whole 4096-wide MoE row by ~0.2 %. That would flip f densely, roughly a third of its elements: excluded (DERIVED).
  - The largest alternative is the S16F alternate router row (1.8e-3, dense), the upstream h flip propagating through all 8 experts, and the old stacks produce it as well.
  - On the judge's metric, switching alternatives moves the per-row update error by ≤ 3e-6. Examples: S9 7.658e-3 vs 7.660e-3, S16F 6.408-6.411e-3, against bounds of 0.150 and 0.128 (MEASURED, eager-check messages).
- **Within one call, identical requests on the sliding cases give identical hidden rows** (S8 / S9 / S16: max diff 0). Only the stream can differ, by one MoE rounding alternative, e.g. 3e-6 in one element at S16. **On S16F's flat full-attention plan, tokens 1-15 differ from token 0 by 1 bf16 ulp (1.56e-2) in the hidden and ~2e-2 in the stream** (MEASURED, `percall_out.txt`). The flat plan partitions each request's keys differently. This is independent support that attention partitioning reaches the bf16 outputs.

### 2.4 Window A bitid (job 0684 / 0711) (MEASURED)
Every stack10-vs-stack9 FAIL value is a base variant, as job 0680 (stack9 vs stack8d, no V1z) shows:
- **T1 O1 on 3.2e-4 vs noise 0.** 0680 has the identical line: "T1 O1 on: float rel 3.2e-04 vs stack8d noise 0.0e+00".
- **T3 on 5.6e-5.** In 0680 this is stack8d's own 3-call noise.
- **T5 off 1.3e-3.** stack8d's own noise in 0680.
- **T9 off 4.3e-3.** stack8d's own noise at T9 on in 0680.
- 0680 itself failed at T8 off, T8f on and T16 off in the same way.

**Why T1 (TINY, untouched) differs:**
- T1 is non-deterministic in every version: 21-86 of 300 repeated calls are bit-different (2.1).
- It has both reductions: a 32-split attention merge and the TINY sum of squares.
- bitid's rule (≤ 10 × the A side's 3-call noise, floor 1e-6) fails whenever A happens to draw one outcome three times and B draws another.

Why the B position drew the other outcome in both runs (DERIVED, not needed for the conclusion): bitid keeps all 4 sides resident and runs A × 3 then B × 3. B's calls follow A's, and same-named modules may share host and device state. This position effect is of the same kind as the process-to-process rate spread in 2.1.

### 2.5 How V1z can still change which outcome is drawn (DERIVED)
The arithmetic is identical; only the summation order of the two atomic reductions varies. That order depends on CTA start times and memory latencies. The tiny builds assign units statically, so there are no work-stealing claims to vary. A smaller smem request (and a different carveout, if the driver switches) changes MoE timing, so the draw frequencies can move. The outcome set cannot.

The data shows no significant shift: S9 one-offs 2/21 vs 0/20 (p = 0.49), S8 0/21 vs 2/20 (stack10 fewer, p = 0.23), R1 frequencies p = 0.80 / 0.81.

## 3. Hypotheses: status and cheapest decisive test

| # | hypothesis | status | evidence | cheapest decisive test → expected result |
|---|---|---|---|---|
| a | a different build variant gets loaded (cache key / name bug) | **REJECTED** (measured) | identical SASS, defines and sources; unchanged names for TINY / main / attention / bfp; stack10's modal outputs bit-identical to stack9's; closed outcome set | Done at the desk on the staged builds. Optional box check (1 min): after prepare, print each loaded extension's `.so` path, md5 and per-kernel `cuobjdump -sass` md5. **Expect** identical SASS md5 for every kernel. A mismatch would mean the box did not load the staged cache |
| b | a deterministic but legitimate reduction-order change caused by the smem / ring size | **REJECTED** (measured + impossibility) | the kernel reads no smem-size, SM-id or clock register; ring size is compile-time and equal; a deterministic change would put stack10-only rows in every call, and there are none | Done (`rowcatalog.py` on the skew tensors) |
| b′ | V1z shifts the timing-dependent atomic order, so the draw frequencies move (benign) | **OPEN, plausible, harmless** | no significant shift (p ≥ 0.23 everywhere) | KernelLab's pre-registered K = 30 interleaved run (`dev/research/skew_ratetest_prereg_2026-10-31.md`), **plus an A/A pair** (two instances of one old side). Same code in separate gate processes already differs beyond binomial: batch 32 sliding 77 / 150 / 74 of 300, χ² = 55 on 2 df, Fisher p = 2e-10 (`fisher_out.txt`). Without an A/A reference a Fisher test reads instance effects as V1z. **Expect** the NEW − OLD gap to stay within the A/A spread |
| c | a latent race or a non-coherent (L1 / .nc) read exposed by the carveout | **NOT SUPPORTED, not excluded** | no stack10-specific outcome; every alternative rounding-level and reproduced bit-exactly by the old stacks; MoE cross-CTA data (inter, ybuf, ss, rr_xpart) read only through `__ldcg` / `cp.async.cg` / `ld.acquire`; every `__ldg` / `.nc` read is of constant weights or of predecessor outputs after `griddepcontrol.wait`, the kernel's first statement (8596); the attention finalizer reads through `__ldcg`; fresh-input round-robin soaks (TOL 1e-3) 0 fails in 3 × 4,800 stack10 replays; memcheck found no shared-memory error at S9 / S16 / U16 | **Determinism by construction.** A LAB build of stack9 and stack10 that accumulates the two reductions in fp64 (`ws_acc` / `ws_l` and `ss` as double atomics, converted at read; nothing else changed), then K = 30 skew cases + soak_vj on the box (~10 min after a ~2-4 h desk build). **Expect, if (c) is false:** bit-identical calls (the fp64 → fp32 rounding is order-independent with overwhelming probability) and stack10 ≡ stack9 bit for bit. **If (c) is true:** residual bit differences remain; bisect them by kernel. (Integer fixed-point atomics are the exact alternative, but need a range bound.) |
| d | the comparator, not the kernels | **CONFIRMED** (measured) | bitid10 and skew10 assume a deterministic base; 3 to 5 samples cannot cover a 3-outcome distribution; graph replays exist only on the stack10 sides (a confound) | none needed. KernelLab 31l reached this independently |

## 4. The memcheck error (MEASURED + DERIVED)
**Which call.** It is an API error at `cuFuncSetAttribute` raised inside Triton's `loadBinary` (cuda_utils.so), during the first launch of `_gemm_splitk` from `dense()` (cand_stack10.py:13648) in prepare's `_np_rr_check`.
- `_gemm_splitk` needs 4 stages × (16×128 + 64×128) × 2 B = 80 KB of shared memory, which is more than 48 KB.
- Triton 3.8.0 (the `.venv-judge` stack, torch 2.14.1+cu130) runs, in `driver.c:309-331` (`if (shared > 49152 && shared_optin > 49152)`), first `cuFuncSetAttribute(fun, CU_FUNC_ATTRIBUTE_SHARED_MEMORY_MODE (17), CU_SHARED_MEMORY_MODE_ALLOW_OVERSIZED_SHARED_MEMORY (3))`. Its own comment calls this a "try" at the oversized-smem API, which cuda.h says leaves only 8 KB of L1.
- On failure it falls back to `cuFuncSetCacheConfig` + `MAX_DYNAMIC_SHARED_SIZE_BYTES`. The H200 returns CUDA_ERROR_INVALID_VALUE. Whether the cause is "unsupported on sm_90" or "unknown to the 13.0 driver" is not established, and it doesn't matter here.

**Normal runs.** The same call happens in every process, silently. It is not a sticky error, and the kernel runs with the legacy setting, so behaviour is unchanged.

**It pre-dates stack10.** The identical error, from `dense` in prepare with "ERROR SUMMARY: 1 error", is in:
- `v2bw4_gate/san_memcheck_moe_fused.log`, `san2_memcheck_moe_fused.log`, `san_memcheck_sk2f.log`;
- `stk_stack8_gate/san2_memcheck_moe_fused.log`;
- `stk_s8b_gate/san2_memcheck_moe_fused.log`.

`.venv` (Triton 3.6.0) has no such probe. That is probably why KernelLab saw "3.6 checks and raises".

**Fix for the gate.** SKEW_README's "ERROR SUMMARY: 0 errors" rule was mis-specified for this stack. Count memory errors only (`--report-api-errors no`), or whitelist this one loadBinary call.

## 5. Consequences

### 5.1 Is stack10 safe to submit?
Numerically, yes. stack10 runs stack9's device code, and on the H200 its outputs are drawn from the same small set of rounding outcomes as stack9, stack8d and the board file v2bw4, at the same frequencies. All four are equally non-deterministic at the bit level (about 70 % of repeated calls differ in every gate soak) because two kernels sum fp32 partials with atomics. Every outcome passes the judge's check by a wide margin: rel L2 5e-3 to 8e-3 against bounds of 0.12 to 0.15, and switching between outcomes moves the judge's metric by ≤ 3e-6. Routing ids are unchanged on the skew cases. At large batches the id flips between repeated calls occur at the board file's rate, and each is checked against the reference and passes. The judge checks each call against a tolerance, not bit-identity, so this is neither a correctness nor a rule problem; the A/B and the judge checks already rate stack10 like stack9. What remains unproven is the absence of a latent race. Nothing points to one (no stack10-specific outcome, no alternative beyond rounding level, 0 fails in fresh-input round-robin soaks, clean sanitizers), and the fp64 determinism-by-construction run would close it. This report does not lift the process gates: the pre-registered B1.3 "no submit" and the B1.1 per-shape loss rule. Lifting them is Yannic's call, with the K = 30 rate test (A/A added) as the planned evidence.

### 5.2 If (c) were real: what is at risk in stack9 / v2bw4
I found no candidate. The places to audit first are the in-launch cross-CTA handoffs, which are identical in v2bw4 / stack8d / stack9 / stack10:
- MoE `doneA` release (6556-6571) and acquire (6338);
- the MoE grid barrier and the `ss` double buffer by launch-generation parity (8755-8800, 8885-8893);
- the attention merge counters and parity barriers (4059-4110);
- stack9 / 10's A2 epoch handoff in the pooler / router kernel: tile release at 10981 / 10999, waiter poll `ld.acquire.gpu` at 10679, logits read through `__ldcg` at 10597 / 10603.

All of them use acquire / release atomics and L2 reads in the code I read. The audit was a spot check of ~3,000 of 16,778 lines, not a full proof.

### 5.3 Upstreamable fix
None is needed for correctness. A determinism option is worth upstreaming: SGLang has a deterministic-inference mode, and reviewers value batch-invariant kernels. Costs are UNMEASURED.
1. **MoE (WS tiny builds).** Form each route's sum of squares in the final pass from `ybuf`, as the WGS build already does (OKC_WGSFINSS: warp shuffles + a fixed-order smem sum). The cost is a second L2 read of each route row: ≤ 2 MB at T 16.
2. **Attention.** Write per-split partials to `[copy][split][row]` slots and let the existing last-CTA finalizer sum them in split order, as FA3's combine does. This costs extra finalizer reads. The KB records the merge atomics as tuned, so expect a cost; gate it behind a flag.
3. **Harness hygiene (internal).**
   - Compare distributions, not bit-identity: closed outcome set + rates against an A/A control, as `rowcatalog.py` does.
   - Run identical code in two side instances in every rate test.
   - Keep graph replays on both sides or on neither.

## 6. Evidence in this folder (CPU only, `.venv-judge/bin/python`, from the repo root)
- `scripts/percall.py` → `percall_out.txt`: per call, the variant id and the tokens that differ from s9on eager 0; router-row variants per token.
- `scripts/rowcatalog.py` → `rowcatalog_out.txt`: the closed-set table in 2.3.
- `scripts/sparsity.py` → `sparsity_out.txt`: every variant vs the modal output (energy concentration, rest level, hidden flips).
- `scripts/where.py` / `magnitude.py` → `where_out.txt`: the column structure of the differences.
- `scripts/rowdiff.py` → `rowdiff_out.txt`: router-row variants (ids, weight ulps).
- `scripts/fisher.py` → `fisher_out.txt`: exact Fisher tests; soak overdispersion.
- `soak_bitdiff_out.txt`: the gate-soak table in 2.1 (parsed from `h200/results/*_gate/soak.log`).
- `sass_identity.txt`: the SASS md5s and diff, and the special registers read.

KernelLab's independent read (`dev/research/GROKBOT_answer_2026-10-31l_b13_skew_independent_read.md`, CLAIMED) reaches the same comparator conclusion from per-call hashes. This report adds four things: the source of the non-determinism, the closed-set and bit-identity evidence, the base-variant match for every bitid FAIL, the memcheck call and its pre-stack10 history, and the overdispersion caveat for the K = 30 test.
