# Pre-submit correctness and legality review: `cand_gld_h.py`

Candidate: `problems/decode_layer/gemm_largeT/cand_gld_h.py`  
Base: `problems/decode_layer/rebase/cand_vj_np2b.py`  
Review was read-only with respect to candidate contents. No `okc`, GPU job, or new device compile was used.

Evidence labels: **MEASURED** means a command or static/dataflow check executed in this review. **CLAIMED** means runtime evidence read from the author's handoff or supplied judge/preflight artifacts and not independently rerun.

## 1. Diff scope — CLEAN

- **MEASURED:** `md5sum` returned candidate `9017e5b14a25a33364c9bffcf3d3538d` and base `37a338910e963c3c0c5640f288f0051c`, matching the requested prefixes.
- **MEASURED:** Ran `.venv/bin/python problems/decode_layer/gemm_largeT/make_gld.py h`; it regenerated the candidate with the identical full MD5 `9017e5b14a25a33364c9bffcf3d3538d`.
- **MEASURED:** The complete np2b-to-candidate unified diff has only the header note, the two discard implementations and their call-site gates, the disabled `S1EL`/`DISCH` options, and the new FP32 cuBLASLt prepare/run/fallback block. No existing CUDA/CUDA-source string or existing extension name changed. The sole new extension name is `gld_cublaslt_f32_v1`.
- **CLAIMED:** The supplied `cand_gld_h.preflight.json` records PASS and `identical_device_code: true` against np2b.

## 2. Discards hit dead data only — CLEAN

### Buffer and cache-line bounds

- **MEASURED:** `P_o` is a contiguous `[1,T,8192]` BF16 or FP32 tensor. A row is 16,384 bytes (128 lines) for BF16 or 32,768 bytes (256 lines) for FP32. `PLINE=128//P.element_size()` and `NL=8192//PLINE` cover exactly one row, with no partial first or last line.
- **MEASURED:** `P_pr` is a contiguous `[1,T,4608]` FP32 tensor. Its 18,432-byte row is exactly 144 lines: the first discard covers 128 lines / 4,096 floats and the second covers 16 lines / 512 floats, with no gap or overlap.
- **MEASURED:** These are fresh PyTorch allocations (including the v18 o-projection outputs), whose base alignment exceeds 128 bytes; both row strides are multiples of 128. Thus every discard address is 128-byte aligned and no discard crosses into a neighbouring row or live allocation.

### `P_o`: all readers after `_boundary1`'s discard

- **MEASURED:** `_boundary1[(T,)]` has one program per token and `S==1` is required for `DISC`; program `t` alone loads row `t`. No other CTA reads that row.
- **MEASURED:** After the discard, the kernel uses only the already-loaded register value `a` and reduction `ssa` to form `n`, `s1`, and `h`. Later stages read `h` (pooler+router), then `P_pr`, `xm`/routing outputs, expert output `m`, `P_un`, and `s1`; `_boundary2` produces the returned `out` and `s2`. Neither the residual stream nor any returned/next-layer input is `P_o` or reads it again.

### `P_pr`: all readers after `_route`'s discard

- **MEASURED:** `_route[(T,)]` likewise has one program per token, with `S==1` and FP32 required for `DISC`; program `t` alone loads pooler and router row `t`.
- **MEASURED:** Before the discard, the program has formed `logit`, `pooled`, `ids`, `lids`, and `wts`. After it, only register values `pooled`, `ssp`, and `gpre` are used to form and store `xm`. The experts then read `xm`/`lids`/`wts`, unpooler reads `m`, and the final boundary reads `P_un` and `s1`. `P_pr` is never an output and has no later reader.

### Ordering, replay, and storage reuse

- **MEASURED:** The discard asm is impure and consumes the block-wide `ssa`/`ssp` reduction, providing the intended dependency after the row loads. `PDL_MAX_T=32`, while both discards require `T>32`; producer and consumer launches are therefore stream-ordered, with no PDL overlap.
- **CLAIMED:** The handoff's judge-Triton 3.8 sm_90 SASS audit reports the discard `CCTL` instructions after the reduction barrier and last loads. The same glue is used by h. The reported glue memcheck/synccheck runs at T=33/128/256 found zero errors and discard-on/off outputs bitwise equal.
- **MEASURED:** CUDA-graph replay captures the same producer → last-reader → discard order. Every replay fully rewrites `P_o` and `P_pr` in their GEMMs before the discard; neither tensor is held in `state` or returned.
- **MEASURED:** If the caching allocator recycles either dead allocation for later locals, those locals (`ids`/`xm`/`m`/`P_un`/`s2`/`out`, as applicable) are produced before being read or returned. Graph capture preserves that rewrite-before-read order. At the next call, fresh inputs are initialized before use and the intermediate GEMM outputs are again fully rewritten. Indeterminate discarded contents therefore cannot escape.

## 3. Cross-call state and harness effects — CLEAN

- **MEASURED:** The diff adds no L2 persistence/access-policy API, timing/harness interaction, output cache, or input-derived state. The new persistent objects are only prepared weights/descriptors, cuBLASLt plans, and a 1 MiB workspace, all independent of `data` and created in untimed `prepare`.
- **MEASURED:** The dropped variants are inactive: `GLD_S1EL=False` and `GLD_RH=False`. Their constexpr branches cannot execute. No new active `evict_last` store or h discard remains; pre-existing np2b cache-hint code is unchanged.
- **MEASURED:** The active discards invalidate dead intermediate lines rather than preserving data across the judge's cold-L2 flush. No computed output or input-dependent value is reused between calls.

## 4. Pinned cuBLASLt plans — CLEAN

- **MEASURED:** The source transformation matches two BF16 D-layout constructions and changes both to FP32; it also matches all three algorithm type lists and changes C/D to FP32. The C++ context/plan types are renamed for the new module. Both selected layouts (0 and 1) describe `x @ w.T` for contiguous row-major PyTorch tensors.
- **MEASURED:** `CUBLAS_COMPUTE_32F` is retained, fast accumulation is disabled, `add()` requires FP32 accumulators and rejects TF32, and `cublasLtMatmulAlgoCheck` validates the restored algorithm against the actual FP32 C/D descriptors. Restore also verifies all nine pinned config fields and workspace size before admission.
- **MEASURED:** The prepare self-check compares FP32 output against an FP64 `x @ w.T` reference and admits a plan only below relative L2 `1e-4`. Version mismatch returns with an empty plan map; any exception clears all admitted plans. A failed restore/self-check for one shape simply omits that shape.
- **MEASURED:** At run time, noncontiguous/misaligned input or nonzero `plan.run` status falls through to the original `torch.mm(..., out_dtype=torch.float32)`. No extra lower-precision output conversion was introduced.
- **MEASURED:** A meta-tensor host-branch check exercised T=127/128/129/255/256/257 with both a successful fake plan and forced `rc=-1`: exactly T=128 and T=256 called the plan; all nearby shapes and forced failures took `torch.mm`, returning `[1,T,N]` FP32 metadata.
- **CLAIMED:** The supplied judge log records both plans enabled with self-check relative error `9.1e-06`, total prepare 117.2 s (well below 300 s), and judge check `95fec00015464680` passing 13/13 at 2.0960×.

## 5. License and attribution — FINDING (non-blocking)

- **MEASURED:** The header contains the complete MIT permission/warranty notice and `Copyright (c) 2026 Nathen Fernandes`, with the v18 repository and commit attribution. The new gld block also identifies the derived `LtPlan` as v18 MIT code. Attribution/licensing requirements are satisfied.
- **FINDING (documentation only):** Header line 217 still says v18 is “used here only for qkv / o / unpooler at 65 <= T <= 256.” That scope became stale when the derived LtPlan was added for pooler+router at T=128/256. Update this sentence to include the new pr use; no code or license-text change is needed.

## 6. Held-out data and nearby shapes — CLEAN

- **MEASURED:** Pinned plans are keyed only by exact T=128/256, but discard correctness does not depend on those keys: at T=127/129/255/257 and larger held-out T, the same contiguous whole-row lifetime analysis applies with the ordinary GEMM path.
- **MEASURED:** Both discard gates handle arbitrary token counts, including non-powers of two and T>256. BF16 and FP32 o-projections select the correct line count. Router choice, MoE backend/chunking, attention type, batch/context, and page size change producers or consumers but introduce no additional reader of `P_o` or `P_pr`.
- **MEASURED:** `S==-1`, split-K, and parallel-glue paths do not take these discard call sites; their guards require the single-partial, one-program-per-row paths reviewed above.
- **CLAIMED:** The handoff reports the 47-case eager/graph gate, nearby-shape tests, 300-replay and changing-input soaks, and glue sanitizers all passed. These were not rerun in this review.

## Findings list

1. **FINDING (non-blocking):** Update the header's stale v18 usage scope at `cand_gld_h.py:217` to mention the derived pooler+router LtPlan at T=128/256. The MIT notice and attribution themselves are complete.

No correctness or legality blocker found.

Final verdict: FINDINGS (non-blocking)
