# Independent pre-submit correctness review: decode np2b

**Verdict: CLEAN.** No correctness, synchronization, replay-state, precision, licensing, or human-review blocker found.

Candidate: `problems/decode_layer/rebase/cand_vj_np2b.py`  
Expected and observed size: 762,004 bytes  
Expected and observed MD5: `37a338910e963c3c0c5640f288f0051c`

Scope was the np2b review guide, the decode-layer task/reference, the np1b-to-np2b changes, the copied v18 source at commit `86aff75e6aca72511bf9b41b6dc190bf1e763373`, and local compile-only validation. I did not read other np2b reviews, use `okc`, or execute GPU kernels.

## 1. Regeneration and diff

- Executed `problems/decode_layer/rebase/make_np2b.py` with its two `Path.write_text` calls captured in memory, leaving the checkout untouched. Its generated candidate was byte-identical to the on-disk file: 762,004 bytes, MD5 `37a338910e963c3c0c5640f288f0051c`.
- The generator accepted np2's MD5 and v18 SHA pins, found 41 definitions and six matching CUDA/C++ strings, and reproduced the four expected extension builds (`make_np2b.py:42-65`, `make_np2b.py:226-282`).
- A direct line-diff from np1b (MD5 `5e530be356b7a493b1953cf029dce453`) found exactly ten non-equal blocks: header/provenance, the MIT notice, three extension renames, the N2/N3 dispatch and prepare hooks, and the N4 v18 section. There were no unrelated changes.
- The actual hooks are at `cand_vj_np2b.py:12705-12766`, `cand_vj_np2b.py:12776-12777`, `cand_vj_np2b.py:13878`, and `cand_vj_np2b.py:14234-14235`.

## 2. v18 provenance and MIT compliance

- The read-only upstream checkout is at the claimed commit. Its `submission.py` SHA-256 is `111630ff363e5988ca57f28434a2e1a7e9c1d524079c64727b52c6aa287dcb44`, matching the np2 generator's source pin.
- Independently expanding all 40 upstream `_zsrc` payloads produced source byte-identical to np2's embedded inflated v18 source.
- Comparing AST source segments directly against that upstream result found **41/41 copied definitions byte-for-byte equal**, in upstream order, with zero mismatches. The only following changes are the explicitly marked np2b glue assignments and functions.
- The MIT text at `cand_vj_np2b.py:217-237`, after removing Python comment prefixes, is exactly the upstream `LICENSE`, including copyright and permission notices. Provenance and the trimming rationale are clearly stated at `cand_vj_np2b.py:212-215` and `cand_vj_np2b.py:14397-14419`.

## 3. Dispatch, fallback, deadline, and self-check

The trimmed dispatcher preserves the selected v18 routes on the np2 domain:

- o, m 65-224: `run_olayer` (`cand_vj_np2b.py:15577-15578`, claim and rounded tile selection at `cand_vj_np2b.py:14651-14662`).
- o, m 256: `run_v10_tune` (`cand_vj_np2b.py:15575-15576`).
- qkv, m 128: `tt_v14_qkv_run_qkvbig` (`cand_vj_np2b.py:15571-15572`).
- qkv, m 256 and unpooler, m 128/256: pinned cuBLASLt (`cand_vj_np2b.py:15569-15574`).
- Every other shape, and every `None` decline, goes to SGLang's BF16 GEMM at `cand_vj_np2b.py:15579`.

The qb decline path is memory-safe and correct: missing routes, bad layout/dtype/device/alignment all return `None` at `cand_vj_np2b.py:15526-15534`, and the glue then takes the SGLang fallback. Bypassing v18's older custom decline routes is explicitly documented and does not bypass correctness checking or return an uninitialised output.

The outer gate restricts v18 to 65 <= T <= 256 and to layers whose self-check passed (`cand_vj_np2b.py:12712-12719`). Prepare failures disable v18 (`cand_vj_np2b.py:12730-12739`); each layer is checked at m 65, 100, 128, 129, 200, and 256 against an FP64 GEMM with relative L2 < 1e-2 (`cand_vj_np2b.py:12741-12758`). Failed layers remain on np1b/cuBLAS paths. Successful paths are warmed again before timed capture (`cand_vj_np2b.py:12759-12761`).

`NP2_V18_S` is an **admission check before v18 build**, not a watchdog that cancels a build already in progress (`cand_vj_np2b.py:12722-12729`). This is consistent with the code's stated admission behavior; the supplied judge result reached the end of prepare in 97.3 s.

cuBLASLt is disabled on non-sm_90 hardware, on a version mismatch, or when descriptor restoration/validation fails (`cand_vj_np2b.py:14952-14958`, `cand_vj_np2b.py:14975-14995`). The exact required version is 130101. The fixed table is reduced to only the three dispatched entries at `cand_vj_np2b.py:15538-15539`.

## 4. Kernel synchronization audit

### ol_projection and rl_early_projection

- mbarriers are initialized before use and published with `fence.mbarrier_init.release.cluster`; CTA synchronization separates initialization from consumers (`cand_vj_np2b.py:14476-14486`, `cand_vj_np2b.py:15058-15071`).
- Stage reuse waits for the relevant WGMMA group to complete before empty-stage release/refill (`cand_vj_np2b.py:14497-14520`, `cand_vj_np2b.py:15082-15105`). TMA stages feed WGMMA descriptors only; there is no generic-read/TMA-write proxy handoff requiring an additional consumer fence.
- Epilogue shared-memory reuse follows `wgmma.wait_group 0` and a consumer barrier, with a common CTA join before global stores (`cand_vj_np2b.py:14520-14536`, `cand_vj_np2b.py:15105-15121`). Active configurations have one consumer warpgroup; the builder rejects unsafe multi-warpgroup configurations without a producer (`cand_vj_np2b.py:14592-14605`).
- Arbitrary o rows in 65-224 are rounded up only for tile selection. TMA handles out-of-bounds padded rows, accumulators are explicitly zeroed, and global stores are guarded by `mt*T+token < m` (`cand_vj_np2b.py:14493-14495`, `cand_vj_np2b.py:14534-14536`). No uninitialised degenerate-row read was found.

### qb_kernel, active config `<64,36,128,3,8,539,5>`

- Padding writes have a shared async-proxy fence (`cand_vj_np2b.py:15248-15255`); the active LR == NR configuration does not need padding. Barrier initialization and the cluster-visible reduction barrier are published before use (`cand_vj_np2b.py:15271-15288`).
- The initial cluster arrive is warp-uniform. Producer and consumer warpgroups wait at different source PCs, but every warp reaches its own wait uniformly; this satisfies PTX's `.aligned` rule, which is warp-scoped. The consumer-only RED5 `bar.sync 1,128` pairs are also uniform across that consumer warpgroup (`cand_vj_np2b.py:15384-15397`).
- WGMMA completion precedes empty-stage release and epilogue reuse (`cand_vj_np2b.py:15328-15341`, `cand_vj_np2b.py:15384-15397`). Remote `st.async` reductions use mbarrier transaction counts and an acquiring wait before shared-memory reads (`cand_vj_np2b.py:15218-15225`, `cand_vj_np2b.py:15360-15383`).
- All cross-CTA waits are inside a three-CTA cluster launched with `cudaLaunchKernelEx`; there is no grid-wide wait or missing co-residency assumption (`cand_vj_np2b.py:15445-15459`). The selected m 128 route has positive work on every rank and exact 64-row groups; output stores are bounds-checked (`cand_vj_np2b.py:15242-15245`, `cand_vj_np2b.py:15343-15353`).

No missing shared/global proxy fence, illegal aligned-barrier participation, non-co-resident in-grid wait, or active degenerate-input uninitialised read was identified.

## 5. Cross-call state, graph replay, and precision

- Every custom route allocates a fresh output per call: olayer `cand_vj_np2b.py:14628-14635`, cuBLASLt `cand_vj_np2b.py:14997-15008`, rl `cand_vj_np2b.py:15191-15201`, and qb `cand_vj_np2b.py:15496-15504`. Returned `.view(1,T,N)` objects are views of those fresh outputs, not persistent state buffers.
- Prepare retains only weights/repacked BF16 weights, extension plans, and scratch. Repacking uses contiguous/reorder/gather operations without reducing weight precision (`cand_vj_np2b.py:14607-14626`, `cand_vj_np2b.py:15010-15013`, `cand_vj_np2b.py:15480-15494`).
- The 128 MiB cuBLASLt allocation is prepare-time scratch shared by plans, not an output cache (`cand_vj_np2b.py:14960-14964`). Each call uses the current CUDA stream and the plan's validated workspace size (`cand_vj_np2b.py:14920-14927`). This is compatible with sequential graph replay on the judge stream.
- Compilation, packing, checks, synchronizes, and warm-up are confined to prepare. The timed dispatcher branches on shape/layout metadata only and contains no host synchronization or input-value-dependent host branch.
- Custom WGMMA paths use BF16 inputs with FP32 accumulators and BF16 output. cuBLASLt explicitly selects FP32 compute, disables fast accumulation, rejects non-FP32 accumulators and TF32, and emits BF16 (`cand_vj_np2b.py:14748-14765`, `cand_vj_np2b.py:14806-14818`). SGLang fallback remains BF16. No lower-precision activation or weight path was introduced.

## 6. Readability and local validation

The N4 section is plain, navigable Python/CUDA/C++ rather than compressed or executed source. Its header identifies provenance, kept and removed modules, and the reason for trimming (`cand_vj_np2b.py:14397-14419`). The new dispatcher is a compact 47-line marked section at `cand_vj_np2b.py:15537-15583`. Upstream CUDA remains dense, but it is directly inspectable and byte-traceable to the cited MIT source.

Local compile-only checks, run through `dev/gpurun` with no GPU lock and no kernel launches:

- Full candidate Python `compile(...)`: PASS.
- Exact generated olayer CUDA for sm_90a: PASS; all configurations compiled with zero spills.
- Exact generated rl CUDA for sm_90a: PASS; zero spills.
- Exact generated qbig CUDA for sm_90a: PASS; all three compiled configurations, including active 539/RED5, with zero spills.
- Exact cuBLASLt C++ module against local PyTorch/CUDA headers: PASS; only pybind visibility warnings.

Local compiler: CUDA 13.4. No fresh judge run, numerical GPU test, sanitizer, or graph replay was performed in this review; those are outside the requested compile-only scope. The supplied judge check `11b90b2da50a42df` was not treated as a substitute for the static audit.
