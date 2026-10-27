CLEAN — no r18 correctness, rules-compliance, frozen-selection, DFL/PDL memory-ordering, or hot-loop register-allocation blocker found in `problems/moe_w4a16/cand_r18_fb.py`; one inherited low-severity validation-exception hardening note follows.

Reviewed the exact candidate against `cand_r17_fe.py`, the round-11 handoff, and the r18 scripts. Candidate MD5 is `4b2445a9862b8419286579a73a1b12b5`; SHA256 is `34dd0424aa054c48ecf000b7c5eabb170708d8f401414e28302083fb0e722036`. The supplied judge result is check `e5a844c557104e52`: 1.900x [1.871, 1.928], 5/5, prepare 56.0 s, with no fallback lines. The workdir and `r18/cand_r18_fb.py` copies have the same MD5.

This was an independent review: no `PRESUBMIT_*` file was read, no `okc` command was run, and no existing source file was modified. Builds and runtime jobs used `dev/gpurun` (8 GB cap), `.venv-judge/bin/python`, and CUDA 13.4.

## Issues

- **Low (inherited, validation-exception path only) — `problems/moe_w4a16/cand_r18_fb.py:2642-2652`.** If `_validate_table` catches an exception after a DFL K1/K2 has executed but before K3 runs, its DF-off retry does not clear `state["rdy"]`. The retry passes `nrdy=0`, so the stale counters remain. Confirmed by control-flow inspection: K3 is the only reset (`:1607`), and there is no host-side reset in the exception handler. This does not affect the successful judge run or any normal replay/fallback path tested here, and it is unchanged from r17. **Fix:** add `state["rdy"].zero_()` immediately after the synchronization at `:2643`, before either fallback branch.

## Evidence

### Diff and frozen selection

- L13 is implemented by `dequant13` at `cand_r18_fb.py:236-245`, used by the GEMM loop at `:856-866`; the matching bit permutation is constructed at `:2120-2132` and applied in `_repack_one` at `:2144-2169`.
- The new adaptive K1/K2 variants are at `:2004` and `:2017`. Buckets 32/128 select adaptive 16-token tiles, bucket 8 selects the KS2 K1, bucket 1024 selects the a4 K1, and the new bucket 4 preserves the previous bucket-8 choice (`:2061-2071`). `DEFAULTS_BOARD` includes the matching DF-off bucket 4 (`:2049-2059`).
- `TUNE=False`, `MVARIANTS=[]`, and unrelated optional features are compiled out (`:1983-1988`, `:2029`, `:2684`). The exact sm_90 build contains 25 GEMM variants and two combine forms. Every GEMM emits the early `PREEXIT` launch trigger.

### Lossless L13 repack and exact device decode

I built a separate review kernel that calls the candidate's actual `moe::dequant13`. For every output word it independently locates the original packed input nibbles using the inverse row/fragment mapping, converts those E2M1 codes to the exact raw BF16 fragment representation, and compares all four output registers. It does not use the candidate's POS table or old decoder to obtain the expected values.

- All 32 local W13 experts and all 32 local W2 experts passed: **201,326,592 32-bit words, zero fragment mismatches**. This covers every code bit of every real matrix.
- An independent inverse scale permutation recovered all **100,663,296 scale bytes exactly**. Multiplying each global scale by 256 and dividing by 256 was also bit-exact.
- There were no zero-scale groups in these real weights, so code inversion required no don't-care canonicalization.
- The packed storage is not wider than the input: eight 4-bit codes occupy one 32-bit word, exactly 4 bytes per eight codes; scales remain uint8 and global scales FP32. The live fused post-norm weight remains BF16 at `:2476`, with `1 + w` formed in-kernel. No IL/IL2 variant is present to create another weight layout.

### Exact sm_90 SASS and DFL/PDL ordering

I rebuilt the exact generated source with CUDA 13.4 for `compute_90/sm_90` and the candidate flags (30.6 s, 25 variants). Generated-source SHA256 was `f95c3609f65faa68a2fee07fcf74510b81acaae0bad1eedd5f82010c1192e535`; the build hash `d543598aca1c` also matches the supplied r18 SASS identifier.

- All five DFL K1 variants satisfy `STG < BAR.SYNC 0 < MEMBAR.ALL.GPU < REDG` on every CFG path to a release. DFC=0 K1 variants have no release, as expected.
- The original binary's K2 also contains a standalone `pdl=0, dflow=0` path that intentionally has neither an acquire nor a PDL wait; the frozen host never selects it. I therefore audited the original CFG and built two review-only specializations of the same CUDA source for the modes actually used by the host: `pdl=1, dflow=17` and `pdl=1, dflow=0`.
- Using embedded source lines to distinguish weight prefetches from intermediate reads, **all 607 dependent K2 intermediate reads** (142 direct and 465 cp.async) in all 12 K2 variants follow `ACQBULK` or the acquire `LDG.E.STRONG.GPU` plus `CCTL.IVALL`, as appropriate. Original and specialized dependent-instruction signatures are identical. There are zero non-coherent `.nc` intermediate reads.
- K3's 16 dependent y loads and its scalar counter reset all follow `ACQBULK` in `moe_combine<true>`, matching `:1606-1607`. The non-PDL form relies on ordinary stream order.

### Counter accounting and tile/bucket boundaries

- An independent task/flush model checked all eight DFL configurations over **3,448 distributions**, including adaptive W1/W2/W4 widths, zero-task CTAs, hot experts, boundary counts, and grid-size edges. Every task was released exactly once and every expert's release total equalled `k1_need`.
- The requested edges all passed end-to-end: bs31/32/33, 47/48, 64/65, and 127/128/129. Adversarial hot-expert routes cover partial 16-token tiles and exact tile boundaries; bs1100 also covers the 1024+76 chunk tail.
- Every normal, generic-scale, no-local, chunked, forced-a4, and DF-off replay checked `rdy == 0` after every replay.

### Fresh-input CUDA-graph replays

Every graph was captured once. Every replay copied in new hidden states, top-k IDs, and top-k weights, read a 256 MiB cold-L2 buffer, replayed, synchronized, and ran `reference.check_implementation` (or the exact-zero check for no-local routes).

- Required sizes: **114/114** at bs1, 3, 4, 5, 8, 9, 16, 32, 33, 48, 64, 65, 128, 129, 256, 257, 512, 1024, and 1100, normal and skewed.
- Additional 31/47/127 edges: **30/30**.
- Adversarial hot1/hot4/all8/sparse1/no-local/duplicate routes: **264/264**.
- Forced-small exact a4, changing only bucket selection so the same variant fits sm_120: **60/60** at bs8/24/32/33 with normal, skewed, hot, all8, and duplicate routes.
- Generic-scale fallback forced by a valid negative E4M3 scale: **16/16**.
- Total: **484/484 fresh-input, cold-L2, reference-checked graph replays passed**, with counters zero after every replay. Three additional fresh-input replays passed on the late-build-failure fallback.
- Injecting a failure before each DFL graph-validation attempt made every affected bucket retry its exact `table_board` entry, as required.

### Slow-producer poison and release counts

Using NaN-poisoned intermediate storage and exact per-expert expected release counts:

- **294/294 valid runs had zero poisoned rows and zero counter mismatches**: normal, skewed, hot1, hot4, all8, duplicate, delayed-producer, and delayed-nonzero-warp-store cases, including forced-small a4.
- NOPOLL detected poison in **25/25** control runs; removing the DFL barrier with delayed stores also detected poison in **25/25**. Thus the acquire and barrier tests are sensitive to the intended failures.

### Compute sanitizers

All candidate runs checked finite output and zero counters afterward.

- Exact candidate memcheck: 28 cases covering every requested size, tile edges, chunking, and adversarial routes: **0 errors**. Forced-a4 memcheck: six more cases, **0 errors**.
- Exact candidate racecheck: 15 cases with the CTA-3 filter plus one unfiltered bs8 run: **0 hazards, 0 errors, 0 warnings**. Forced-a4 racecheck: six cases, **0 hazards**.
- Exact candidate synccheck: 15 cases: **0 errors**. Forced-a4 synccheck: six cases, **0 errors**.
- Removing the x-ring barrier produced reported `lds128`/`cp_async_x` races at both bs16 and bs32 (4 displayed hazards/16 errors per run), including the new a2 K1.
- Native sm_120 positive controls also fired: **128 synccheck errors, 257 memcheck errors, and 1 racecheck hazard**. These native controls supersede an initial control-only binary that lacked sm_120 code; no candidate result depended on that binary.

### Rules, prepare time, and fallbacks

- Static inspection found no reference/harness import, network access, process creation, timing patch, input-derived host branch, output cache, or host synchronization in the timed path. `torch.cuda.synchronize` occurs only in prepare/validation. Native extension construction is prepare-time `load_inline`; `kernel_fn` reads current inputs and allocates fresh work/output tensors.
- Normal local prepare completed in 30.7 s in fused mode; the supplied judge prepare was 56.0 s.
- A fault injected **after a complete native build** exercised the outer fallback: total prepare was **28.1 s** (`mode=torch` locally), well below 300 s. Its fallback passed three fresh-input graph replays and reference checks.
- Forced DFL validation failures selected the exact DF-off board entries. Generic-scale and shared-memory fallbacks use DFC=0 kernels and the ordinary PDL wait; the separate K3 still clears counters when the original selection had DFL.

### Registers and local memory

Resource usage matches the supplied judge log, including the 221-register, zero-stack a4 K1. Against an independently rebuilt r17 FE binary, common variants differ only as follows: the a4 DFL K1 is 219 -> 221 registers with zero stack, the KS1 board K1 is 239 -> 238, and the two generic-scale fallbacks grow stack 16 -> 32 bytes without adding HMMA-loop spill instructions.

Every r18 table-selected kernel has **zero spill loads/stores inside its HMMA clusters**, including both new a2 variants. Direct `ptxas -v` does report stack traffic elsewhere: the a2 K1/K2 have 20/16 bytes of spill stores and 56/32 bytes of spill loads, respectively, all outside those clusters. Thus the result is not a claim of zero stack everywhere. The DF-off bucket-1024 board K2 (`dss=513`) also has the same single cluster-local LDL already present in r17. There is no new r18 hot-loop spill regression.

## sm_120 runtime coverage limitation (informational, not a source defect)

The local RTX 5070 Ti has 101,376 bytes of opt-in shared memory per block. Measured a4 K1 requirements are 101,360 bytes at bs34 (fits) and **101,392 bytes at bs35 (does not fit)**. At bs256/512/1024 it needs 107,456/114,624/128,960 bytes.

Consequently, exact-file local runs at bs256, 257, 512, 1024, and the first chunk of bs1100 used fallback3. Those runs validate the fallback, not large-a4 execution. Forced-small tests at bs8/24/32/33 did execute the exact a4 variant through graph replay, poison, and sanitizer suites, including its adaptive control flow and DFL protocol.

The supplied H200 judge result/profile independently covers scored bs256, test bs257, and the prepare-time table/self-test paths without fallback. Large-shape a4 addressing and occupancy at bs512/1024/1100 and large adversarial routes remain **judge-only** from this review's perspective; I did not independently execute them on H200. No source change is indicated by the local evidence.
