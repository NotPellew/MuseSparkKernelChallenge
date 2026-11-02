# cand_hyb.py (muse_bf16_proj, final push 2026-11-02)

md5 `94b4ef6283422f6c55b26e66fa3304a1` (687,971 bytes, first line `# okc: problem=muse_bf16_proj`). Regenerate: `python3 gen_hyb.py` (asserts the md5 of A and of B and the sha256 of the v18 blob; output is deterministic).

## What it is
A = `problems/bf16_proj/pubbase_20261102/keell/cand_keell_p3.py` (d997b0ae, keell0renz Apache-2.0 derivative, judge a499ee93 1.5150x),
with two additions and nothing else changed (`diff` vs A: 430 added lines, 0 removed, 0 changed):
1. Header comment lines after line 1: Nathen Fernandes' full MIT text for the v18 extract and the lineage statement. A's own header (keell0renz Apache-2.0 + NOTICE, vjeux, alygg77, chenwainuo, Matsvei, CUTLASS BSD-3, Nathen @ 7385e5d with MIT text) is untouched.
2. A block appended at the end (wraps A's final `prepare` / `kernel_fn`): routes **qkv_gate m=32 and qkv_gate m=128** to two kernels of Nathen Fernandes' v18.
   No r12 code is imported (r12 is not part of A; the v18 qkv kernels are Nathen's, not r12's). If a "from r12" line is wanted it would be wrong, so none is added.

## Imported cells (every other cell, and all nearby m, stay on A's route)
| cell | source | kernel in B's judge profile | route in v18 (86aff75, sha256 111630ff...) |
|---|---|---|---|
| qkv_gate m=32 | v18 `tt_v10_m32x` qkv branch | `m32x_q_gemv<1,4,1,1,5,0,128,0,2304,8192,...>` (B profile 11.6-11.9 us, one kernel) | `candidate_v10`: `tt_v10_m32x_run_m32x` -> `tt_v10_m32x__q_run`, plan from `tt_v10_m32x_prepare_m32x` (qkv_gate only), fmt 1 (12-bit lossless c12) then fmt 0 (BF16) as fallback |
| qkv_gate m=128 | v18 `tt_v14_qkv` qkvbig | `qb_kernel<64,36,128,3,8,539,5>` (B profile 13.5 us, one kernel) | `candidate_v14`: `tt_v14_qkv_run_qkvbig`, config 0 of `tt_v14_qkv_EXPERIMENT_CONFIGS`, route table `{128: 0}` |

A's routes for these: m=32 cuBLASLt split-K (`nvjet..splitK` + `splitKreduce_kernel`, FP32 reduce, 2 kernels, profile 10.5 us but judge 13.68 us because of the 2-kernel gap); m=128 cuBLAS `nvjet_sm90_tst_48x64` (15.1 us, judge 15.46 us).

Extraction (`v18_qkv_extract.py`, 309 lines, sha256 5f7fd1e8c7e2cbace597a0ec75f8ac8b0765d7cd75f95d39e9605a8d9701e162): the 32 top-level statements that the two paths need, found by an AST name closure from 13 seed names, cut out byte-for-byte from the v18 text (the v18 text itself is read from B's pinned blob, sha256 checked). Each statement is defined exactly once in v18 (asserted). The extract is embedded zlib + base64 (like B), checked against its sha256 at prepare time, and exec'd in a private namespace (`torch`, `hashlib`, `load_inline`, `_zsrc_*` provided). Only two things are not byte-identical to v18's flow:
- `tt_v14_qkv_EXPERIMENT_CONFIGS` is cut to its first entry in the private namespace (so only the routed template instance is built; v18 builds 3). Same `qb_kernel<64,36,128,3,8,539,5>` template instance, fewer launch-switch cases; compile-checked (below).
- `_hq_prep32` replays the qkv branch of `tt_v10_m32x_prepare_m32x` with the same calls and the same verification (one-hot + random, formats 1 then 0), because that function also references the pooler/unpooler builds that are not extracted.

## Rule check of the two imported kernels (read from the decoded CUDA, MEASURED by reading, not by running)
- FP32 accumulation (mma / wgmma f32). Cluster split-K partials are exchanged as FP32 (`st.async.shared::cluster ... v4.f32`, `float4` DSMEM reads) and summed in fixed rank order; the single BF16 conversion is the final store of the completed value (`__float2bfloat16_rn`; `m32x_q_store`, `qb` emit / `__floats2bfloat162_rn` after the FP32 cluster sum). No BF16 value is reduced; no atomics; no BF16-before-reduce split-K. m32x `HILO` (float output) is not the instance used (fmt 0 / 1).
- Weights: c12 repack is lossless (low byte exact + window code + exact patching of out-of-window weights) and is bit-verified in prepare (`q_verify_onehot` exact, `q_verify_random`); qkvbig uses the original weights untouched (`w.contiguous()`, no copy at 2304 % 36 == 0).
- Not the router; the FP32 router at m <= 8 is untouched (A's rgemv path).
- CUDA-graph safe: no host sync, no `.item()`, output `torch.empty` inside the call (as B shipped it); host statics only cache the driver entry point and smem attribute. Dispatch is on (layer, m, shape, dtype, contiguity, 16-byte alignment) only, never on values. Fresh inputs: nothing keyed on `x` pointers (the TMA map is re-encoded per launch).
- Async content to be soaked by T3 before any submit: both kernels use mbarriers / cluster barriers / st.async (qkvbig also TMA + wgmma). B already shipped the same kernels (judge 9/9, two runs) but the gate says soak before submit.

## Prepare-time guard (in the appended block)
- Armed only on an H200 (`sm_90`, name contains H200); otherwise the block does nothing (the local sm_120 PC cannot run it).
- The two nvcc builds start in a background thread at the start of `prepare` (CPU only, overlaps A's builds / tuning, like A's own vjeux warm thread); the later build calls hit the torch extension cache.
- After A's own prepare, per cell: v18 prepare (plan + exact verify), then an fp64-reference numeric check on normal and 1 %-outlier inputs with probe rows (rel L2 < 6e-3, probe < 1e-3, same bars as A's `_v6_ok`), then a paired cold-L2 CUDA-graph timing against A's route (24 reps interleaved, 256 MB flush). A cell is adopted only if hyb < 0.97 x base. Any exception, bad number or slow timing leaves A's route for that cell.
- One log line per cell: `HQ|m32|base .. us hyb .. us ratio ..` and `HQ|DONE|adopt=...`.

## CLAIMED gain
Basis: judge per-cell numbers of A (a499ee93) and B (9217ec59, 3e6185f4), brief: B faster by +13.9 % at qkv m=32 and +15.3 % at m=128.
- qkv_gate m=32: 13.68 us -> about 12.0 us (-1.7 us). qkv_gate m=128: 15.46 us -> about 13.4 us (-2.0 us). Total -3.7 us.
- A's 30 `yours` values sum to 322.7 us. -3.7 us is -1.15 %, so about 1.5150 x 1.0116 = **about 1.532** if the score tracks summed time. The submit gate is 1.5301, so the margin is thin (+0.1 to 0.2 %), well inside judge noise. This candidate only helps if the two cells really keep their judge gain; the earlier 1.5363 estimate needs the extra cells below.

## Cells NOT imported, and why
Per-cell judge gaps of B over A at o m=1 (+5.3 %), router m=32 (+5.2 %), unpooler m=8 (+3.3 %) are launch-level noise, not kernel gains. The kernel GPU times in the two judge profiles are equal within 0.2 us: o m=1 A `cgemv_kernel<2,64,1024>` 4.1 us vs B `smallm2_gemv` 4.3 / 3.9 us; router m=32 A `routertail_small_kernel<4,16,4>` 4.4 us vs B `rr_kernel<32,16,4,1,2,1>` 4.2 us; unpooler m=8 A `gv<...>` 3.6 us vs B `smtrace_gemv` 3.5 us. Importing them would add builds (smallm2 / rr TMA / smtrace) and prepare time for no measurable gain, so they were left out. The 1-1.4 % cells (o d16, o v1, qkv v32) are noise as stated in the brief.

## Prepare-time estimate (CLAIMED; basis below)
- A: about 130 s (brief; A's own log shows `PREP done in 55 s` for the cuBLASLt / gv phases, `V6|DONE ... 24.9 s`, plus its builds).
- Added by this block: exec of the extract < 1 s (the two CUDA texts decode from zlib); nvcc of the two extensions about 25-30 s each (A's own source comment: "main build ~25 s" for a comparable TU), started in the background so they overlap A's 55 s GPU-bound tuning; worst case (no overlap, slow CPU) +60 s serial. Plan + exact verify of the m=32 weights, qbig warm launch, numeric checks and 2 paired timings: under 10 s. B's whole v18 prepare, with all its builds and tables, was 54-66 s, so two of its builds cannot exceed that.
- Estimate: 140-190 s total, ceiling about 200 s, under the 240 s line and the 300 s limit. No autotune beyond one paired timing per cell.
- Not measured: no H200 run was made (not allowed here). The first judge check log (`[HQ|DONE|... s]` and the check's own timing) will show the real figure.

## Checks run here
- `py_compile` and `ast.parse` of `cand_hyb.py`: OK.
- Compile-only preflight (`pf_hyb.py`, judge nvcc 13.0.88 `-cubin -arch=sm_90a`, via `OKC_MEM=11G OKC_NOLOCK=1 OKC_SKIP_STALE_LOCK_CLEANUP=1 MAX_JOBS=1 dev/gpurun`, `--jobs 1`, MemAvailable 16.8 GiB at start, one nvcc at a time; log `preflight_hyb.log`, `cand_hyb.preflight.json`): 3 TUs compile, 0 spills: `m32x_q_gemv<0,...>` 92 regs, `m32x_q_gemv<1,...>` 93 regs, `qb_kernel<64,36,128,3,8,539,5>` 90 regs / 1377 instr / 4 HGMMA; A's own import-time TU (ol_projection, routertail_small) identical to before. Verdict FAIL is only the known `no TASK.md above the candidate` location artifact (same as for A). The preflight device-only compile does not cover the host side or any execution.
- `test_hq_logic.py` (fake kernels on the local GPU under `dev/gpurun`): adopt / reject by numerics and by timing, dispatch by shape, fall-through for other m, other layers, non-contiguous x, CUDA-context bind called: PASS. This tests my block's control flow only; the v18 kernels themselves have not been run in this tree.

## Risks
1. Thin margin over the gate (see CLAIMED gain); the two cells' gain is the only change.
2. Prepare-time adoption uses a 0.97 timing threshold on the judge machine: a noisy prepare could reject a cell (it then simply stays at A's speed). The adoption decision is logged.
3. The pruned qkvbig build is a different source text than B's (fewer switch cases, new namespace hash). Same kernel template; not executed on an H200 yet.
4. Concurrent nvcc threads (mine + A's) on a small-CPU judge could stretch prepare; bounded by the estimate above.
5. Async kernels (mbarrier, cluster, st.async, TMA): needs the 2,000-replay soak before a submit (gate); the two judge runs of B only prove speed + basic correctness.
6. `state["hq"]` holds closures over v18 plans; kernel_fn state is shared like A's (no `fork_state` in A, none in this block).
7. A's 11 kernels are untouched; the per-thread CUDA-context bind is applied before the hybrid call (`_ctx_bind`), because the qkvbig launch encodes a TMA map on the host.

---
## v2 (cand_hyb2.py): no encoded code (organizer manual-review requirement, Yannic 2026-11-02)
`cand_hyb2.py` md5 **`c3e90b88cc2093a624c62ad3012c1f27`** (726,549 bytes), generated by `gen_hyb2.py` (cand_hyb.py / gen_hyb.py are untouched, md5 `94b4ef62...`). Same routing, same appended block logic; only how the v18 text is carried changed:
- No zlib / base64 / exec / eval in any added code. The v18 statements are plain source in a marked section (`BEGIN v18 extract` ... `END v18 extract`), with the full Nathen Fernandes MIT notice, the repo (NathenFernandes/muse-bf16-proj, branch solution), the commit `86aff75e6aca72511bf9b41b6dc190bf1e763373`, the file (`submission.py`) and "EXTRACTED VERBATIM" right above it.
- 31 top-level statements, in v18's order, byte-identical, with one mechanical difference: v18 stores its two big CUDA sources (`tt_v10_m32x__Q_CUDA`, `tt_v14_qkv_QKVBIG_CUDA`) as `_zsrc("<zlib+base64>")`; these two are now written out as the decoded text in raw triple-quoted strings (the generator asserts the literal equals the decoded value). The decoder helper `_zsrc` is dropped (so 31, not 32, statements). Because these are now ordinary module-level names the section starts with `import hashlib`, `import torch`, `from torch.utils.cpp_extension import load_inline` (the extracted text uses those bare names; the base file defines none of them at module level, checked by AST).
- sha256 of the section text is a plain comment above the section (`bdd281d0...b432`); the same text is in `v18_qkv_extract_plain.py`.
- The appended block calls the extracted functions directly (`_hq_ns()` is gone). Config pruning is now one visible line, `tt_v14_qkv_EXPERIMENT_CONFIGS = tt_v14_qkv_EXPERIMENT_CONFIGS[:1]`, marked "NotPellew change (not v18 text)", outside the verbatim section. The H200 / `ENABLED_ROUTES == {128: 0}` arm check is in `prepare`.
- Diff vs A: 1,614 lines added, 0 removed or changed.
- Re-run (MemAvailable 16-19 GiB, `OKC_SKIP_STALE_LOCK_CLEANUP=1`, `MAX_JOBS=1`, one job at a time, `dev/gpurun`): `py_compile` + `ast.parse` OK; `test_hq_logic2.py` PASS (same results as v1); compile-only preflight `pf_hyb2.py` (log `preflight_hyb2.log`, json `cand_hyb2.preflight.json`): 3 TUs compile, identical kernels, registers and instruction counts to v1 (92 / 93 / 90 regs, 0 spills, `qb_` namespace hash `e12dcf82a592343f` unchanged, which also shows the plain CUDA text equals the decoded one). Verdict FAIL is only the known TASK.md-location artifact.
- Prepare-time estimate, gain and risks are unchanged from above (the exec of the extract, under 1 s, is gone).
