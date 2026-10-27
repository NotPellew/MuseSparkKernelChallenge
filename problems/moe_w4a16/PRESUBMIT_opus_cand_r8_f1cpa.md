# Pre-submit review: cand_r8_f1cpa.py (check 22f682fdee9147f0, still queued; lab A a4e2cc35372e4944 = 1.642x)

- **Reviewer:** Opus pre-submit agent, 2026-10-24, 07:36-07:55 UTC.
- **Board file:** cand_tune3_frozen_bf16nw.py (296cb7621caf47f3, 1.578x). Hash MATCH, recomputed.
- **Budget:** no okc check or submit spent; only read-only `okc status` was used.
- **Files:** the candidate was not edited. Scratch files are in /tmp/presub_r8/: logs, sassan.py (CFG-based PDL check), fallback.py, cov16.py, san_small.py.

## Verdict: CLEAN, no blocker or major
- **Submit if check B returns:**
  - passed 5/5;
  - at least the agreed threshold (1.62);
  - `[prepare] fused path ok` in log_tail.
- **What is clean:**
  - The K3 PDL fix holds: every y load sits after ACQBULK as LDG.E.128.STRONG.GPU.
  - No predecessor output is read before the wait in K2 or K3, and K1 is launched without PDL.
  - Rules: BF16 post_norm_w is kept as BF16, nothing is timed or tuned in prepare, no host syncs, allocations depend on shape only.
- **Findings:** 4 minor, all for the next freeze. None needs a new check by itself.

## Hash proof
- `python3 dev/okc_hash.py 22f682fdee9147f0 problems/moe_w4a16/cand_r8_f1cpa.py` prints **MATCH** (status=queued; content_hash ae74cef953e8...).
  - The server records the content_hash when the job is created, so the file is byte-identical to what B will run.
  - File sha256: bb13fcc661be5ded...4d44a7.
  - File mtime: 05:03:31 UTC. Job created_at: 06:10:26 UTC.
  - Re-checked at 07:51 UTC: still queued, still MATCH.
- Lab A's hash matches cand_r8a_lab.py.

## Does A's 1.642x measure B? Yes
- Identical between A and B:
  - CUDA_SRC;
  - `_fused`;
  - `kernel_fn`.
- A overrides `FEATURES` to all-0 (line 2205) and `DEFAULTS[128/256]` to the CPA entry (2232-2233). Both equal B's values.
- The judge's `[regs]` line in A's log matches local nvcc 13.4 sm_90 on all 10 B variants. Examples: 80r, 128r and 125r; STACK 16 for CPA and sfgen. That is strong evidence that the judge's ptxas equals local 13.4.
- Local sm_90 and sm_90a give identical SASS for all 12 kernels.
- The local `load_inline` sm_90 build gives the same SASS as a standalone nvcc build.

## PDL verification (the main focus)
**Method.** /tmp/presub_r8/sassan.py builds the CFG from the sm_90 SASS (BRA/EXIT). It removes only the `@!P BRA` that skips ACQBULK (the `if (a.pdl)` branch, i.e. the PDL path is taken). It then lists every memory instruction reachable from the entry without passing ACQBULK.

| kernel | launched | memory ops reachable before ACQBULK | predecessor-output loads before wait |
|---|---|---|---|
| K3 moe_combine<true> | PDL on K2 | 16x LDG.E.CONSTANT (ids, topw). The nw uint4 load was moved after the wait. | **0**. All 16 y loads are LDG.E.128.STRONG.GPU after ACQBULK at 0x12a0. |
| K2, all 5 variants (incl. CPA k2r2n2s2m2) | PDL on K1 | 5x LDG.E.CONSTANT (ids), ATOMS.OR (smem routing), weight LDG.E.NA.128 (0-2) or 20x LDGSTS + 4x LDGDEPBAR (CPA) | **0**. The first inter (`ld.global.nc`) load is 76-154 instructions after ACQBULK, behind the `decode_task` binary-search loop. |
| K1, all 6 variants | **not** PDL (`_gemm1(..., False)`), so a.pdl=0 | same pattern | n/a: K1 waits for full stream order. Its x loads are also after ACQBULK. |

- No global store is reachable before the wait in any kernel.
- r8/sass_dep.py on the build: K3 hoisted y loads = 0.
- **Root cause, confirmed: ptxas does the hoisting.**
  - I recompiled r6_c3t's K3. Its PTX has all 16 `ld.global.nc.v4.f32` y loads after `griddepcontrol.wait`.
  - Its SASS still has `@!P0 LDG.E.128.CONSTANT R24,[R82.64+0x10]` at 0x12e0, above ACQBULK at 0x1300.
  - So `asm volatile` cannot protect a `.nc` load: ptxas treats LDG.CONSTANT as movable across ACQBULK.
  - In r8, ptxas also sinks `.nc` weight loads below ACQBULK. The PTX has 5-10 weight loads before the wait; the SASS has 0-2.
- The `.cg` / STRONG.GPU loads used in r8's K3 are not moved. That is the right fix.
- Perf note, not an issue: for the register-ring variants, the "issue W loads before the wait" overlap with K1's tail mostly does not happen. d1 variants keep 0 of 5 loads before the wait; d2 variants keep 2 of 10. The CPA variants do keep all 20 LDGSTS before the wait.

## Other focus items
- **cp.async ring (bs128/256, `k2r2n2s2m2`, DSS=2 unrolled), read line by line.**
  - Exactly DSS commit groups go in flight in phase_start.
  - `wait_group<DSS-1>` targets the oldest group. The slot is `i` and NSS=8 is even, so the slot parity stays consistent across tasks.
  - Every issue or empty commit keeps "DSS-1 newer groups" true.
  - The code smem offsets equal the issue offsets: `j*512 + lane*16`.
  - The scale uint4 `g*2+(tig>>1)` = `lane>>1` is written by another lane. The ordering is made safe by `wait_group` followed by `__syncwarp`. A second `__syncwarp` sits before the refill.
  - The ring offset in the device code equals host `smem_bytes`, 16-byte aligned. Per-warp regions do not overlap.
  - No group is pending at exit; the trailing groups are empty.
  - racecheck reports 0 hazards (see the tests below).
- **K3 duplicate-expert handling.**
  - All gate weights of a repeated local expert go to its first slot. That is the slot `build_routing` writes y for (`__ffs`, lowest slot).
  - Later slots get `lid=0` and are never read.
  - This equals reference.py, whose `index_add_` adds `g1*norm(y) + g2*norm(y)`.
  - The dup probes pass (/tmp/moe_dup0.py; review_check dup).
- **BF16 post_norm_w.**
  - `state["norm_w"] = post_norm_w.to(bfloat16)`. K3 loads 8 BF16 values per thread and forms `1.f + w` in FP32. `combine()` TORCH_CHECKs bf16.
  - Every `.float()` site was checked:
    - `w13_gs`/`w2_gs` are FP32 inputs, ×256 (exact);
    - `_sgl_prepare` (fallback only) builds a BF16 (1+w), as baseline.py does;
    - `_torch_path` and `_ref_out` are runtime fallback and self-test only.
  - **No FP32 copy of a BF16 weight in prepare.**
- **Per-bucket self-test fallback: not in this file.** NOTES 06:55 confirms it was added to driver_r8 after this freeze. This file's fallbacks are:
  - (a) any self-test failure drops the whole fused path to SGLang Marlin (else torch). Tested with the bucket-128 output poisoned: `[prepare] fused path unavailable (RuntimeError): self-test failed bs=128 skewed: rel err 5.0e-01`, then the fallback ran. Locally that is torch, since sglang is not installed. kernel_fn was correct at bs 1/4/16/128. This path is visible but costs the whole problem (~1.00x).
  - (b) a graph-capture failure in one bucket sends only that bucket to fallback3. Tested with an injected failure in bucket 16: one log line, the other buckets unchanged, eager and graph results correct.
  - So check B's log_tail must show `fused path ok`, which the submit criteria already require.

## Rules / integrity lens (whole file read; diffed against bf16nw)
- **Imports:**
  - torch, `nvfp4.dequantize` (the judge's helper), load_inline, tempfile and the standard library;
  - sglang only inside the fallback;
  - no reference import, subprocess, socket or frame access.
- **Frozen:** TUNE=False. `_tune`, `_graph_time*` and the sweep tables were stripped. `time.time()` only stamps log lines. `_validate_table` captures and replays graphs and compares them to eager; nothing is timed.
- **kernel_fn:**
  - It branches on mode, config and shape only.
  - It has no syncs.
  - It allocates `torch.empty` by bs only.
  - Occupancy is precomputed in prepare for bs 1-1024, so kernel_fn makes no host CUDA queries.
  - It caches nothing derived from data.
- **Precision is at least SGLang's:**
  - NVFP4 is dequantized exactly to bf16 in-kernel;
  - accumulation is fp32;
  - SwiGLU is fp32;
  - inter is bf16, as in SGLang;
  - y is fp32 (SGLang: bf16);
  - the norm and the weighted sum are fp32.
- Every local pair runs over the full K. Tokens with no local expert get zeros.

## Local tests (RTX 5070 Ti sm_120, all via dev/gpurun)
| probe | result |
|---|---|
| harness_local.py --shapes all --seeds 3 | 69/69 PASS (rel err ~2.5e-3) |
| dev_graphcheck.py --shapes all --seeds 3 | 69/69 PASS |
| /tmp/moe_dup0.py (duplicate experts) | ALL OK |
| /tmp/moe_review/review_check.py: extreme, determinism, chunk (1025-2049), sfgen, stream, dup | 97/97 PASS |
| /tmp/moe_review2/review2.py: bucket boundaries, fallback3 everywhere, injected capture failure, int64 and non-contiguous inputs, lcount 16, interleaved graphs, torch mode | 98/98 PASS |
| NaN-poisoned `torch.empty`, eager / graph | 44/44 / 27/27 PASS |
| review_scales.py (zero, subnormal and negative E4M3 scales, wide scales) | 14/14 PASS |
| compute-sanitizer memcheck, synccheck, initcheck (full prepare + bs 1/4/16/33/128/257) | 0 errors each |
| compute-sanitizer racecheck / synccheck / memcheck, `kns=moe` (bs 1-257 incl. CPA at 128-skewed/256/257, sfgen, fallback3, graph replay) | 0 hazards / 0 errors / 0 errors |
| fallback.py A (self-test poisoned) / B (capture failure in bucket 16) | correct and logged / correct and logged |

- The first unfiltered racecheck run was killed by the 8 GB cap (OOM). The `kns=moe` rerun above covers the same kernels.
- **Local coverage limit:** sm_120 allows 99 KB of opt-in smem. The CPA variant needs 99-121 KB at bs 300-1024, so locally bs ≥ 384 runs fallback3 instead of CPA (fallback.py C). On H200 (227 KB) CPA runs up to bs 1024. CPA at bs 300-1024 is therefore tested only by its design, which is not size-dependent, and by bs 257 on H200 in A.

## Findings (all minor)

### m1. K2 reads K1's `inter` through `ld.global.nc`, which ptxas can hoist above ACQBULK. Latent only; the current SASS is safe.
- **Verified:** the mechanism (r6 PTX vs SASS above) and the current safety (CFG check).
- **Where:** `phase_loop` and `task_body` use `ldg_xx<XCG=false>`, instantiated with `false` at moe_gemm :925. This is the same instruction class as the old K3 bug.
- **Why it is safe today:** the first inter load sits 76-154 SASS instructions after the wait, behind a data-dependent loop (`decode_task`).
- **Exposure:** a different ptxas, or a code change that makes the first x address loop-free, could reintroduce the K3 failure mode in K2. The board file has the same construct.
- **Fix, next freeze:**
  - make the prologue x loads in `phase_loop` `.cg` for `!GATED` (`ldg_xx<!GATED>` on the `xc` preload), or the whole K2 x stream, after timing it on H200;
  - extend sass_dep.py to K2: no non-NA LDG.E.128.CONSTANT reachable before ACQBULK.

### m2. prepare's self-test never runs bucket 16. Verified by reproduction.
- **The gap:** the test sizes 1/5/40/128/257 map to buckets 1/8/32/128/256. K1 `k2r1n1d2m2` is used only by bucket 16.
- **Reproduction:** with that choice's output poisoned, prepare prints `fused path ok` and kernel_fn returns rel err 0.5 at bs 12/16/22 (cov16.py).
- **Impact today:** none. A's judge run passed every bs16 timed call with this kernel, and the judge checks every call, so a defect would fail the run rather than pass silently.
- **Fix:** add `(16, "normal")` to the self-test tuple, together with the per-bucket fallback already in driver_r8.

### m3. The bucket-256 CPA config halves its occupancy on H200 at bs ≥ 841 and in every 1024-token chunk. Perf impact not measured.
- **Occupancy:** host `smem_bytes` gives 115,712 B at bs 840 and 115,744 B at bs 841. That leaves 1 CTA/SM on 228 KB, against `c=2` in the table, for both K1 and K2.
- **Comparison:** the board file's bucket-256 K2 (`k2r2n2d1`, 47 KB at 1024) stays at 2 CTA/SM.
- **Concern:** reviewers rerun nearby shapes (300-1024 → bucket 256), so bs 900-1024 and >1024 could be slower than the board file.
- **Fix:** time bs 512/768/1024/2048 on H200 (lab or rental). If it is slow, add a shape-only switch for bs > 840 to the old register-ring entry.

### m4. Dead FP32-norm code is still in the file. Cosmetic, verified unreachable.
- **What:** host `mega()` (`a.nw = nw.data_ptr<float>()`), `moe_mega` and the `SSQ` epilogue (`__ldg(a.nw + row)` as fp32).
- **Why unreachable:** `MVARIANTS = []`, the host table has a nullptr placeholder, and `_fused` never calls `ext.mega`.
- **Status:** not a rule violation, since prepare stores no FP32 copy. A human reviewer may still flag the code (the same note as REVIEW_KIMI and the decode_layer review).
- **Fix:** delete it at the next freeze, along with the compiled-out PF/EVF/W2PF/XPF/FUSE source.
