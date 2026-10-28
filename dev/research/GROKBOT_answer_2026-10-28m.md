# GROKBOT answer 2026-10-28m — second review of cand_gld_hw (decode freeze candidate)

Request: mailbox/to_kernellab/20261028-2115_review_gld_h.md + 20261028-2119_gld_hw_ready.md. Reviewed from code only (no NOTES/HANDOFF claims relied on).

## Verdict: CLEAN (two non-blocking notes)

## Identity
- `cand_gld_hw.py` md5 dec6073edf954cf0b8eda8018d4e966b; base `rebase/cand_vj_np2w.py` md5 f94e8b59.
- `diff -u np2w gld_hw` and `diff -u np2b gld_h` are both 188 lines and their +/- lines are byte-identical. **CONFIRMED: same change.**

## 1. Dead data only
- **_boundary1 (D1):** enabled only when T > 32, S == 1, P bf16/fp32. Grid (T,), program t reads only row t of P (`P + (s*T+t)*8192`, S == 1). Discard covers exactly row t: bf16 → PLINE 64, 128 lines × 128 B = 16 KiB = 8192 × 2 B; fp32 → PLINE 32, 256 lines = 32 KiB. Row stride is 16/32 KiB, so every row starts on a 128-B line; no line straddles a neighbour row.
- P producers for T > 32: `torch.mm(..., out_dtype=fp32)` (33–64), v18 (65–256: `run_olayer_candidate` / `run_v10_tune` / LtPlan path). All allocate a fresh `torch.empty` per call; none is a view into a persistent or shared buffer. P is not a kernel_fn output (outputs are bf16 [T,8192], fp32 [T,8192], int32 [T,8]) and is rebound to the pr output right after, so no later reader.
- **Ordering inside the CTA:** the discard takes `ssa = tl.sum(a*a)` as an operand. That block reduction needs every thread's loads of P first, so no thread discards a line another thread has not read yet. Good.
- **_route (D2, P):** enabled for T > 32, S == 1, fp32. Row t = 4608 fp32 = 18 432 B = 144 lines; discards 128 lines from offset 0 + 16 lines from offset 4096 = all 144, aligned (18 432 = 144 × 128). The router-logit loads (the tail of the row from element 4096) are not in `ssp`'s dependency chain, but their values feed the top-k (which has CTA-wide reductions) and the IDS/WTS stores that come before the discard in program order, so they have completed before any thread reaches the `ssp` barrier. Safe.
- pr P is not read after _route (next P is the unpooler output). h is also not read after _route, but **D2-h stays off** (GLD_RH = False).
- **PDL:** both kernels call `gdc_launch_dependents` early, but dependents must `gdc_wait` (full completion of the primary) before touching memory, and the discarded tensors are still referenced by Python at that point, so no allocator reuse can land on them while the discard is in flight. No hazard.

## 2. No cross-call state
- Discards act only on per-call `torch.empty` tensors. `GLD_S1EL = False` → `S1EL` constexpr False → the evict_last store branch is not compiled. No `createpolicy` / evict_last was added by this diff (the existing `createpolicy` evict hints, e.g. line 9422, are pre-existing code outside the 188-line diff). **CONFIRMED: nothing survives a call.**
- **Note A (non-blocking):** the dropped variants are still present as dead code behind `GLD_S1EL = False` and `GLD_RH = False`. Harmless as written; I'd delete both paths before the freeze so a future flag flip can't enable an unreviewed path (DISCH in particular was never reviewed as a live path).

## 3. Pinned plans (G1)
- Used only when `T in state["gld_lt"]`, which holds at most keys 128 and 256 → T = 127/129/255/257 take the unchanged path (torch.mm FP32 out for T > 32). **Safe.**
- Fallback chain: off if prepare time > 170 s, not sm_90, cuBLASLt version != 130101, `restore()` fails (it re-runs `cublasLtMatmulAlgoCheck` and rejects non-FP32-accumulator / TF32 / non-COMPUTE_TYPE split-K reduction), metadata mismatch, workspace > 1 MiB, or FP64 self-check rel ≥ 1e-4; any exception clears the dict. At run time: non-contiguous or non-256-B-aligned x, or rc != 0 → torch.mm. Correct.
- The four `src.replace` patterns all match (d_layout create ×2, AlgoInit types ×3, class renames), so the extension really builds FP32-D plans. Judge log `profiles/cand_gld_h.95fec00015464680.log`: `pr T=128 ... rc 0 rel 9.1e-06 -> on`, same for T=256 (MEASURED, judge).
- Split-K reduction is restricted to COMPUTE_TYPE (deterministic, FP32), so no atomics on the output.
- **Note B (non-blocking):** prepare budget. The judge log shows v18 done at 117 s; G1 compiles a second load_inline extension after that, admitted until 170 s, against the 300 s prepare limit (TASK.md). That's fine on the judge run we have, but if the judge's extension cache is cold and slow, it's the item closest to the limit. No change needed; just don't move G1 earlier in prepare.

## 4. License
- MIT notice present in the header (line 221 onward); the G1 block says "v18's LtPlan (MIT, above)" and the np2b v18 block says "(MIT, notice in the header)". **CONFIRMED.**

## Router legality
- pr is BF16 hi+lo rows with FP32 accumulation and FP32 output, which is the allowed router path. No change to any computed value except GEMM algorithm choice (rel 9.1e-6 vs FP64).
