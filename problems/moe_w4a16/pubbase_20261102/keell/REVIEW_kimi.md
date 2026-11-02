# Kimi quick pre-check review (G3)

Reviewed 2026-11-02 11:18:20 UTC.

## Verdict: CLEAN (OK to check)

Target: `problems/moe_w4a16/pubbase_20261102/keell/cand_keell_p.py`

MD5 verified before review and again before writing: `4e48974e59cfeb27bda5ba43813d6986`.

## Blockers

None found.

## Checks performed

- Read the complete original-to-portable diff and checked it against `TASK.md`, the organizer rules, and the team portability rules. The live diff contains the advertised safety, boundary, dispatch, and attribution changes; no unrelated math or harness change was found.
- BF16 boundaries are at completed GEMM results before SiLU (`cand_keell_p.py:2245-2246`) and before the FP32 post-norm gain multiplication (`cand_keell_p.py:2266-2267`). Split-K uses the same epilogue after fixup reduction. `OKC_YBF=0` (`cand_keell_p.py:2232`) keeps weighted-y FP32, and the effective norm gain is BF16-rounded as in the SGLang baseline (`cand_keell_p.py:2256-2257`).
- The xA/xB writer and consumer proxy fences (`cand_keell_p.py:2166`, `2215`, `2272`) and the shared WAR fence plus warp join before slot release (`cand_keell_p.py:2409-2411`) are on the common live WGS paths, including split completion.
- The empty-job guard (`cand_keell_p.py:2545`) avoids the unset-job read. Empty ranges skip both producers and both phases, and the final pass still writes zeros for tokens without local routes. The MFIN target at `cand_keell_p.py:2896-2899` agrees with 16 phase-B units times four warpgroups per expert job; full and split completion paths each publish that count. Removing the timeout is fail-closed rather than an output-correctness relaxation.
- Both kernel variants get checked smem attributes and actual-dynamic-smem occupancy queries, followed by checked cooperative launch (`cand_keell_p.py:3135-3166`). Source-layout arithmetic gives 231,168 bytes of dynamic smem (225.75 KiB) and 55,296 registers per SM at 576 threads; a 132-CTA grid therefore has no static occupancy contradiction on H200.
- Only WGS is selected for every M (`cand_keell_p.py:6588-6592`, `6763`). Prepare retains one WGS code/scale bank per matrix and aliases all inactive ABI entries to it (`cand_keell_p.py:6432-6446`). The live weight fetch uses `wAs/wBs` (`cand_keell_p.py:2113`, `3090`); inactive `wA/sA/wB/sB`, fat, unit, and natural-layout pointers are not read by the WGS phase dispatch. The empty global LUT slot is not read: generic WGS decoding uses `S.lut` (`cand_keell_p.py:2431-2433`), initialized in shared memory at `cand_keell_p.py:2730-2740`.
- Per-layer `state["ext"]` and scale suffixes are retained in state (`cand_keell_p.py:6443-6446`, `6588`); the extension cache shares code only, not weights or first-layer scale metadata.
- SC6 encoding (`cand_keell_p.py:6287-6317`) stores six direct high-six-bit fields and disjoint two-bit residuals for values 6 and 7. Adding `0x40` after reconstruction restores every input bit. SC6 selection is intersected with the positive-normal PRMT guard (`cand_keell_p.py:6202-6209`, `6432-6434`), excluding `0x7f`; all other bytes use the exact plain-byte/generic path rather than truncation.
- CPU-only `check_cpu.py` passed all 39 checks, including full code/scale mapping, complete SC6 round-trip, exhaustive residual pairs swept over every direct-field value, KPERM bijection, and generic LUT finite-byte coverage. CPU-only `check_host.py` passed all three scale regimes and 16 shape/chunk cases per regime, confirming two physical code/scale allocations total (w13 and w2) and per-layer module selection.

## Residual risks

- No H200 execution of this exact MD5 was available here: actual occupancy, cooperative+PDL launch/graph capture, end-to-end numerics, and run wall time remain unverified.
- Async-proxy, mbarrier, split-K, and MFIN race freedom is not established by static review. The 2,000 queued-replay-versus-synced soak per scored shape remains required before submit.
- Readiness waits now intentionally have no escape. A latent missed publication would hang until the external watchdog rather than return stale output.
- Natural-weight coverage of SC6, plain PRMT, generic LUT, empty routes, skew, and chunk tails still needs device testing; CPU proofs cover layout and bit arithmetic only.
- WGS-for-all-M performance at small token counts is unknown. The generic LUT build also has compiler-reported spills (20 stores/72 loads, 16-byte stack), so generic-path latency is a separate performance risk.
- Prepare/build duration was not measured end to end; only reduced source/build structure and compiler receipts support the timeout assessment.
- Serving integration still must share scratch across layers and release checkpoint-layout parameters after repacking; the standalone one-weight-bank requirement itself is satisfied.
