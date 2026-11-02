# BLOCKED — second submit review (Kimi)

Review completed 2026-11-02 13:49 UTC (`date -u`). Scope: full submit-grade review, independent of the Opus builder and Sol's check-only review.

Target verified at review start and again before this report:
`cand_hard3_pf.py` MD5 `65c461b3e9946a845ab79a3afce69fc8`, SHA-256 `8e25bdecbed75f6a67520ca2377bc536f49609d64a33544c15361656739e26f8`.
Base `cand_vj_hard3.py` MD5 `8c222e4322b21dd8276caeada0aea432`; intermediate `cand_hard3_p.py` MD5 `3c4fdc5ad30fb83d3f01d82902059f77`.

**Verdict: BLOCKED.** The hard3_p/hard3_pf rounding edits themselves are clean, value-preserving, and limited to the declared scope. The file is nevertheless not submit-clean because it inherits a valid-input flat-scheduler bug that silently omits keys and new-cache writes on accepted large-batch shapes. A 16/16 judge pass does not cover that bug.

## Blocker

### B1 — the native flat path silently truncates its segment list and skips required work

`MAXSEG` is 64 (`cand_hard3_pf.py:775`). Full layers with more than one request select the flat path (`5266-5272`), while `_supported` accepts batches through 512 (`5400-5404`). Every flat segment-list construction silently stops at 64 entries rather than draining the remaining keys or rejecting the launch:

- generic B>32 FPART construction: `4530-4536`;
- warp-ballot FPART construction: `4561-4567`;
- generic construction: `4750-4760` (the dynamic-list variant has the same cap at `4823-4829`).

The omitted range receives no `segment()` execution. That skips attention over its keys and can also skip that request's new K/V cache writes, which occur only inside segment execution at `2763-2768`. This violates TASK.md's “Every key” requirement (`TASK.md:99`) and returns silently wrong output/cache state on a path the submission explicitly accepts.

**MEASURED in this review:** I reproduced the target's prefix-sum, virtual-SEGK mapping, 264-CTA partition and capped list construction in memory, without modifying files:

- B128/q1, 64 requests of length 131072 followed by 64 of length 16: expected 8,389,760 keys, represented 8,389,743. Request 127 loses all 17 keys; one CTA truncates its list.
- B256/q8, 128 long then 128 short requests at the same lengths: expected 16,781,312 keys, represented 16,780,376. Requests 217–255 lose 936 keys in total.
- B32/q1 and B32/q8 controls: complete coverage, zero loss.

This independently reproduces the earlier owner finding in `dev/research/problem_owners_2026-10-31/attention/review_20261031_v1/REVIEW.md:39-73`. The bug is inherited from hard3, not introduced by PF, but inheritance does not make a public submission correct.

**Fix:** before submission, either make flat scheduling complete for every accepted shape or conservatively restrict the native fast path to `batch <= 64` so larger batches take the correct `_fallback` (`5464-5467`). The latter is a shape-only guard, needs no input-value host synchronization, and leaves all scored/test shapes unchanged; it is a correctness fix, not a performance claim. A complete bounded-iteration scheduler is also acceptable. Add the B128/q1 and B256/q8 coverage witnesses plus the normal 16 tests and 12 scored shapes. The corrected file needs a new hash, fresh reviews, a judge check, and the required soak.

## New BF16/PF delta — no additional blocker found

- **Exact diff scope, MEASURED:** applying `make_hard3_p.py`'s 14 replacements to the verified hard3 text reproduced `cand_hard3_p.py` byte-for-byte. Applying `make_hard3_pf.py`'s 12 replacements to that result reproduced the target byte-for-byte. Both ASTs parse. There are five native `p.out` stores and zero remaining native `pr8()` call sites after its definition. No plan, split, launch, async-copy, barrier, split-K, merge, workspace, import, or routing edits appear outside the declared header, BF16/conversion, fallback, guard, and extension-name changes.
- **PF1 paired BF16 rounding:** `qk_bf16_rn2` (`996-1000`) uses `__floats2bfloat162_rn(a,b)` followed by `__bfloat1622float2`. CUDA 13.4's header implements the first as `cvt.rn.bf16x2.f32 %0, %2, %1`, and the second returns low/high halves as `float2(lo,hi)` (`/usr/local/cuda-13.4/include/cuda_bf16.hpp:551-560,614-620`). Thus `a` maps to `.x` and `b` to `.y`, with independent RN-even conversion in each lane. The builder's exhaustive test records zero mismatches over all 2^32 FP32 bit patterns for pair-versus-scalar conversion (`local_exact/exact_test.cu:37-52`, `exact_test.out:1`). Partner independence makes exhaustive per-element coverage sufficient; all 2^64 pairs are unnecessary.
- **PF2 no-RoPE skip:** the no-RoPE path in hard3_p is exactly `R(R(x*r))`, where `R` is FP32→BF16 RN→FP32. The paired PF path computes the same first rounding and skips only the second. All finite BF16-representable values are fixed points, signed zero is retained, and the canonical NaN produced by the conversion is stable. The recorded exhaustive idempotence test also covers every FP32 bit pattern (`exact_test.cu:51-52`, `exact_test.out:2`). When RoPE actually runs, F4 remains after the rotation in QP16 Q, generic Q, and new K (`2629-2639`, `2673-2683`, `2739-2749`). Dead K rows are never written, so skipping their second round has no observable effect.
- **PF3 FP8 packing:** `e4m3x4f` uses two `cvt.rn.satfinite.e4m3x2.f32` operations with x0 in the low byte (`1300-1316`). CUDA's scalar `__nv_cvt_float_to_fp8` itself issues the same conversion with a zero partner and takes the low byte (`/usr/local/cuda-13.4/include/cuda_fp8.hpp:245-260`). The target preserves the original four-byte order at `2755-2767`. Recorded exhaustive lane and composed-F5 tests report zero mismatches (`exact_test.out:3-4`).
- **PF4 output rounding:** all five attention-output finalizers round the completed, normalized, V-descaled O to BF16 before the square sum and norm/gate (`1720-1742`, `1884-1904`, `4124-4146`, `4186-4206`, `4308-4330`). The multiplications, ascending-element square-sum order, shuffle reductions, sigmoid, and final BF16 store are unchanged. There is no extra rounding between the fused norm and gate.
- **SGLang boundaries:** native Q/K follow norm→BF16→optional RoPE→BF16; K/V scale results are BF16 before E4M3; O is BF16 before rmsnorm/gate. Q's 5.473 factor remains in the softmax scale, matching `baseline.py:111-130`. The fallback implements the same order at `5428-5454`, including its BF16 attention tensor before `_rms`; moving `qk_scale_factor` into its softmax scale repairs the old fallback to match the baseline. Repeated no-RoPE/unit-scale rounds there are idempotent.
- **Precision and rules:** Q is BF16 followed by E4M3 on q_len 8, or the inherited finer f16 path on q_len 1; QK accumulators remain FP32. The active exponent path is unchanged. The guard at `986-989` rejects the diagnostic lower-precision/probe and legacy configurations. No new data-derived caching, timing-dependent routing, harness access, process/network use, or host synchronization was added. Shape/config-keyed plans and constant caches are inherited. Diagnostic globaltimer/clock code is compiled off by default.
- **License/attribution:** the Apache-2.0 text, vjeux source URL/commit, copyright attribution, and prominent NotPellew change notices are retained at `1-231`. I found no new borrowed code requiring separate attribution.
- **Prepare/total time:** there is no `prepare()` and no new prepare-time switch. The recorded device-only preflight compile took 13.3 s for 20 kernels with zero spills/stack (`receipts/preflight_hard3_pf_vs_hard3.txt:4-39`). Its overall `FAIL` is only the generic tool's inappropriate demand for `prepare` in the hard3 base, which this TASK does not require. The recorded judge check `4d5c419687454b6b` completed successfully, PASS 16/16, 2.574887x, CI [2.536264, 2.613510], so that run met the judge's total deadline. I did not independently measure full host-build wall time.

## Should-fix items

1. **Triage the recorded sanitizer failure instead of describing hard3 as sanitizer-clean.** hard3 job 0186 reported 6,080 synccheck errors at the inherited flat q8 role-split barrier (`attn_kernel<8,true,0>`, PC `+0x153a0`), while its 12/12 replay soak passed (`problems/attention_decode/rebase/NOTES.md:38-40`). The PF diff does not touch that barrier. Before a corrected submit, run the exact candidate under compute-sanitizer on the flat q8 case and either fix a real defect or document, with instruction-level evidence, why the report is a tool false positive. A judge pass and replay soak do not resolve a sanitizer report.
2. **Correct the evidence notes.** `NOTES.md:147-149` says the local end-to-end copies compile compute_80, while the actual script currently selects compute_89 (`local_exact/local_e2e.py:25-46`), as Sol also noted. The notes discuss SASS counts, but the raw `sass/` directory is absent. Correct the architecture description and retain/regenerate the disassembly if those counts are used as submit evidence. This is evidence hygiene, not a candidate-code defect.

## Residual risks

- **Exact-file replay qualification remains open.** Source review found the K2 page-index fence/refill order and the inherited acq_rel merge protocols unchanged and coherent for stream-ordered replay. In particular, the producer proxy fence precedes the producer barrier that permits page-index slot refill (`2173-2176`), and merge counter releases follow CTA barriers (`4015-4024`, `4063-4106`, `4160-4175`). However, hard3's old 12/12, 2,000-replay soak is not evidence for this MD5. The separate required 2,000-queued-replay-versus-synced soak of the exact corrected candidate must pass before submit.
- **Helper/runtime coverage is incomplete.** The exhaustive helper results are builder-recorded sm_120 measurements, not sm_90a execution. The local end-to-end copies cover q_len-1 non-WGMMA paths only; QP16 and q_len-8 WGMMA have no local p-versus-pf bitwise run. The actual H200 judge PASS is strong correctness evidence, but not a whole-kernel bit-identity proof. The source argument and exhaustive conversion tests are the basis for the bit-identity conclusion.
- **Shared-workspace serving contract:** `_WS` is keyed only by device (`5219-5229`). Sequential stream-ordered calls intentionally reuse and reset it; concurrent replay on independent streams would require isolation or explicit serialization in a serving integration. This is not a defect under the judge's single-stream execution model.
- **Performance evidence is only same-speed/noise-level.** The recorded 2.5749x check is consistent with the intended compliant same-speed replacement, not proof of a new improvement. No performance conclusion beyond the recorded judge draw is part of this verdict.

Review methods: read-only source/diff inspection; in-memory AST, hash, generator-reproduction, and scheduler-coverage checks; inspection of builder/judge receipts. No okc, git, box, installs, child agents, new GPU execution, or new compiler run was used.
