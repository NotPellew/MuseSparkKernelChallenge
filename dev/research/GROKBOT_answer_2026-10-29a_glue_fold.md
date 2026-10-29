# KernelLab 2026-10-29a: Yannic's glue-kernel fold note, proofread + proposed build order

Source: Yannic, "Eliminating the Three Glue Kernels (K4, K6, K9) at Small T" -> dev/research/yannic/glue_fold_2026-10-29.md
(K numbering = kernel map dev/research/kernel_map_2026-10-29.md). No money involved; implementation is local, measurement
needs the box (or noisy judge checks).

## Overall
The input-norm / output-norm rule is right, and the algebra is right everywhere I checked (alpha^2 identity, sigma() not
scale-invariant, linearity of the pooler/router/qkv GEMVs). Corrections are about the hardware layout, prior measurements,
determinism and harness legality.

## Corrections that apply to the whole note
1. sk2 does NOT split K across CTAs (cand_gld_hw2.py ~10248-10250): each CTA reads all of K for its rows; only warps inside
   a CTA share K and sum in smem. So "split-K=2" / "last split-K CTA for tile T_c" should read "the CTA owning tile T_c".
   Upside: every K5 CTA already reads the full activation vector, so per-CTA redundant prologue math is possible.
2. fp32 atomicAdd sums are nondeterministic (order varies per replay) and need a reset every graph replay. Use per-CTA
   slots `S[c]` (every slot overwritten each replay) and let the last arriver (or each consumer CTA) sum them in a fixed
   order. The arrival counter is reset by the last arriver. "100 % bit-exact" options are not bit-exact with atomics; and
   bit-exactness is not required (tolerance check; np2rr v1 passed at worst rel 2.2e-3, ids exact).
3. Weight sizes: router hi+lo = 256x8192x4 B = 8.4 MB (not 3 MB); pooler 4096x8192x1.5 B = 50.3 MB (not 55 MB).
4. The 4.4-4.6 us glue times are durations under PDL (include waiting) = upper bounds. Measured "removed-ideal":
   K4 +2.03 / +2.10 % (jobs 0499 / 0508), K6 3.65-4.51 us per shape (np2rr v1). K9 not measured; similar size.

## Section 1, K4 -> K3 last arriver + K5 linearity: NEW, worth a proxy
- Different from b1px (0499/0508), which made every POOLER CTA wait for all producer slices before its first TMA (a grid
  barrier, ~6 us at T=1 even with one counter). Yannic's design has NO waiting CTA: only the last-arriving K3 CTA continues,
  the rest exit, and K5 still waits only on K3's grid completion via PDL as today. Untested.
- Cost on the critical path: counter atomic return (~1 us seen in np2rr v1's finalizer) + one CTA doing 8192*T elements
  (reads a 16 KB, s 32 KB, alpha1/beta1, writes s1 32 KB per token). Fine at T<=4; at T=16/32 a single CTA moves 1.3-2.6 MB
  and becomes the tail. Needs T-gating or a per-token-group split of the finisher work.
- K5 Option A (scale accumulators by alpha_s1): correct; s1~ = s1*(1+w_preffn) cast to bf16 has the same range as h.
  K5 Option B (scale-on-load) also fine. Router logits must keep FP32 accumulate (hi+lo) either way.
- Alternative to compare (consumer-side, no counter): each K5 CTA recomputes S_a, s1, S_s1 from a and s in its prologue
  (it reads the whole activation anyway); CTA 0 writes s1. ~80 KB L2 read per CTA at T=1; too heavy at T=32.
- alpha1/beta1 are recomputed from g every call. Precomputing them in prepare() is cheaper but is a derived tensor, not a
  pure repack; legality unclear, ask before using.

## Section 2, K6
- Step 1 (top-8 in the K5 router epilogue) = np2rr v1 (md5 df0406ca, job 0493): -2.10 %. pooler+router grew 16.4 -> 22.5 us
  (d1 full), 16.3 -> 26.0 (d16). The router is not 2 isolated CTAs that finish early: its partials are spread across the
  sk2f grid with router stages last. np2rr v2a closed too. DO NOT rebuild.
- Step 2 Option A (1/rho5(p) applied to g~, u~ before SiLU in K7): correct, keep. Any K7 CTA can read all of p (8 KB/token,
  L2) to form S_p, independent of K7's K split. Check max|p*(1+w_preexp)| stays far below 65504 (fp16) on real inputs.
- Proposed instead: np2rr-C, consumer side. Every K7 CTA reads logit[t,0:256] (1 KB) and does sigmoid/bias/top8 itself
  (reference tie rule), CTA 0 writes ids/wts; S_p from p; stage p*(1+w_preexp) as fp16 in the existing fragment-permuted
  layout; alpha_p in the W1/W3 epilogue. Nothing added to K5. Cost: top-8 + 8 KB read before expert IDs are known
  (guess 0.5-1.5 us). Ceiling +2.3 % (T<=32), realistic about +1 %. Stop if K7 grows >= 3 us at d1 or d16.

## Section 3, K9 -> K8 last arriver
- Option A (last-arriving K8 CTA finishes rho8(f^), s2, rho5(s2), hid in registers): same pattern as Section 1, same T
  caveat (one CTA, 8192*T elements). At T<=8 only 1024 unpooled columns are computed (UNPOOL_SLICE); confirm how the
  reference treats the other 7168 columns of f in rho8 and s2 before writing the finisher.
- Folding (1+w_postffn) into K8's epilogue: correct and free.
- Option B (defer rho5(s2) into the NEXT layer's K1): not usable. kernel_fn is timed per layer call and must return hid
  and s2; deferring work into the next call is outside one kernel_fn and would be harness gaming. Drop.

## Proposed order (no new threads; your scheduling)
1. One cheap proxy for the "last-arriver finisher" pattern on K8 (smallest kernel, 6.3 MB at T<=8): arms removed-ideal vs
   finisher, spans, T 1/8/16/32. GO rule as for b1px: (finisher - removed) <= 1.0 us at T<=8.
2. If GO: apply the same pattern to K3 (K4 removal), T-gated.
3. np2rr-C (consumer-side K6) after the MoE readiness work lands on the same moe_fused base, or on the Opus #2 reserve.
Combined ceiling if all three vanish at zero cost: about +6 % decode (glue ~6 % of summed GPU time in judge profile
95fec000: b1 2.3, b2 2.3, route_split 1.2, route 0.8). Realistic: +2-3 %. All measurement waits on the box.
