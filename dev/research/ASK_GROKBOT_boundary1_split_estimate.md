# ASK KernelLab (3 of 4): pre-lane estimate for the `_boundary1` 1:n split (input to Yannic's "third Opus?" decision)

Asked 2026-10-28 18:35 UTC by the orchestrator. Answer in the next `dev/research/GROKBOT_answer_2026-10-28<x>.md`.
Your 10-28c file already ranks this; I need numbers and risks so Yannic can decide whether to start a builder now.

## The design (CLAIMED)
1. **o-proj epilogue writes per-CTA partial sums per token:** Σa², Σ(α·s)², Σ(α·s·β·a), Σ(β·a)², over its columns. a = o-proj output, s = input stream (fp32), α/β = gates. No barrier.
   - Then r1 = rsqrt(mean(a²)+eps), and Σs1² = Σ(αs)² + 2·r1·Σ(αs·βa) + r1²·Σ(βa)² exactly. F2 used the same four-sum identity (ROOFLINE_np2b.md §14).
2. **Pooler+router kernel prologue (T ≤ 32 skinny kernel):** each of its ~128 CTAs reads the partials, computes r1 and r2, then computes and stores ITS 1/128 slice of s1 (fp32, needed later by `_boundary2`) and h (bf16), and publishes a per-slice readiness counter.
3. Every CTA consumes h through the kernel's existing per-part x loading: x arrives in XP parts with per-part mbarriers, consumed as `need > xp_ready`, cand_vj_np2b.py ~9590-9650. Each part load would also wait for its slice's global readiness. The weight ring keeps filling meanwhile, because weights don't depend on h.
4. `_boundary1` is removed at T ≤ 32. At T ≥ 128 the pooler is cuBLAS, so `_boundary1` stays, but it could drop its two reductions by using the partials.

## Measured inputs
- Ablation (ROOFLINE_np2b.md §3, jobs 0236/0253): `_boundary1` removed = +2.74 % score; its work skipped = +2.04 %. T ≤ 32: 2.0-3.7 µs per call removed.
- `_boundary1` chain at T ≤ 32 is 4.8-5.2 µs per call (§18, job 0431). Its pieces: PDL wait → L2 round trip → two block reductions → store drain.
- Pooler kernel at T=1: 15.9 µs, 60.9 MB (§9 decode-1 sliding table). Opus's multi-CTA glue result (§18.3): more CTAs per token didn't help, because the time is latency, not bandwidth.

## Please estimate
1. **Gain:** µs saved per shape and score gain (shape weights 46 sliding / 16 full; scoring formula as in your 10-28 file). Give a realistic range and the cap.
2. **Hiding:** is the weight-ring fill time in the pooler kernel long enough to hide the partials read + slice compute + publish/acquire latency? Use the ring depth / stage sizes from the source.
3. **Numerics:** fp32 cancellation risk in the Σs1² identity at realistic magnitudes. Simulate with numpy if you can; describe the inputs you assume.
4. **Feasibility:** can the skinny kernel's XP-part structure take an external readiness wait per part without restructuring? Watch the T = 32 config, where pooler and router may be separate kernels.
5. **Verdict:** GO / NO-GO with the expected value and the main risk. If GO, the cheapest first measurement (e.g. a lab proxy that skips the real math but times the readiness chain).
