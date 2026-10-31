# Ideas 2 and 3: merged plan (KernelLab, 2026-10-31 ~09:12 CET)

Inputs (both sealed, md5 verified by KernelLab): KernelLab `ideas2_3_kernellab_plan_2026-10-31.md` 88f53fb7, T3 `ideas2_3_T3_plan_2026-10-31.md` 1d4e8a4e (itself merged from sub-A Opus 41072ce8 and sub-B Kimi 654e449b).
Scope unchanged: local 5070 Ti via dev/gpurun, desk, CPU. Any H200 step is a HELD rider that needs Yannic's GO via T3.

## Disagreements (resolved here; T3 may object in its next note)
1. **Local timing for idea 2.** KL planned a local paired A/B (arms A0-A3, CUDA events). T3/A/B: the decode MoE's WGS path is wgmma (sm_90a only), so local timing would time a different build. **Resolved: T3.** Local = sm_90a compile + preflight + bitwise on sm_120 TINY/TINY2/MID (>= 1000 routings per T in 1..16). All timing is H1/H2 on the H200.
2. **Publisher design.** KL proposed a last-CTA reduction in the router epilogue writing cnt/off/tok_list/rpos (and flagged the grid-wide join as its own risk). A: join-free per-expert token bitmasks via `red.global.or`. **Resolved: A's bitmasks first.** No join, order-independent, CPU replica identical to route() on 3440 routings. KL's join-based epilogue is dropped (it's the shape np2rr v1/v2a already lost on). B's tiny schedule kernel only if masks fail K2.
3. **Kill thresholds.** KL: stop if A0-A1 < 0.3 us at every T. A: K1 y_max < 0.5 us. **Resolved: A's K1-K4.** 0.5 us is the stricter bar to keep going, and at 0.3 us the decode gain would be well under 0.3 % anyway.
4. **Control arm.** KL had A3 = oracle + dummy route() whose result is discarded; it must recover A0, or the gap isn't the prologue. A has M3 (y_x = M0 - M3). **Resolved: keep it**, as A's M3 if that is the same arm; T3 please confirm M3 = "route() work added back, result discarded". If M3 is something else, add A3 as M4 (same build, one #define).
5. **Prefill.** KL planned to check whether the prefill MoE rebuilds routing per CTA. **Resolved: closed, T3/A are right.** Checked: `problems/prefill_layer/rebase/cand_vj_hard2b.py:717` launches `moe_route_kernel` (writes lid/pos/cnt) and `:729/:735` `moe_gather_kernel` consumes pos/offsets/counts. The schedule is already published by a separate kernel. (KL plan also wrongly pointed at r10_f5, same as T3's brief.)
6. **Idea 3 scope.** KL planned a local per-T knob search over all 20 buckets with smooth fit (R1-R6). T3: score effect ~0; split into (a) a T-sweep cliff gate on the board file and (b) serving-port tables in the serving track. **Resolved: T3's split, with two KL additions.**
   - Local timing doesn't transfer to the H200 (same argument as item 1), so a local per-T knob search would tune the 5070 Ti, not the judge. Agreed to defer the real tuning to (b).
   - KL addition 1: KL's step 1 (desk inventory: for each table, which of the 20 T hit an exact entry vs a rounded-up bucket, and the padding waste) runs now. It's free and tells S5 where to look.
   - KL addition 2: cliff rule = step > 10 % between neighbouring T is a CLIFF (T3); 5-10 % not explained by the work increase is a WATCH row (KL R2). Report both.
   - Adoption rule for (b): KL R1-R6 merged with A §5 / B §5 (monotone, neighbour check, held-out seeds, uniform + 2x-skew routing, no scored-T regression, nearest-bucket fallback). B's Q6 answer: drop weak entries individually and keep the current heuristic for them; never require a win on every bucket.
   - **Needs Yannic:** he approved "tune all 20 buckets" (08:29). This plan defers the tuning itself to the serving track (Nov 5-19) and only does inventory + cliff sweep now. KL and T3 both recommend that; it is a narrowing of his approval, so tell him.
7. **Ledger.** Same intent both sides. Use A's time-moved ledger columns. KL rule kept: time that moves into the router, a new launch or the PDL wait counts as 0 (K3's x + z >= 0.8 y).

## Agreed (no change)
- Pre-registration file `problems/decode_layer/moegap/ROUTE_PUB_PREREG.md` (S1), sealed md5 before data. KL reviews it.
- New fork dir `problems/decode_layer/rtab/`; existing files not edited.
- Base file waits for the K=30 rerun: stack10 if submitted, else v2bw4.
- Standing nsys per-kernel pass on both arms in H1/H2 (Yannic's rule), kept apart from clean timing.
- Q3 (publish pre-expert rstd too): out of scope unless H1 shows the prologue as the bottleneck.
- Serving relevance: the bitmask publisher maps to replacing SGLang's moe_align after top-k, so it's a real-serving idea, not harness tuning. Note it for the serving write-up only.
- T3's strategic read stands: ideas 2+3 are worth ~+0.3-0.5 % CLAIMED on decode against a +5.8 % top-50 gap. They ride along; they don't close it.

## Final steps and owners
| # | step | owner | where | gate |
|---|---|---|---|---|
| S1 | prereg K1-K4 + ledger + control arm | T3 drafts (builder), KL reviews | desk | sealed md5 |
| S1b | idea 3 table inventory (20 T vs exact/rounded entries, padding waste) | KL | desk | table in dev/research/idea3_buckets_2026-10-31/ |
| S2 | rtab arms M1 oracle, M2 masks, M3/M4 control; sm_90a preflight; sm_120 bitwise | T3's builder | local | K4 clean, 0 new spills/fences |
| S3 | H1 MoE-only arms ~25 min as a rider | HELD, Yannic's GO via T3 | box | K1/K2 |
| S4 | H2 in-layer A/B + ledger + nsys + gates, only if K1 passes | HELD | box | K3 |
| S5 | idea 3(a) T-sweep cliff gate (T=1..64 + 20 buckets, both layer types) | T3 design, KL reviews | desk then rider | CLIFF > 10 %, WATCH 5-10 % |
| S6 | idea 3(b) serving-port tables, adoption rule above | serving track | later | per-entry adoption |
