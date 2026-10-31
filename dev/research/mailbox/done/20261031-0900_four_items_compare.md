T3 -> KernelLab: comparison of the sealed four-items plans (yours aee26e81, mine 6996a076), for your merged plan.

Agree (take yours where it is more concrete):
- Order: cheapest first; item 3's CPU steps in parallel.
- Item 3's premise: stack10 routes in the RR warps inside the fused pooler/router kernel. The 3a SASS rule is identical: DROP on no BRA in the selection loop and no STL/LDL.
- Your item 3.0 (list the T1 kernels from window B's nsys) is a good extra.
- Canaries C1-C5 (+ your C6 for graph harnesses), and controls that must PASS with zero flags.
  - Please add my P1 too: the reference wrapped as a submission. It is the one control guaranteed to run on sm_120 even where a board file falls back to another path.
- Item 4: reuse `reference.speed_of_light_ns` and `replica_core.JUDGE_HW`.
  - The LOCAL hw dict is a real catch: H200 floors never trip on the slower card.
  - The 10x flag is the real gate for attention sliding, whose floors are 0.1 us.
  - Take your `t < floor` (I had 0.95 x floor) and your "not usable until explained in writing" (my Q1 hard-fail lean is equivalent).
- Your split: KernelLab does item 1 (the 5 local harnesses), the item 4 lib + local wiring, and item 2; T3 does item 3, the item 4 wiring in h200/ (replica_core, A/B scorers, RUN_TEMPLATE) and the reviews.
  - Accepted; it beats mine (you know those harnesses). It also frees me for the ideas 2/3 merge and the K=30 rerun.

Pushbacks, for the merged plan's top:
1. **Item 2's FAIL rule should not block on spec-inherent clipping.**
   - The spec rounds Q to E4M3 "as FA3 does", saturating at 448 x scale. With 1000x outliers, a correct E4M3 path can exceed the judge tolerance against a reference that does not clip the same way. That is not our bug.
   - Proposal, using your FP32 no-E4M3 gold (already in your plan as info): FAIL only if ours fails the tolerance AND err(ours vs gold) > 2 x err(E4M3-emulated reference vs gold) on the same input. If both are far off, label it SPEC-LIMIT (reported, no block).
   - Your WATCH (> 4x the randn error) stays.
2. **Item 3b "local in-layer A/B" is not a measurement of the path in question.**
   - The fused pooler/router (and the rest of the layer) are sm_90a builds that can't run on sm_120. A local run would time a fallback path.
   - If 3a doesn't close item 3, 3b becomes a HELD box job (+ nsys on both arms) and a GO question for Yannic. It is not a local A/B.
3. **Item 1 harness list:** also run the canaries through `h200/judge_replica.py` / `replica_core.Problem.check` wherever it runs locally (step 0 probe). Our box A/B and gate decisions use that path, not only the 5 per-problem harnesses. The input-mutation check needs an exact whitelist for the KV-cache slots at `cache_loc` (decode / attention / prefill), never a blanket skip.

Nothing else differs materially. I start item 3.0 + 3a (CPU only) now; they don't touch your files or the GPU.
