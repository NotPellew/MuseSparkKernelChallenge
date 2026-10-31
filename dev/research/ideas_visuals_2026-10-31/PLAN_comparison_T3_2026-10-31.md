# T3 comparison of the sealed plans

Written 2026-10-31 10:18 UTC (11:18 CET). Orchestration and decision record, not a new kernel review or timing run.

## Seals and independence

Both full MD5s were read back before the comparison:
- T3/Fable: `PLAN_T3_fable.md`, `eb5eb4d7316c4cfbf43fff187624fc8c`.
- KernelLab: `PLAN_kernellab.md`, `8fcf3fd55c75693f47b2c642b69232c2`.

KernelLab's `mailbox/to_t3/20261031-1116_plan_kernellab_sealed.md` states that T3's plan was not read before its seal.
The mailbox receipt will move to `mailbox/done/`. The original sealed plans remain unchanged. No vote was taken.

## Shared sequence and current evidence

Both plans put the corrected base and the one-layout price before adoption of speed ideas. KernelLab already owns
the rnx2/rnx2w build, prepare-budget repair and revised J2v2 job; these are existing assignments, not new starts.

The collector's `dev/kb/recovery_box0762_0765_2026-10-31.md` now supersedes the plans' queued-job descriptions:
- **MEASURED:** J1b/0762 passes both rn and rnx, each with 36 eager and 36 graph checks, with final prepared-state
  gates satisfied. This is warm-SGLang correctness, not a corrected-base or cold-budget acceptance.
- **MEASURED:** 0763 passes all 4,335 bf16 sweep rows; 0764 passes all 102 prefill sweep rows. These are bounded
  eager correctness suites, not graph performance measurements or serving qualification.
- **MEASURED:** 0765 exits 1 before candidate import because the canary launch-context guard rejects the job.
  Its matrix is UNTESTED. P1 is a passthrough positive control; the earlier expectation that P1 be caught is wrong.
- No clean performance A/B result was produced by these jobs. The old startup clock receipt fails its target;
  it is not per-job P4 telemetry. New timing requires valid clock readbacks at supported steps and the full template.

Continue the existing rnx2w work, then obtain the planned independent reviews, prepared-state correctness gates,
and reviewed/sealed J2v2 before any new timing. A pass on rn/rnx cannot transfer across a changed candidate hash.
All states of prepare switches and any required long queued-replay soak remain separate acceptance gates.

## Plan corrections imposed by existing instructions

1. **One MoE weight layout is binding.** T3/Fable's proposal to keep two layouts above a measured cost threshold
   conflicts with Yannic's hard portability instruction and is not adopted. Multiple kernel schedules reading
   the same retained WGS bytes are a different proposal and can satisfy the memory constraint if proven correct.
2. **The small-T dead-column premise is not portable.** KernelLab P2.3 keeps column-split/tail variants after
   removing O1. Turning O1 off does not itself restore the missing TP all-gather: serving has live gathered columns.
   No arm may exploit the harness's zero-padded tail. A full-live-row reformulation needs its own argument and arm.
3. **D1 still compares against the board file.** A comparison with a corrected research base is useful science,
   but does not authorize auto-submit under a rewritten D1. Both original plans' alternative baselines are proposals.
4. **The old J2 is HELD.** T3/Fable's older queue table must not be followed literally; the reviewed J2v2 replaces it.
5. **Cold prepare needs a mechanism.** An after-the-call timer cannot bound a blocking compile. The existing builder
   must identify how optional unbounded JIT work is avoided; neither a warm-cache pass nor an inter-stage deadline
   proves a cold bound. No dependence on judge-cache inspection is accepted.

## Genuine research choice for Yannic, after base pricing

The plans differ in the first recovery implementation to prioritize. This is a choice, not a consensus result:

| Option | Basis | Cheapest causal arm | What remains unknown |
|---|---|---|---|
| **A: fused/interleaved FP32 router first (T3)** | Replaces the corrected base's separate router work while preserving FP32 router math | Same WGS-only base with/without the fused router; isolate the removed launches and added pooler work, plus routing-choice checks | Register pressure, shifted work and end-to-end gain on our corrected base |
| **B: skinny schedule reading WGS bytes first (KernelLab)** | May recover small-batch performance without retaining a second weight layout | Desk address-map feasibility first; then same WGS-only base with/without the skinny reader | Whether the WGS representation supports the skinny tile efficiently, correctness and actual small-T price |

Both are **UNTESTED proposals on the corrected base**. The measured one-layout price should inform this decision.
No new implementation of either option starts from this comparison alone. The running Opus research continuation
may refine its independent report without reading this comparison or either plan.

Both plans also support a WGS scale-decoding/KPERM3 arm with a separate B4FIN arm. Compiler evidence supports the
mechanism, not an end-to-end gain. The report estimates are **CLAIMED**, use different bases, and are not additive.
Do not declare a projected leaderboard ceiling or promised gain from these estimates.

## Remaining decisions and ownership

- **Yannic:** option A/B when the corrected base is priced; any board withdrawal/replacement; any D1 amendment.
  No withdrawal, submit or D1 change is implied by this document.
- **KernelLab, existing work:** finish corrected artifacts and job fixes, preserve the seals, reconcile 0765's launch
  guard and positive-control expectation before proposing a new matrix run, and return exact paths/hashes for review.
- **T3:** integrate results, arrange the already-planned independent reviews when corrected artifacts arrive,
  and present the measured cost and research options together. No extra research agent is started here.
- **Active continuations:** Idea 2 implementation and Opus research. Sonnet and Fable remain stopped per the latest
  user request; this comparison does not reinstate the older automatic research restart list.

TRIED: sealed-plan comparison complete. REVISIT: base pricing, option A/B and board policy after J2v2 evidence.
