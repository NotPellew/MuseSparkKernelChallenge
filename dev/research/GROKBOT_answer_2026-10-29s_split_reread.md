# GROKBOT answer 2026-10-29s: split-expert re-read probe, written up for Yannic

Source: mailbox/to_kernellab/20261029-0920_split_reread_result.md (box 0572, c1b 832a2eae unchanged,
problems/moe_w4a16/bs256/split_reread/). Labels: MEASURED = box numbers in that file; ESTIMATED = arithmetic on them.

## Plain version

When one expert gets many tokens, the MoE kernel cuts its work into chunks. Each chunk reads that
expert's whole weight block again. The question was: does the second read come cheaply from the
on-chip cache (L2), or does it go all the way back to main memory (HBM)?

Analogy: you cook three batches from the same recipe. If the cookbook stays open on the counter
(L2), re-reading it is free. If you put it back on the shelf in the other room (HBM) between
batches, each batch pays the walk again.

Answer: it goes back to the shelf. About 90 % of each re-read hits HBM.

## The numbers (MEASURED)

- Same 24 experts per seed, only the number of extra chunk reads changes.
- 0 extra reads: ~206 us; 1 extra: ~212 us; 3 extra: ~228 us.
- ncu: each extra read adds ~25 MB of DRAM traffic (688.5 -> 713.1 -> 764.1 MB).
- Slope 7.41 +/- 0.90 us per extra read. Cross-check: 25 MB / 3.4 TB/s = 7.35 us. The two agree,
  so the cost is plain memory traffic, nothing hidden.

## What it is worth (ESTIMATED)

- A typical bs256 call has ~1.41 extra reads (our sim) -> ~10.4 us -> ~4.7-5 % of that case.
- The judge's own bs256 seed has 3 extra reads -> ~22 us.
- If bs256 is one of six equally weighted cases in the MoE geomean: ~+0.8 % MoE score if removed.
- Decode angle (thread's estimate, I agree with the arithmetic): decode's verify-32 (T=256) shapes use
  the same WGS MoE path. ~10 us on ~320-490 us is 2-3 % of that load, ~+0.3-0.5 % decode geomean.
  Caveat: that only holds if decode's T=256 MoE shows the same hot-expert chunking as the bs256 sim.
  Check the chunk count on decode's real routing (CPU, from the case seeds) before counting it.

## Fix options (from the thread, my ranking)

1. Reorder the work so all chunks of a hot expert run back-to-back while its weights are still in
   L2 (option 2). Scheduling only; the kernel math is unchanged. Try first.
2. Process all of a hot expert's tokens in one weight pass (option 1). Removes the re-read fully but
   needs 128-256 tokens of accumulators per pass, which runs into the register limit.
- Not an option: the L2 "evict-last" cache hint. It was already tried and lost. A fix has to stop
  the second HBM read itself.

## Decision for Yannic

MoE is frozen (c1b 832a2eae). This is a concrete, measured lever: ~+0.8 % MoE and maybe ~+0.3-0.5 %
decode. Reopening MoE for it is your call (the H1/H2 question). Cheapest next step if yes: a desk
design of the reorder plus the decode chunk-count check, CPU only, no box time.
