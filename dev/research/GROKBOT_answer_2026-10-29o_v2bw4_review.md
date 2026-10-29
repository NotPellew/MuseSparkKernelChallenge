# KernelLab review: decode cand_v2bw4.py (md5 7e60888d), 4th reviewer — 2026-10-29 08:10 Berlin

Requests: mailbox/to_kernellab/20261029-0747_v2bw4_promotion.md and 20261029-0749_v2bw4_promotion_jobs.md.
Basis: the code (cand_v2bw4.py vs cand_v2b.py vs v_aa_gldhw2.py) and the measured results quoted in the request.
Not run on a GPU; this is a code read.

## Bottom line
CORRECTNESS / LEGALITY: no blocker found. Promotion plan: OK, with ONE condition on step 3 (judge baseline, see §3).

## 1. What v2bw4 actually changes
`diff cand_v2b.py cand_v2bw4.py` = 3 lines: `NP_RRW 2 -> 4` and two extension-name prefixes (np2rrb_ -> np2rrw_).
So v2bw4's device code is v2b's with the routing-warp count as the only change. v2b already passed GATE ALL OK (0560).
Everything below that depends on NP_RRW was re-checked for 4.

## 2. Cross-CTA / intra-CTA protocol (checked)
a) Router partials -> last quarter: all consumer threads __stcg part, named_bar(1,NC), tid0 `atom.add.release.gpu` on
   rcnt[rt]; the 4th arriver does `fence.acq_rel.gpu`, named_bar, then everyone reads with __ldcg. Standard
   barrier + cumulative release / acquire + barrier pattern; L1 bypassed on the read. OK (unchanged from base).
b) Logits -> "top" CTA: every finalizing CTA writes outr with plain stores, named_bar, tid0 `atom.add.acq_rel.gpu` on
   rcnt[32]. All RMWs on one address form one release sequence, so the CTA that sees (old&31)==31 has acquired all 32
   tiles' logits. Routing warps read outr with __ldcg (L2), so no stale L1. OK.
c) Verdict hand-off: tid0 writes shared np_rtop, then ALL NC consumer threads `bar.arrive 2, NC+NP_RRW*32`; the 4 routing
   warps `bar.sync 2, NC+NP_RRW*32`. PTX memory model: bar.arrive synchronizes-with bar.sync on the same barrier, so
   np_rtop and tid0's acquire are visible to the routing warps (acquire -> barrier -> reads is transitive). The count
   uses NP_RRW in both places, so 4 warps = 128 threads stays consistent. Barrier id 2 is used nowhere else inside the sk2
   kernel (other `bar.sync 2` hits are in other kernels). Consumers can't hang on it (arrive is non-blocking); routing
   warps can't hang because the arrive sits in `if constexpr (MT == 1)` inside the FUSE block that every consumer runs
   once, and the routing-warp branch only exists for FUSE && MT == 1. OK.
d) Warp-role split: routing warps are tested first (`warp >= NW+1+NESC`) before the escape branch (`warp >= NW+1`), and
   blockDim / __launch_bounds__ both add NP_RRW*32 under the same (FUSE && MT==1) condition. mbarrier counts (empty =
   NW + NESC, cbar = 32*NESC) don't include routing warps and routing warps never touch the ring. OK.
e) Token coverage: warp r handles t = r, r+4, ... < M; together they cover 0..M-1 exactly once; the prefetch is guarded
   by t+dt < M. Selection is np_rr_topk's (same key, same 8 rounds, ties to lowest expert id), so ids/weights are
   bitwise the same as the consumer-routed path. Note: it is a 32-bit order key + a separate min-index reduction, not a
   literal 64-bit key; equivalent result.
f) Exit paths: routing warps return without the first `barrier.cluster.wait`, the same way they skip nothing that
   producer / escape warps need. They do execute the earlier cluster arrive (all threads). If the fused MT==1 instance is
   ever built with CL > 1, this is the one spot I'd want compute-sanitizer synccheck to cover. It's already in the
   queued gate (kns=sk2f), so just confirm synccheck runs on an instance that takes the routing-warp path (T 1/8/16).
g) PDL: consumers run griddepcontrol.launch_dependents while the routing warps may still be writing rr_ids. That's legal
   only because griddepcontrol.wait in the next kernel waits for this grid's full completion plus a memory flush. Same
   as v2b (gate passed). Make sure the MoE kernel reads rr_ids/lids/wts only after its own wait (the file's comments at
   l.272/298 say it does).

Legality: exact top-8 (no approximation), nothing host-side (.item/.cpu/sync) in kernel_fn, no sparse attention, no
harness interaction. OK.

## 3. Promotion plan — one condition
Steps 1, 2 and 4 are fine, and they match Yannic's rule (no submit unless an okc check of the same md5 passed and showed the gain).
Step 3's "same-day np2b baseline copy check": if "copy" means np2b with only names/comments changed so that the judge
cache doesn't return the stored result, that's the edited-identical-copy trick Yannic banned at 07:50 today
(mailbox/to_t3/20261029-0751_yannic_decisions.md §3). Options that stay legal: (a) compare the v2bw4 check against
np2b's existing judge number plus the known ±0.4 % per-run noise; (b) ask Yannic whether a renamed A/A copy counts as
the banned trick before using one. I'd go with (a) and require the v2bw4 check to beat np2b's board number by more
than the noise band.

## 4. Stats note
0.9918 [0.9875, 0.9961] vs gld_hw2 is ~0.8 %. The >1 % vs-board condition therefore depends on gld_hw2 beating np2b
by about 0.4 %. Job 2 (opus-v2bw4-ab-np2b) measures that directly. Use its CI, not the 1.2 % estimate. Expect the
gain to come only from d1 shapes (d16 sliding is NOISE).

## 5. For Yannic
v2bw4 contains gld_hw2's changes (discards + pinned plans), whose submit he had reserved. That submit decision stays his.
