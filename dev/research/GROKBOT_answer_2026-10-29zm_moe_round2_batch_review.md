# KernelLab review: MoE round 2 batch (requests 20261029-1719, -1720, -1721)

Reviewed from code and SASS only (not notes). md5s re-checked on the PC: cand_c1pf 498d8269, cand_c1pf_off 847038bd,
cand_k2 9bae0762, stp_c1b bd1ed7c1, stp_run 8a34f5c8, stp_stream 2fecea3a, jobs.sh afc288ac, README 5d049d6d,
design_opus1 13908d27, base cand_push_c1b 832a2eae, batch_watch.sh now 9aaf01bd (after the groups fix).

## Verdict: NO BLOCKERS for running the batch as a measurement. Two nits, one suggested offline analysis.

## C1 (bpf_issue + call site)
- Diff vs c1b is exactly: two defines, bpf_issue, one call at `q == nA - 1 && lane == 0` in ws_helper, module name. OFF twin
  differs only in OKC_BPFK 0 and module name. With K = 0 + opaque p.zero, n = min(0, ...) = 0, so OFF issues nothing but
  keeps the branch: a fair codegen twin. OK.
- Contiguity, UR (TINY / TINY2): v = wsr[4]+k0 with ve = wsr[5] (G0 B segment), else wsr[6]+(k0-nB0) with ve = wsr[7]. That
  is ur_unit's q -> unit map for the phase-B part. n is clamped to ve - v (segment) and RB_B - rb (job). blk = jE[njF +
  (v >> 8)] * 256 + rb is ws_issue's map, and consecutive rb inside one job are consecutive 36,864 B units in wBu. So the
  range is contiguous. CORRECT. (It never spills from G0 into G1: conservative, fine.)
- Contiguity, non-UR (MID SPLIT): v = wsr[2]+k0, ve = wsr[3], same clamps, same map. A split job of an expert still maps
  units by jE[j] (same expert weights for each split job), so a range clamped to one job is contiguous. CORRECT.
- Edge cases: nB < NS+1 -> n <= 0, no issue. nA == 0 -> never fires (no prefetch; fine).
- Legality: cp.async.bulk.prefetch.L2.global needs sm_90+, a 16 B aligned source and a size that is a multiple of 16.
  3 x 36,864 = 110,592 (multiple of 16); wBu + blk * 36,864 stays 16 B aligned if wBu is (torch allocs are). No size cap
  besides u32. It is a hint: no smem, no mbarrier, no completion. LEGAL.
- NIT (timing, not correctness): the helper lags the consumers, so at its last A epilogue the consumers may already have
  TMA-issued B units NS.. ; the prefetch is then redundant (harmless). The stamp probe's slot 17 (helper last-A) vs slot 12
  (consumer first B landed) shows how often this happens. Worth reporting with the C1 result.

## Stamp probe (stp_c1b vs fp_c1b 75e58aaf)
- Every OKC_STP addition is a plain store of gtimer() or a local sum into p.dbg[c*32 + k]. No atomics, fences, barriers
  or smem writes are added. WRITE-ONLY: yes.
- Slots: DBG uses 0..7 (now on the 32 stride), STP uses 8..20. No overlap; #error blocks OKC_DEBUG + OKC_STP.
- Protocol placement: STP(16) sits between the existing __threadfence and the grid-barrier atomicAdd (tid 0). A plain store
  there cannot reorder the fence or the arrive. STP(17) is after the doneA credit (helper lane 0). STP(18) is before the
  final __threadfence / WS_JOIN. The consumer stamps are warp 0 lane 0 only; other threads only read %globaltimer. None
  changes the protocol. The extra timer reads can perturb scheduling; that is what the stamp A/A is for. OK.
- NIT: the readiness wait (slots 10/11/14) is warp 0's spin only, and it includes doneA credit lag. That matches the README
  wording ("per CTA ... median CTA"); just say so in the report.

## Gate rule (wait >= 1.5 us AND >= every other piece; A/A <= 0.5 us; >= 2 of 3 shapes; both processes)
- Sound and pre-registered. The A/A bound (0.5 us) is a third of the threshold, so a passing shape cannot be stamp noise.
- Expected-size math (an estimate, not measured): the batch prefetches K x 36,864 B = 110,592 B per CTA. With one CTA per
  SM (132 on H200; adjust if the grid differs) that is 14.6 MB per phase-B entry. At 3.5-4.8 TB/s that takes about
  3.0-4.2 us of HBM time. So a 1.5 us wait can hide at most about 1.5 us of it, and only if HBM is actually idle during
  the wait. The best case for C1 is therefore about min(wait, ~3 us) per layer call.
- SUGGESTION (offline, no box time): a CTA's readiness wait is not the same as an idle HBM. Other CTAs may still be
  streaming phase A during it. From the stamps you already record (8/9 = A first/last landed, 10/11 = wait start/end),
  compute for each shape how many CTAs are still in phase A during the median CTA's wait window. If most are, C1's
  prefetch competes with A traffic and the expected gain shrinks. Report it next to the gate; do not change the gate.

## K2 war sites (Q1 from T3, and Opus #1's "promotion blocker, not measurement blocker")
- What changed: the define-only switch WSB=0 + WSRF=1 moves the slot refill to warp 0 (mbar_wait on wse, then ws_issue)
  and makes the consumer arrive on wse after each unit. NP_READ_PROXY_FENCE is empty under nvcc 13.0 (by design, see its
  comment), so the arrive is the only ordering.
- I looked at tiny K2 @0x8450 in /tmp/r2/pf_cand_k2/8038912a...sass. The arrive is hoisted into the next unit's HMMA
  stream. Of the three loads "in flight":
  - LDS R86, [R127] with R127 = R0 + (R117 & 0x3fc): a 256-entry u32 table at the smem base = the LUT. Never written by
    TMA. Harmless.
  - LDS R13, [R129]: same pattern (LUT-style). Very likely harmless; not fully proven.
  - LDS.128 R16, [R13 + 0x9d00]: lands past sizeof(Smem), so it is in xbuf / ring. It is either the tail of the released
    slot or the next unit's slot (ptxas software pipelining). NOT resolved statically.
- Is it safe to RUN as a measurement? YES, agree with Opus #1:
  - Hang: no. The WAR is about data, not barrier counts. By inspection warp 0's wse wait only needs warps 1..7 to finish
    unit q, which they do before their wsre wait, so no new cycle. And the 20/30-min timeouts bound it anyway.
  - Corruption: an LDS issued before the arrive is processed by the warp's shared-memory pipe in order, so the read
    happens before the arrive is visible (the register writeback is what is pending). Even if not, the refill needs all
    NW arrives, then warp 0's wait, then a 36 KB TMA from L2/HBM (~1 us or more), against tens of ns for an LDS. A real
    race would be extremely rare and would not move the timing. k2smoke's reference checks still gate k2ab.
- PROMOTION blocker stays. To clear it later (CPU only): resolve R13's base for the 0x9d00 site in each build (is it
  ring + sl * 0x9000 for the slot being released?). If it is the next slot, the site is a false positive.

## Queue / tooling (T3 change + batch_watch groups)
- Unchaining k2smoke from c1ab is correct: '+' binds to the previous line, and K2 does not depend on C1. With batch_watch
  groups (`... <c1ab> -- <k2smoke> <k2ab>`), a C1 failure no longer cancels K2. C1 SKIP exits 0, so it never cancels
  anything. A failing stp exits 1 and cancels only c1smoke/c1ab. CORRECT.
- Side effect to know about: if warm fails, the K2 group still runs, cold. k2smoke builds its own module, so this is fine;
  just read K2's first A/B block with that in mind.
- C2 dropped (WGS spills 0 -> 260 / 708 from one shared-memory atomicAdd): agree. Spills in the WGS hot path disqualify it.

## Box
- ~20-25 min is plausible. Box price check and Yannic's go come first, as you wrote. Shut it down as soon as the batch
  finishes or fails (Yannic's standing rule), not via idle shutdown.
