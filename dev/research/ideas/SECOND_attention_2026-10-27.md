# Second opinion — `IDEAS_attention_2026-10-27.md` (independent verification)

Reviewer: DeepSeek second-opinion agent (independent of Grok 4.7; I have not read any `VERIFY_*.md` / other `SECOND_*.md`).
Scope: read-only check of every code fact, file:line, history claim, sum and hardware rate in the idea list against
`cand_r11_frozen_b.py`, `NOTES.md`, `DESIGN_r9*.md`, the two judge profiles, `dev/research/*` and the R12/agenda notes.
No GPU, no `okc`, no edits except this file. CPU-only helper scripts in `/tmp/opencode`.

Scoring model: reproduced the judge — 2.1277x / `score_us` 1770.04 for run `6a40ca41` (judge 2.1278032 / 1770.0415),
6 loads, weights 46 (sliding) / 16 (full).

## Headline

1. **The list prices a stale row.** The best checked file is `cand_r12_frozen_b.py` (md5 8b7445a0) at **2.1505x**
   (`e36e6783`; NOTES 34-45), i.e. +1.07% over the board row it prices. R12 already ships (a) the push merge at
   sliding/full decode B1 and (b) SL decode PIPE — but PIPE **only** at full decode B1 `(2,0,8,66,1,1)`. Ideas 7's
   "port" and 9/10's "the kernel changed since r3" are partly work already done on that file.
2. **Every per-idea geomean number reproduces, but the µs deltas behind the top five do not.** The sensitivities and
   the "share of remaining gap" column are exact (I get 16.7 / 14.1 / 4.7 / 0.8 / 3.4 / 0.8 / 24.5 / 10.7 / 10.1 / 5.2 /
   6.1 / 2.9 %); IDEA 1's +9% needs a rate the hardware does not have, IDEA 4's and 13's chains do not exist, IDEA 6's
   path never executes, IDEA 12's route was measured and lost.
3. **A defensible stack is +3-5%, not the +18% the summary quotes.** My realistic non-overlapping stack (merge_t on the
   two `wv_merge` B1 routes + fold `_pre_kernel_r` into WV9 + C1's residual + SL's epilogue) = **+4.98% -> 2.23x**;
   adding an optimistic WV9 ring gain gives +5.79%. The summary's "70% credit = 2.51x (+18%)" is 3.6x that. It matters:
   after +5% you still need 3.03/2.23 = **1.36x** more, so the session should buy merges and small-shape time, not a
   loader rewrite.
4. **The biggest item on the list is not on the list**: port `merge_t`/`merge_tu` (the r10 warp-per-row merge, measured
   1.9-2.8x faster than `wv_merge`) to the two B1 routes that still use `wv_merge` — **+2.4%** for one edit. IDEA 4
   aims at the right kernel with the wrong mechanism; see the IDEA 4 entry.

## Per-idea verdicts

| # | idea | verdict | corrected gain | prio | venue |
|---|---|---|---|---|---|
| 1 | `cp.async.bulk` 1-D row loads | **WRONG** (mechanism inverted; +9% needs 4.25 TB/s vs 3.87-3.93 measured) | +0.5-1.2% (ceiling +2.4%) | P2 | H200 lab (one diag first) |
| 2 | WV9 loader address math 522->120 | **ALREADY-TRIED** (LD landed: 528->432, +0.7-0.8%) | +0..0.3% | P3 | — (drop) |
| 3 | sliding d1 row-split, L2-replicated | **PARTLY** (premise right, arithmetic negative) | **-1 to -2%** (net loss) | P3 | local sanity only |
| 4 | verify B1 split cut + in-cluster merge | **WRONG** (both halves measured worse); right target, wrong mechanism | +0.5-1.6% via merge_t port (see shortlist) | P1 | `okc check` |
| 5 | fold `_pre_kernel_r` into WV9 | **PARTLY** (sliding only; full shapes already overlap) | +0.8-1.0% | P1 | H200 lab |
| 6 | `PTW` 3 -> nt | **WRONG** (branch is dead code on all 12 scored shapes; per-thread regs) | 0 | P3 | — (drop) |
| 7 | SL tile-loop pipelining | **PARTLY** (PIPE absent from r11_b, present in r12_b; a port, not a design) | +0.3-0.6% on top of r12_b | P2 | `okc check` on r12_b |
| 8 | full d1 4.63 µs "hole" | **WRONG** (it is the warm-L2 cold-DRAM gap, ~5.0 µs net, already in DESIGN_r9 and in the floor) | 0-0.4% | P3 | — (drop) |
| 9 | sliding decode geometry re-sweep | **VERIFIED** (table from r3; kernel changed) | +0.3-1.1% | P2 | H200 lab (agenda item 3) |
| 10 | SL compact SASS / one-time phases | **PARTLY** (STAMPs read in R4; budget already attributed in R12 agenda item 1) | +0.4-0.8% | P2 | H200 lab (agenda item 1) |
| 11 | WV9 5 stages + 3 V^T slots | **PARTLY** (premise is NLD1 PROF; `diagLO == diagLVT` says the transposer is not the coupling) | +0.2-0.4% | P3 | H200 lab |
| 12 | sliding-verify route re-sweep | **ALREADY-TRIED** (WV9 0.85-0.90x at sv1; SL lost at sB1; CLM 1.9x slower) | 0 | P3 | — (drop) |
| 13 | two-level `sl_merge`/`merge_t` | **WRONG** (already 32-wide x <=6 deep, unrolled = one round trip) | 0 | P3 | — (drop) |
| 14 | full d1 ncl 132 -> 66 | **PARTLY** (valid, but 66 clusters = 1 CTA/SM; agenda item 3 covers it) | +0.2-0.4% | P3 | H200 lab (agenda item 3) |

Long shots L1-L5: L5 (`scheduler_metadata`) is already `None` on the non-FA3 routes (row 3028/3089) and would be a
host-side read of an input, not a kernel gain. L3's premise is wrong: at sd32 the grid is 7 x 32 = 224 CTAs, which is
exactly the 32 co-resident clusters of 7 (`_heuristic_sl`'s measured figure, row 2870-2872) — one wave with zero margin,
so there is no second wave's cold windows to prefetch. L1 is IDEA 1's real form (see (a)). L2/L4 are correct to keep
unscheduled.

---

### IDEA 1 — `cp.async.bulk`: premise inverted, +9% is above the measured rate

Verified: **no** `bulk`, `tensormap`, `multicast`, `cuda::pipeline`, `ld.global.nc`, `L2::`, `createpolicy` anywhere in the
row (0 hits each). The K/V path is `cp.async.cg.shared.global ... 16` (row 478-481) + `cp.async.mbarrier.arrive.noinc`.
NOTES 311-313 is quoted correctly.

Wrong, in order of weight:

1. **The instruction count goes up, not down.** C1 `dec_issue` (row 779-792) issues **16 warp `cp.async16` per 32-token
   tile** (8 KiB of K+V), i.e. 512 B per warp instruction. One 1-D bulk **per 128 B row** is 32 instructions per 4 KiB
   tile -> `64` per 8 KiB, i.e. **4x more issue slots**, plus one mbarrier transaction each. The doc's "32 instead of
   256" compares a per-row count with a per-lane count: the warp instruction is already 512 B, the lane count is 8.
   Only 2-D TMA with a page-sized descriptor beats 512 B/instr, and that is the doc's own L1.
2. **Issue is not the binder.** "issue 57" (NOTES 106) is utilisation; the same report says "No pipe is saturated: ...
   the consumer is latency-bound, not issue-bound" (NOTES 168-169). R11-3 closed the question the other way: with the
   consumers doing nothing (`diagLVT`) the full-v16 kernel is only 9-12% faster, and `diagLO ~= diagLVT`, so the ring
   binds (NOTES 255-265).
3. **4.25 TB/s is above the repo's own measurement for this access pattern**: LOADONLY BN128 NLD2 3.93, LOADVT NLD2
   3.87, C1 decode 3.60 on the same pool (NOTES 1116-1117, 1238). The DESIGN floor already uses bytes/3.74. C1's
   fd16/fd32 are at 3.47/3.55 = 93-95% of that and 98% of the practical floor (NOTES 899).
4. **Bound.** Free producer at the existing rate = C1 to floor + WV9 to `diagLO`: **+2.40%** (model). Half of the
   producer-side headroom: **+1.21%**. The doc's table (fd16 -17, fd32 -31, fv16 -15, fv32 -26) assumes 4.25 TB/s for
   all four.
5. Minor bug: "`cp.async.bulk` does not exist below sm_90 ... guard `__CUDA_ARCH__ >= 900`" — the local box is sm_120,
   which satisfies `>= 900`, so that guard enables bulk locally and the "compile-check + run the non-bulk path" plan
   does not do what it says.

What survives: there **is** one real producer-side gap worth one diagnostic — the in-situ ring is 98.9 µs at fv16
(`diagLO`) against 83.4 µs for the same bytes at LOADONLY's 3.93 TB/s (18.6%), and `diagLO == diagLVT` rules out the
transposer. That gap is Q prologue + epilogue + tail + per-stage barrier cadence, not instruction issue — measure it with
STAMPs in the same build before writing any loader.

### IDEA 2 — loader address math: already tried, and the role that binds next is the transposer

The census is **pre-R11**: "loader 522 per tile per warp (32 LDGSTS + ~490 64-bit address math)" is NOTES 110, and
R11-2 then **landed exactly this change**: `LD 4096` = "loader 32-bit row byte offsets ... 528 -> 432", bit-identical,
frozen into `cand_r11_frozen_a/b` (NOTES 174-180, table 196-204). Measured: **LD alone +0.7-0.8%**, +0.6-0.9% on top of
TS+DS. So the census to quote today is 432, not 522, and the remaining rewrite is ~300 instructions, not 490.

Also, the reason it was worth only 0.7% is structural and unchanged: "**the transposer binds next**" — TR alone +6.0/+6.7%,
and the shipped TU config is TS+DS+TR+LD (NOTES 196-209, 131-136). A loader-only rewrite cannot pay while the transposer
(2014 cyc work + 393 wait per tile) and the ring are above it. Corrected: +0-0.3% alone; if the loader is done at all it
must be bundled with a transposer cut.

Cheap part is genuinely cheap (SASS count, `r11/tr_addr_check.py` precedent), which is why I would still let a lab run
print the post-LD count — but not at P1 and not for +1.6%.

### IDEA 3 — sliding d1 row-split: premise correct, the arithmetic loses

Verified: `('sl',(16,0))` (row 3138) -> `_sl_geom` returns `(16, smem, qs_off, 8, 1, 0)`, `sl_cfg` sets
`gridDim=(16,B)`, `clusterDim.x=16` -> **16 CTAs, one cluster, one request**, each holding 128 keys x 2 kv heads
(4 tiles x 8 KiB = 32 KiB), and the epilogue is the in-cluster DSMEM gather. So the structural claim (deleting the
cluster gather is a real design choice) is right.

The arithmetic does not survive: a row-split gives each CTA one q head and the whole 2048-key window = 2048 x 64 x 2
tensors = **256 KiB per CTA** (8x today's 32 KiB), 8x replication within a kv head (4 MiB total, 3.5 MiB from L2). At the
SM's L2 read rate (~127-160 GB/s/SM) that is **1.6-2.0 µs added to the load phase** — the same phase that today is one
0.14 µs DRAM trip — against a gather+barrier saving of ~0.5-1.0 µs (R12 agenda item 1 prices the whole in-CTA merge at
0.5 µs and push at 0.3). Net **-1 to -2%**, and it uses 16 of 132 SMs. The mitigation in the doc (8 CTAs x 2 head-pairs)
keeps the per-CTA byte count and halves the replication: still a loss.

Verdict PARTLY, priority P3, and it is not worth an `okc check`.

### IDEA 4 — verify B1: right kernel, both proposed mechanisms already measured worse

- "(a) reduce the split count so the merge has 4-8 partials instead of 33" — **measured**: sliding B1 `s17` is **+2.5 µs
  worse** than `s33` (NOTES 980: "others >= board, s17 +2.5"), because fewer CTAs means fewer tiles in flight, not a
  shorter chain.
- "(b) merge inside the cluster so `wv_merge` never launches" — **measured**: the CLM attempt (WV9 + cluster merge) was
  **1.9x slower** (NOTES 1501-1502).
- The chain model is wrong. `wv_merge` (row 4309-4345) is a 256-thread CTA: `pg = tid>>3` gives 32 groups, `c = pg + 32u`,
  `u < MG_MAXP = 6` unrolled with independent predicated loads -> for `nsplit=33` each thread issues 2 loads back to back
  = **one** round trip, not 33 dependent ones. `sl_merge` is the same shape (row 2552-2580) with `ncl=132` over 32 groups
  x <=5, all in flight. "53 GB/s = a pure latency chain, ~80 ns per partial" misreads a one-round-trip kernel as a
  serial one.
- The 2.6 µs is `griddepcontrol.wait` (row 4321) + launch + one round trip + a **32-step smem reduce by 8 threads**
  (row 4364-4390). The last term is real and is what r10 already fixed: `merge_t` ("warp per row, one wave") measured
  **1.9-2.8x faster** than `wv_merge` at B16/B32, and `merge_tu` replaced the TU merge. Neither is routed at B1
  (`('wv',(33,3))` at row 3138; `('wv',(132,1))` for full v1) — only the nsplit<=16 TORCH_CHECK (row 7199) stops it.

So the corrected idea is: **extend `merge_t` past 16 splits and route it at sliding verify B1 (33) and full verify B1
(132)**. Model: sv1 10.00 -> 8.7 (-1.3), fv1 17.79 -> 15.3 (-2.5) = **+2.4%**. Overlaps the Opus merge workstream, so
hand it over or run it once; either way it is the cheapest real win in the file (one edit, one `okc check`).

### IDEA 5 — fold `_pre_kernel_r`: right for sliding, double-counted for full

Verified: sv16/sv32 profile rows are **exactly additive** — 3.0 + 7.6 + 2.3 = 12.9 and 3.0 + 10.8 + 2.4 = 16.3, so the
pre-kernel really is 3.0 µs of serial time there (19.8% of sv16's scored 15.17). At fv16/fv32 the rows are **not**
additive: sum 114.8 / 203.8 against "GPU busy 109.2 / 195.6" and scored 106.46 / 194.97 — the merge already overlaps, so
subtracting 1.5 µs per full shape is double counting. fv1's pre is 1.2 µs, not 1.5.

Corrected: sv16 -2.2, sv32 -2.4 (keep 0.4-0.6 for the in-kernel norm/rope and the cache write) -> **+0.78%**; add a
PDL-only improvement for the full shapes (0.3/0.8) and it is +1.04%. The doc's +1.9% is ~2x.

Design caveat the doc half-spots: every CTA needs the 8 queries' q8 (cheap to redo per CTA; no cross-CTA read), and only
the CTA whose key range contains the new rows needs the new K/V — so the fusion is legal without a grid barrier, but the
cache write must still happen (it is observable state for later steps). "Have tile 0's owner do it early" is a data race
if another CTA reads it; do not do that. R12 agenda item 4 already frames the cheaper PDL version, so this is a hand-off,
not a new workstream.

### IDEA 6 — `PTW`: the branch is unreachable on every scored shape

Verified the code (row 2180-2200): `constexpr int PTW = 3`, `pg[PTW]`, prefetch loop over `k = warp + NW*u` with
`k < nt`, then inside the tile loop `if (u >= PTW) pgv = __ldg(...)`.

`nt` per CTA (row 2170-2172, `t_lo = sp*ntile/NSP`, `nt = (sp+1)*ntile/NSP - t_lo`):

| shape | NSP | ntile | nt | max u (NW=8) |
|---|---|---|---|---|
| sliding d1 | 16 | 64 | **4** | 0 |
| sliding d16 / d32 | 6 / 7 | 64 | 10-11 / 9-10 | 1 |
| full d1 | 264 | 2500 | 9-10 | 1 |

The `u >= 3` path needs `nt > 24` (warp 0 at u=3 -> `0 + 24 < nt`). **No scored shape reaches it**, and none is close.
The doc's own premise sentence contains the refutation ("at sliding d1 each CTA has nt=4 so one of four tiles pays
it") — with nt=4 and 8 warps, half the warps issue nothing at all, and the per-tile load never runs.

Also `pg[PTW]` is **per thread**, not per warp: PTW=16 costs 16 registers/thread (at 2 CTAs x 8 warps = 512 threads/SM
that still fits under 128 regs, so this is a small cost, not a blocker — the dead branch is the real objection). And
NOTES has no PTW history line, so "PTW=3 came from an earlier issue-cost trade" is unsourced.

Corrected gain: 0. Drop. (The "one-time phases ~0.6-1.0 µs" it cites is a different thing and has its own idea.)

### IDEA 7 — SL tile-loop pipelining: a port from r12, not from r11

Verified: 0 hits for `pipe` in `cand_r11_frozen_b.py`; `cand_r12_frozen_b.py` line 2805-2810 and `_sl_geom(...,pipe)` at
2882-2917 carry it, and R12 routes it **only** at `(2,0,8,66,1,1)` full decode B1 (NOTES 39-44). So "PIPE exists, routed
to full d1 only" is true of **r12_b**, not of the row being priced — the list is describing a file it does not price.

Consequences: the work is a port + a per-tile-barrier sanitizer run (`r12/san_pipe.sh`) = M, not S; and its full-d1 value is
already inside r12_b's +1.07%. On top of r12_b the remaining value is sliding decode B1-B32: the doc's own numbers
(-0.4/-0.6/-0.9) minus the fact that r12's push merge already covers part of the tail, so **+0.3-0.6%**, P2, `okc check`
on r12_b (not on r11_b).

### IDEA 8 — the 4.63 µs "hole" is fully accounted for

Arithmetic, all from the two profiles of the same file:

| | run 6a40ca41 | run fd926a5f |
|---|---|---|
| fd1 "yours" in the profile table (µs) | 17.83 | 17.35 |
| profile sl_kernel + sl_merge | 10.7 + 2.5 = 13.2 | 11.0 + 2.5 = 13.5 |
| doc's "hole" (table value − kernels) | 4.63 | 3.85 |
| judge's own net: `median_raw_ns − overhead_ns` | 21.984 − 3.744 = **18.24** | 22.256 − 4.352 = **17.90** |
| net − kernels | **5.04** | **4.40** |

The doc's 4.63 vs 3.85 is an artifact of how the profile table is built, and this is worth knowing before anyone
prices a "hole": the judge does **not** subtract a constant. `median_ns` (the "yours µs" column) is back-solved as
`baseline_ns / paired_ratio` (`h200/replica_core.py:627-637`), and `overhead_ns = 2*one - two` is re-measured per shape
(3744-4224 ns across run 1's 12 shapes, 3680-4384 across run 2's; the JSON's `replay_overhead` block). Computed the way
the judge compares (`(b−ov)/(o−ov)` per iteration), the gap is **stable at 4.4-5.0 µs**, not 3.85-4.63.

And that 5 µs is already documented: `DESIGN_r9_roofline.md` lines 102-104 — "The full d1 profile (warm L2) is 13.1 us
against 18.0 on the judge. The 20.8 MB cache fits in the 60 MB L2, so the profile hides about 5 us of cold-DRAM time on
B1 full. Profile kernel times on B1 full shapes are not the judge's times." It is already inside the 9.16 µs floor
(20.5 MB / 3.74 TB/s = 5.5 µs). The same signature, net of `ov`: sd1 +1.04/+1.26, sd16 +1.78/+2.53, sd32 +1.90/+2.39,
sv16 +2.24/+2.33; and absent on the 327-655 MB shapes (fd16 +0.2, fd32 −2.6).

Hypothesis (a) is also geometrically impossible: `('sl',(2,0,8,132))` -> `_sl_geom` gives smem = 81920 + 2048 = 82 KiB ->
**2 CTAs/SM**, grid 264 CTAs on 132 SMs = **exactly one wave**. (b) is refuted by the merge code above. (c) is not ours
to recover: the launch cost is already modelled by the judge's `ov`, which is subtracted from both sides.

Corrected: 0%, and the only defensible residual is "one fewer kernel node" (Opus's merge/fusion work), worth <=0.4%.
Drop as a diagnostic — the diagnosis exists.

### IDEA 9 — geometry re-sweep: the one item that is clean

Verified: the sliding table is literally commented "r3 frozen sliding entries" (row 3138), `_sl_geom` caches by
`(dev,length,window,max_tok,ns,pad,nw,ncl,push)`, and the kernel has gained push, PTW, the compact loop and 16-warp
verify since. The B1 observation is right: 16 CTAs, `nt=4`, 8 warps -> warps 4-7 issue no copy.

Caveats: `nt=4` with NS=8 would give 8 tiles/CTA over 8 warps (better issue balance) but halves the CTA count; NS=32 needs
non-portable cluster size (`cudaFuncAttributeNonPortableClusterSizeAllowed` is already set for ns>8, row 2672-2676) and
`sl_clusters` must return >0. Full d1's `ncl` sweep is already **R12 agenda item 3** and the sliding cluster variants are
in agenda item 2, so this is scheduling, not novelty. Gain +0.3-1.1%, P2, H200 lab, `okc check` for the winner only.

### IDEA 10 — SL one-time phases: the STAMPs have been read

Verified: `SL_PROF`/`STAMP(i)` exist at row 1853-1866 with 12 stamps in the kernel (2115-2533) — true. But "never read"
is false: NOTES 57-58 reports "the R4 stamps show ~0.6-1.0 us of unexplained time in the one-time phases (tiles 1.0 us
for ONE tile per warp, epilogue 1.3 us for 8 threads' merge)", and the R12 agenda item 1 already carries the sd1 budget
in detail: "the ~3.7 us after the K/V landing: tile 1.05 + in-CTA merge 0.5 + push 0.3 + final merge / norm / gate /
store 1.2 us that the SASS does not explain", with the exact next step ("if the epilogue is mostly one wait, restructure
it").

So the idea is a re-derivation of an assigned item: P2, venue = agenda item 1's `ncu --import-source` run, not a new
`STAMP` build. The epilogue guess ("R=16 rows over 8 warps = 2 rows/warp") is testable and plausible; the "full unroll
for nt<=8" guess is not (the loop bound is already `warp + NW*u < nt`, so unrolling does not remove iterations).
Corrected +0.4-0.8% (sd1 -0.35, sd16 -0.5, sd32 -0.7, fd1 -0.5 is the doc's own, and it is within what the R12 budget
attributes).

### IDEA 11 — WV9 5 stages + 3 V^T slots: the coupling story is refuted by its own citation

The premise ("consumers wait 2,928 cycles against 2,175 active") is **NLD1** PROF (NOTES 1118-1120) — the config that
loses 2x bandwidth and is not shipped. The shipped TU config is NLD2 + TS+DS+TR+LD (VAR 15136), where the measured
statement is different: "the ring now binds: with the consumers doing nothing (diagLVT) the kernel is only 9-12% faster,
and the transposer adds ~nothing on top of the ring (diagLO ~= diagLVT)" (NOTES 262-265). `diagLO == diagLVT` is exactly
the evidence that the producer/consumer *coupling* the idea wants to break is not there; the ring alone needs 98.9 µs at
fv16, so no buffer depth can take the kernel below that (ceiling = 111.0 - 98.9 = 12.1 µs, 10.9%).

The doc reads "LOADONLY NLD2 3.87-3.93 TB/s faster than the kernel" as coupling; the honest reading is that the in-situ
ring (3.31-3.5 TB/s) is 18.6% below the free-running ring and nobody has shown why (see IDEA 1). Also "V^T does not need
the same depth" needs a check: DESIGN_r9 line 78 puts ST4+Q+PT+barriers at 211 KB of 227, a BN128 K/V stage is 32 KB
(K+Vraw) and a V^T slot 16 KB, so 5 stages + 3 slots = 160+48 = 208 KB before Q, page table and barriers — at the limit
at best, not "inside the same 216 KB".

Corrected +0.2-0.4%, P3, and only after the Q-prologue/epilogue diagnostic.

### IDEA 12 — sliding-verify route sweep: measured, and it lost

Verified: sv1 is `('wv',(33,3))` (row 3138) and the profile is `wv_kernel<true,true>` 6.1 + `wv_merge` 2.6 — so "B1 is
off the old `wv` kernel" is right. But the sweep has been run:
`NOTES 1501-1502`: "sliding v1 (10.1 us = wv /d/f s33 6.1 + wv_merge 2.6; **WV9 variants lose 0.85-0.90x even with
_pre_r**): a one-node design remains the only big lever; the **CLM attempt (WV9 + cluster merge) was 1.9x slower**".
And `NOTES 541`: "WV sliding: sB1 s33/d/f 13.89 vs **SL n8/c4 15.90-16.13** (WV wins ... 1 tile per CTA at B1 hides it)".
The claim "B8/B16/B24/B32/B40 were compared ... B1 was never in that sweep" is true only of the r10 lab (`41c942ba`);
B1 was swept at r4/r8 and WV won.

"B1 is the highest-sensitivity untested shape" is therefore false, and the +2.1% is not available. What *is* untested is
SL's 16-warp verify variant at B1 — put it in IDEA 9's geometry sweep for one row, do not fund it as a workstream.

### IDEA 13 — two-level merge: the chain is already parallel

`sl_merge` (row 2552-2580): 256 threads, `pg=tid>>3` = 32 groups, `c = pg + 32u`, `u < MG_MAXP = 6`, fully unrolled and
predicated, so `ncl=132` is 32-wide x 5-deep with **all six loads issued before the first use** = one DRAM round trip.
`wv_merge` is identical in shape (row 4323-4345). There is no "132-long chain" to split into 32+5; the second level
already exists as the `red[32][8][10]` smem reduce. The only serial part is that reduce (32 steps by 8 threads), which
`merge_t` already replaces with a warp per row — the same finding as IDEA 4.

Corrected: 0 from "two-level"; the value is in routing `merge_t` (see IDEA 4). Note also that at the doc's own deltas the
model gives +1.33%, not the +0.8% it prints, so the line is internally inconsistent.

### IDEA 14 — ncl 132 -> 66: valid, already on the agenda, and 1 CTA/SM is a real risk

Verified: `('sl',(2,0,8,132))`, 264 CTAs, 82 KiB -> 2 CTAs/SM, one wave, 132 partials per row. `ncl=66` gives 132 CTAs =
**1 CTA/SM** (half the SMs idle as far as latency hiding goes) and 66 partials; the merge's read is already one round
trip, so the only gain is the tail and the partial count. The doc's "+0.4%" is plausible but optimistic; R12 agenda item
3 sweeps `n1/n2 x c33/c44/c88` and is the right venue. P3.

---

## Ranked shortlist (what I would actually run)

| rank | item | why now | gain | venue | cost |
|---|---|---|---|---|---|
| 1 | **`merge_t` at sv1 + fv1** (extend past 16 splits) | one edit; the fix is measured 1.9-2.8x at B16/B32; 5.2 µs of merge at fv1 is 29% of the shape | **+2.4%** | `okc check` | S |
| 2 | **fold `_pre_kernel_r` into WV9 (sliding only)** + PDL variant for full | 3.0 µs of a 15.2 µs shape is fully serial; agenda item 4 already frames it | +0.8-1.0% | H200 lab, then check | M |
| 3 | **R12 agenda item 1 + 2** (sd1 `ncu --import-source`, swap-AB/cluster variants) | the only place with 2-4 µs of unexplained small-shape time; covers IDEAS 9/10 | +1.0-1.9% (if the epilogue moves) | H200 lab | S |
| 4 | **PIPE on r12_b for sliding decode** (IDEA 7, correctly scoped) | already built and checked; only the route row is missing | +0.3-0.6% on top of r12_b | `okc check` on `cand_r12_frozen_b.py` | S |
| 5 | **C1 residual** (fd16/fd32 at 98% of floor) + one producer diagnostic | 1.6% of the score sits in these 2 shapes (0.8% each); the diagnostic answers IDEA 1/11 in one run | +0.5% | H200 lab | S |
| 6 | **full d1 config sweep** (agenda item 3; covers IDEA 14) | one line + a sweep, composes with the merge work | +0.2-0.4% | H200 lab | S |

Stacked (1+2+3+5, conservative): **+4.2%**; with 4 and 6, **+4.98% -> 2.23x**. That is still short of rank 2 (2.9969)
and rank 1 (3.0316) — and, notably, both of those are within 1.4% of the 2.989 floor, so the top of the board is already
pinned at the DESIGN_r9 cost model, exactly as the doc's framing fact #2 says.

## Dropped (with reason)

- **IDEA 1 as written (+9%)**: mechanism inverted (4x more issue slots per tile), 4.25 TB/s above the repo's 3.87-3.93
  measurement for 128-B gathers, issue not the binder, and the ceiling is +2.4%. Keep only the 18.6% in-situ-ring gap as
  a diagnostic.
- **IDEA 2 (+1.6%)**: LD already landed (528->432, +0.7-0.8%); the transposer binds next; remaining ~300 instructions.
- **IDEA 3 (+2.7%)**: prints its own refutation — 8x the per-CTA bytes (256 KiB at ~127-160 GB/s/SM = 1.6-2.0 µs) to
  save ~0.5-1.0 µs of gather; 16 SMs.
- **IDEA 6 (+1.4%)**: `u >= PTW` needs nt > 24; max nt on any scored shape is 11. Zero. Per-thread registers.
- **IDEA 8 (+1.1%)**: it is the warm-L2 cold-DRAM gap (5.0 µs net of the judge's own `ov`, stable across both runs),
  which DESIGN_r9 already prices into the 9.16 µs floor; and 264 CTAs at 2/SM is one wave, so (a) is impossible.
- **IDEA 12 (+2.1%)**: WV9 0.85-0.90x at sv1, SL 15.90-16.13 vs WV 13.89 at sB1, CLM 1.9x slower.
- **IDEA 13 (+0.8%)**: `sl_merge`/`wv_merge` are already 32-wide with all partials in flight; only the 32-step smem
  reduce is serial, and that is `merge_t`'s job.
- **IDEA 4 as written**: both halves measured worse (s17 +2.5 µs; CLM 1.9x). Its *target* is the best item on the list —
  replace the mechanism with the `merge_t` port and it becomes shortlist #1.
- **IDEA 11 as a plan for tomorrow**: premise is NLD1 PROF, `diagLO == diagLVT` refutes the coupling, and ST5+Vt3 is
  208 KB before Q/page-table/barriers against 211 KB for ST4+Q — a re-layout at the 227 KB limit, not a knob.
- **Long shots L3/L5**: L3 assumes a second wave at sd32, but 224 CTAs is exactly the 32 co-resident clusters of 7;
  L5's `scheduler_metadata` is already `None` on the non-FA3 routes and is an input read, not a kernel gain.

## Answers to the specific questions

**(a) Is the "no TMA" claim right, is `cp.async.bulk` worth +9%, and is the full-shape path load-issue-limited?**

- No-TMA: **yes** (0 hits for `bulk`/`tensormap`/`multicast`; only `cp.async.cg` 16 B, `cp.async.mbarrier.arrive.noinc`,
  `prefetch.global.L2`). `mbar_expect_tx` exists but only for the push merge. Detail: the file uses `.cg`, not `.ca`.
- +9%: **no.** The instruction-count premise is backwards (16 warp `cp.async16` per 8 KiB tile today = 512 B per
  instruction; 64 bulk ops per tile would be 4x the slots), issue is 57% *utilisation* with no saturated pipe, and the
  required 4.25 TB/s is above the measured 3.87-3.93 (LOADONLY/LOADVT BN128 NLD2) and the 3.60 C1 achieves on the same
  pool. Ceiling with a free producer at the existing rate: **+2.4%**; realistic **+0.5-1.2%**.
- Load-issue-limited? **No.** The full-shape path is limited by the DRAM gather rate: C1 fd16/fd32 are at 3.47/3.55 TB/s
  = 93-95% of the 3.74 floor rate and 98% of the practical floor; WV9's ring alone (`diagLO`) needs 98.9/180.3 µs of the
  111.0/197.8 µs kernel, so the entire consumer+transposer side is 11%/9%. The one open question is why the in-situ ring
  (3.31-3.5 TB/s) is 18.6% below the free-running ring — a diagnostic, not a TMA rewrite.

**(b) Is "all 12 shapes at DESIGN_r9 floors = 2.989x" right?**

- **Yes for the cited run**: 2.9891 with `6a40ca41`'s SGLang µs (2.989 rounded), and the per-shape gain weights
  behind the table reproduce exactly. With the second scored run's SGLang µs it is **2.9704** — the SGLang baseline moves
  the number by ~0.6%, so quote "~2.97-2.99" and keep the ±1.5% CI in view. The board itself is pinned there: rank 1 =
  3.0316 (+1.42%), rank 2 = 2.9969 (+0.26%).
- One error in the same paragraph: "or the B1 latency shapes ~4% under it" is ~2x off. Taking all four B1 shapes 4% under
  their floors is worth ~0.6%; the equivalent of +1.42% is **~8.6% under** (or all shapes 1.4% under, which is right).

**(c) Are IDEAS 2/4/7/10 cheap and untried?**

- **2: not untried.** LD (loader 32-bit offsets, 528->432) is in this very row; measured +0.7-0.8% alone, +0.6-0.9% on top
  of TS+DS. Cheap (S) but the census is stale and the role that binds next is the transposer.
- **4: not untried, either half.** s17 measured +2.5 µs worse; the in-cluster merge (CLM) measured 1.9x slower; the merge
  is already 32-wide with all partials in flight. The *useful* version is a different edit (route `merge_t`), which is
  cheap but is not what the idea says.
- **7: not in this file.** PIPE lives in `cand_r12_frozen_b.py` (mk_sl12.py) and is routed only at full decode B1; porting
  it to sliding decode is M (port + `r12/san_pipe.sh` on sm_90a), not S, and r12_b is already +1.07% over the priced row.
- **10: not unread.** The `STAMP`s were read in R4 (NOTES 57-58), and R12 agenda item 1 already holds the sd1 budget
  (tile 1.05 + in-CTA merge 0.5 + push 0.3 + final 1.2 of ~3.7 µs). The remaining work is a real rewrite but it is a
  re-derivation of an assigned item; the unroll guess is not supported (the loop bound is data-dependent).

**(d) Is the "full d1 4.63 µs hole" real, and what explains it?**

- **Not as a hole, and the 4.63 is the wrong quantity.** The profile's "yours" column is not `raw − constant`: it is
  `baseline_ns / paired_ratio` (`h200/replica_core.py:627-637`) and `overhead_ns = 2*one − two` is re-measured per
  shape (3680-4384 ns here), so `table − kernels` mixes the overhead estimate with the ratio normalisation — which is
  why the doc gets 4.63 in one run and 3.85 in the other although the kernel rows are identical. Done the judge's way
  (`median_raw_ns − overhead_ns`): fd1 is 18.24 − 13.2 = **5.04 µs** (run 1) and 17.90 − 13.5 = **4.40** (run 2).
- Why: the 20.5 MB cache fits in the 50 MB L2, so the profiled kernel runs warm and the judge runs cold —
  `DESIGN_r9_roofline.md` 102-104 says this in as many words ("hides about 5 us of cold-DRAM time on B1 full ... profile
  kernel times on B1 full shapes are not the judge's times"), and the same warm-L2 signature, net of `ov`, appears on
  sd1 (+1.0/+1.3), sd16 (+1.8/+2.5), sd32 (+1.9/+2.4), sv16 (+2.2/+2.3) while it is absent on the 327-655 MB shapes
  (fd16 +0.2, fd32 −2.6). The 36 KB SL kernel's cold i-cache (NOTES 54-57) is part of it.
- Hypothesis (a) is impossible: `('sl',(2,0,8,132))` -> 82 KiB -> 2 CTAs/SM -> 264 CTAs = exactly one wave (132 clusters of
  2 co-resident). (b) is refuted by `sl_merge`'s 32-group one-round-trip code. (c) is not recoverable by us: the launch
  cost is already modelled by the judge's `ov`, which is subtracted from both sides — which is also why the "4.63" moved
  with the run.

## Errata (small, but they will be re-used)

1. "cp.async.ca" -> the file uses `.cg` (row 479).
2. "262 144 B per request" is **one** tensor; the two tensors are 512 KiB (the doc's own floor model uses 512 KiB).
3. "sliding decode B32 runs at 1.47 TB/s; full d1 at 1.9 TB/s" are kernel-only rates; the scored rates are 1.26 and 1.15.
   The "latency/issue shape" conclusion survives, the numbers as written do not.
4. "one 128-row tile is 16 KiB" is true only of WV9 BN128; C1 and SL tiles are 32 rows = 4 KiB (K only) / 8 KiB (K+V).
5. IDEA 13's printed +0.8% is inconsistent with its own deltas (+1.33% in the judge model).
6. The summary's "2.51x (+18%)" caps at 2.73x at 100% credit; my per-idea corrections put the honest range at **+3-5%**
   (+0.4-0.5% of which is already banked in `cand_r12_frozen_b.py`).

## What checked out (so the next reader can trust the rest)

- Judge model and `score_us` reproduced to 4 digits; all per-shape `%/µs`, "µs for +1%" (within rounding) and the
  "share of remaining gap" column are exact.
- The no-TMA grep, the `('sl',(16,0))` / `('sl',(2,0,8,132))` / `('wv',(33,3))` / `('wv',(132,1))` table rows, the
  `_sl_geom` smem/occupancy arithmetic, `MG_MAXP = 6`, `PTW = 3`, `merge_t`'s 16-split limit, `wv_merge`'s 8-thread
  32-step smem reduce, `sl_merge`/`wv_merge`'s PDL wait placement, and the r12 PIPE being present only in
  `cand_r12_frozen_b.py`.
- The framing that the leaderboard top is pinned at the floor estimate (3.0316 / 2.9969 vs 2.989) and that the floors
  themselves must fall — that part of the framing is correct and is the most useful thing in the list.
