# Verify — `IDEAS_attention_2026-10-27.md`

Reviewer pass over the 14 ideas and 5 long shots. Read-only except this file. Baseline is `cand_r11_frozen_b.py`, judge run `6a40ca411b9549c4`, speedup **2.1278×** (recomputed from the 12 scored µs and TASK weights: 2.1277×). Leader in `dev/research/ideas/lb_muse_attention_decode.json` is **3.0316×**.

A second checked file already exists: `cand_r12_frozen_b.py`, check `e36e6783`, **2.1505×**. Its diff vs r11 is push-merge on sliding and full decode B1, plus SL PIPE only at full decode B1 with `ncl=66` (`NOTES.md` lines 39–40). Per-shape, sliding d1 7.32 → 6.84 µs and full d1 17.83 → 17.03 µs; the other ten shapes are flat. Anything below that only repeats r12 should be scored against 2.150×, not 2.128×.

## What is solid

The geomean machinery is right. Weights are 46/16, six loads, `%/µs = 100 * weight / load_time / 6`, and “µs for +1%” is the finite 1% step (sliding d1: 0.784 µs). Recomputed `%/µs` matches the table to three digits.

`DESIGN_r9_roofline.md` practical floors, applied to **this** run’s SGLang times, give **2.989×**. Confirmed (2.98913×). Hitting the leader’s 3.0316× means those floors have to be **1.40%** lower, uniformly. The share-of-gap column (16.7%, 24.1%, 14.1%, …) matches the log-share of the gap from today’s times to those practical floors. The column headed “floor” is the judge SOL (0.11, 4.27, 63.18, …), not the practical floor (3.84, 9.16, 92.6, …). The shares were not computed from that column.

Each idea’s stated “+X%” matches its own assumed µs deltas. The deltas are the part that does not survive.

Profile rows used below match `profiles/cand_r11_frozen_b.6a40ca411b9549c4.txt`. Routes in `_TABLE` (`cand_r11_frozen_b.py:3138–3144`) match the profile kernels. `fence.proxy.async` is called on the WV9 consumer path at line 6329, under `if (!NOFC)`. NOFC was rejected (`NOTES.md` line 43). Merge kernels call `griddepcontrol.wait` before partial loads (lines 2566, 4321, 5306, 6693, 7068, 7143). `reference.py`: E4M3 queries, `CACHE_TOL = 8e-2`, bound `2.5 * e4m3 + 0.015` clamped to `[0.03, 0.15]`.

## Framing corrections

- Sliding KV is `2048 * 2 * 64 * 2 = 524288` bytes = 512 KiB. The parenthetical “= 262144 B” drops a factor of two.
- “Sliding decode B32 at 1.47 TB/s” uses the profile kernel time (11.4 µs), not the scored 13.34 µs (1.26 TB/s). “Full d1 at 1.9 TB/s” is `sl_kernel` alone (10.7 µs). The scored 17.83 µs is 1.15 TB/s on the same 20.48 MB.
- B1 full SOL 4.27 µs is exactly `80000 * 256 / 4.8 TB/s`. Full d16/d32 SOL is 63.18 / 126.35 µs, not the idea’s 68.3 / 136.5. Agentic batches are ~14.8 and ~29.6 full-length contexts, not 16 and 32. Quoting 3.47 / 3.55 / 3.08 / 3.36 TB/s uses `B * 80000` bytes against the scored time. SOL-implied bytes give **3.21 / 3.28 / 2.86 / 3.12 TB/s**.
- The measured 128-byte gather ceiling in `DESIGN_r9_roofline.md` is **3.74 TB/s**, not the 4.8 TB/s chip peak. R9-1 LOADONLY with two loader warps reached 3.93 TB/s and then stopped; four loaders made 4.01. A target of 4.25 TB/s is above both.
- SL copies are `cp.async.cg.shared.global` (line 1872), not `cp.async.ca`.

## Per idea

### IDEA 1 — 1-D `cp.async.bulk` — PARTLY

**Verified.** `cand_r11_frozen_b.py` has no `cp.async.bulk`, no `CUtensorMap`, no tensor-map TMA. `NOTES.md:312` does say a TMA-gathered K path is open for WV9, and that it would also remove the consumer fence.

**Wrong.** “Not tried on real hardware” and “r4 `/t` was emulation only”. `/t` is per-row TMA with `SWIZZLE_128B` (`NOTES.md:571–572`). On the H200, r7 lab `4bb66d03a9734cba` measured **`/t` 2.1× slower** than the cp.async path (`NOTES.md:912`). Emulation had already shown ~3×. That is the same per-row TMA shape as this idea, including the swizzle the consumers need. A raw 1-D bulk that writes linear smem still requires the consumer rewrite the idea calls option (b); the swizzled form, which avoids that rewrite, already lost on H200.

The +9.0% arithmetic (77.1 / 154.2 / 91.5 / 169.0 µs → 2.319×) is internally correct and physically unsupported. C1 is already at the gather ceiling the roofline measured. Moving the idea’s own 3.47/3.55 TB/s figures up to 3.74 TB/s, and leaving verify alone, is **+1.7%**, and that assumes TMA beats a path that already lost at 2.1×. Verify rows in the idea’s table are not at 4.25 TB/s either (91.5 µs on 327.7 MB is 3.58 TB/s).

**Corrected gain:** 0 to +0.5%, with a real chance of a regression. **Priority:** P3. **Venue:** do not spend an `okc check` or tomorrow’s session. **Owner:** none.

### IDEA 2 — WV9 loader 522 → ~120 — PARTLY

The rental census (522 instr, 32 `LDGSTS`, ~490 address math; pipes XU 43 / ALU 48 / FMA 23 / LSU 19 / tensor 21 / issue 57%) is `NOTES.md:105–110` and is pre-R11. The same R11 section, line 134, says **loader 528 → 432 (LD)**. LD is in this file (`cand_r11_frozen_b.py:6069–6084`) and is on the scored configs (VAR 15136, 14848, 4864 all set bit 4096). “Loader 522 untouched” and “LD touched the transposer only” are false. `r11/tr_addr_check.py` checks the transposer, not this loop.

R11-1 also showed that deleting instructions off the critical chain made the kernel slower (DR/LZ, −2 to −3%). After LD the ring is the binder and already ~3.5 TB/s (`NOTES.md:311–312`, diagLO). Issue at 57% means the SM is not issue-saturated.

**Corrected gain:** +0.3 to +0.6% if a further cut hits the loader’s address chain and the ring is still issue-bound. Not +1.6%. **Priority:** P3. **Venue:** local sm_90a SASS count of the LD loop (CPU compile, no GPU, no wgmma run). H200 only if that count is still hundreds of address ops inside the per-tile loop. Not an `okc check`. **Owner:** no new owner.

### IDEA 3 — sliding d1 row-split, no cluster merge — PARTLY

Route `('sl', (16, 0))` is real (line 3138). `NS = cluster.num_blocks()`, key split `sp` of `NS * ncl`, and with R=16 and NS=16 each CTA’s merge owns one row (`r_lo` at line 2156) after every CTA has produced partials. The in-kernel DSMEM gather is real. A head-split that never builds partials was not in the r3/r4 cluster sweeps. Those sweeps changed `ncl` on the key-split, and `ncl>1` at sliding B1 lost to n16 (`NOTES.md` around the r4 in-sweep).

The −2.0 µs does not fall out of the stamps. `DESIGN_r9_roofline.md` §1.1: cluster barrier 3.84, DSMEM gather 4.35, store 5.38. The gather is ~0.5 µs. Norm, gate, and the store stay under a row-split. r12’s push already moved sliding d1 from 7.32 to 6.84 µs. R9 CLM (cluster DSMEM merge, still key-split) was **+24% to +120%** vs SL (`dev/research/ROUND9_REPORT.md`). That does not refute a true row-split, and it does say “delete the merge by adding a cluster” already lost.

L2 at “~2 TB/s” is a DRAM number. The 8 MiB replicate is the risk to measure, not a 4 µs tax to assume.

**Corrected gain:** +0.5 to +1.0% vs r11 (about −0.5 to −0.8 µs on sliding d1). Vs r12’s 6.84 µs, about **+0.4 to +0.8%**. **Priority:** P2. **Venue:** local sm_120 for correctness (plain `cp.async` + mma), then tomorrow’s H200 session against the r12 push route. Not an `okc check` first. **Owner:** Opus attention agent (small-batch / sliding fixed cost).

### IDEA 4 — verify B1 split count — PARTLY

Profile 6 and 7 are right: sliding v1 is `wv_kernel` 6.1 + `wv_merge` 2.6; full v1 is WV9 11.5 + `wv_merge` 5.2 + `_pre_kernel_r` 1.2, GPU busy 15.8. B16/B32 use `merge_t` / `merge_tu`. The 1.9–2.8× sentence in `NOTES.md:372` is **TU vs static split on mixed lengths**, not merge_t vs `wv_merge`.

Full v1’s table entry is `('wv9', (132, …))`, not 33. Only sliding v1 is `('wv', (33, 3))`.

Workspace is `nsplit * 128 * 64` floats plus lse (`line 4538`), i.e. **1.10 MB** at 33 splits and **4.39 MB** at 132. The “16 rows × 65 floats = 137 KB” uses decode’s 16 rows on a verify shape (8×16 = 128 rows). `wv_merge` loads `c = pg + 32*u` (`line 4327`), 32 partials per round. 33 splits is **2 rounds**, not a 33-step chain at 80 ns. 132 splits is 5 rounds. Cutting 33 → 8 removes one round, not 2.0 µs of a linear chain. The main kernel can get slower as each CTA’s tile count rises; the idea says this and then still books the full merge delta.

**Corrected gain:** +0.4 to +0.9% if a 33/17/9 sweep on sliding v1 drops kernel+merge by ≥0.4 µs. Full v1 is a separate, wider sweep and is more likely to lose on the kernel side. **Priority:** P2. **Venue:** H200 lab, forced route, kernel and merge printed separately. Local emulation only for correctness. **Owner:** Opus attention agent (split-KV merges).

### IDEA 5 — fold `_pre_kernel_r` into WV9 — ALREADY-TRIED

SL’s `nown` path is real: RMSNorm, RoPE, E4M3, cache store, then the smem tile after `wait_group 0` (lines 2209–2244). Scored sliding verify does not take that path; B16/B32 are WV9.

WV9 was given this. VAR bit 16 is **FUSE (no pre-kernel)** (`h200/candidates/attention_decode/round9/NOTE.md`). R9-1: FUSE added 2–6 µs on sliding verify (`NOTES.md:1124`). R9-3 (`2acd2b30`) tested FUSE again; `ROUND9_REPORT.md` says fusing did not help. The +1.9% books most of the pre-kernel’s GPU time as free (sv16 −2.2 of a 3.0 µs kernel) while the norm/RoPE/store work has to land on someone’s critical path, which is how FUSE lost.

**Corrected gain:** ~0, and the last measurement was negative. **Priority:** P3, do not restart. **Venue:** none. **Owner:** Opus attention agent, and only for the PDL overlap they already have, not a second fusion.

### IDEA 6 — `PTW` 3 → all tiles — WRONG

`PTW = 3` is real (line 2180). The in-loop `__ldg` runs only for `u >= PTW`. Tile index is `k = warp + NW*u` with `NW = 8`, so the first in-loop load is tile `warp+24`. Scored SL shapes never get there:

| shape | config | tiles / CTA |
|---|---|---|
| sliding d1 | ns 16, ncl 1, 64 tiles | 4 |
| sliding d16 | ns 6 | ~11 |
| sliding d32 | ns 7 | ~9 |
| full d1 | ns 2, ncl 132, 2500 tiles | ~9.5 |

The code comment says the loop path is for tiles past `NW * PTW`. On these four shapes every page-table load is already issued before any `cp.async`. Raising `PTW` changes nothing.

**Corrected gain:** 0. **Priority:** drop. **Venue:** none. **Owner:** none.

### IDEA 7 — SL `wait_group 0` → 1 — PARTLY

There is one `cp.async.commit_group` for every K/V tile (line 2206), then `wait_group 1` only so q-norm overlaps that group, then `wait_group 0` before the new-token store and the MMA (lines 2231–2244). Tiles are in flight together. The wait is the slowest tile, not “tile 1’s trip plus the last tile’s trip”.

At sliding d1 each active warp has one tile (`nt=4`, 8 warps, warps 4–7 never copy). There is no tile k+1 to overlap. d16/d32 are one or two tiles per warp.

R12 already added a real per-tile PIPE and routed it **only** at full d1. That check is the confounded 17.83 → 17.03 µs (push + ncl 66 + PIPE). Sliding was left on the old path on purpose.

**Corrected gain:** ~0 on sliding d1; the full-d1 piece is already inside r12. **Priority:** P3. **Venue:** the session’s existing PIPE sweep, not a new check. **Owner:** Opus attention agent / the r12 agenda.

### IDEA 8 — the 4.63 µs full-d1 hole — PARTLY

17.83 − (10.7 + 2.5) = 4.63 µs. Other shapes’ judge-minus-kernel gaps are 1.2–1.9 µs on the small SL rows. That arithmetic is right.

`DESIGN_r9_roofline.md:102–103` already attributes a 13.1 vs 18.0 µs gap on this same shape to a **warm profile vs cold DRAM**. The 20.5 MB working set fits in L2, so the profile hides about 5 µs. Today’s 4.63 µs is that gap again, not a 132-cluster scheduling hole. 132 clusters of 2 CTAs on 132 SMs is one wave if the cluster fits, which is the occupancy the kernel was tuned for. Hypothesis (a) is the weak one.

Half of 4.63 µs as overlapable idle time (+1.1%) is not supported. A real launch gap, the same size as the other shapes, is about 1 µs: **+0.4%**. `OVERHEAD_SWEEP` item 15 and dev-session item O4 already book the timeline.

**Corrected gain:** +0.4% if the timeline shows a launch gap; ~0 if it shows cold DRAM inside the kernels. **Priority:** P3 as a diagnostic already scheduled. **Venue:** tomorrow’s H200 session, item O4. Not an `okc check`. **Owner:** Opus attention agent (full-B1 gap).

### IDEA 9 — sliding decode geometry re-sweep — PARTLY

The table rows are the r3 ones, and the comment says so (line 3138). `_heuristic_sl` (lines 2869–2878) records the r3/r4 winners: n16 at B1, n6 at B16, n7 at B32, because only 30/32/39 clusters of 8/7/6 are co-resident. r4’s in-sweep had n16, n8, and n16/c2 within a few tenths of a microsecond, and `ncl>1` lost. r12 did not move sliding d16/d32 (9.45 → 9.40, 13.34 → 13.21).

“Half the warps never copy” at B1 is true (`nt=4`, `NW=8`) and is not fixed by picking NS=8 vs 32 without a row-split (idea 3). A 10-point sweep can still find a tenth of a microsecond. It will not find the assumed 0.5–0.9 µs on all three shapes.

**Corrected gain:** +0.2%. **Priority:** P3. **Venue:** one extra point inside the session’s existing full-d1 sweep, not its own `okc check`. **Owner:** Opus attention agent.

### IDEA 10 — SL SASS and one-time phases — PARTLY

`NOTES.md:58` is in the **R12** section. It cites **R4 stamps of the SL kernel** (“tiles 1.0 µs for ONE tile per warp, epilogue 1.3 µs”). The idea’s “tried before” line says those lines are an R11 WV9 measurement. They are not. The mechanism paragraph quotes them correctly; the history sentence contradicts the quote.

`STAMP` is `#ifdef SL_PROF` (lines 1856–1867). The board build’s cflags are `-O3` and the arch gencode only (lines 2806–2809). The board binary does not emit stamps. R4 already published the phase breakdown (`DESIGN_r9_roofline.md` §1.1). Tomorrow’s agenda item 1 is ncu of this exact kernel. R12-1’s hypothesis was that the 0.6–1.0 µs is instruction-fetch, to be decided by cold vs code-warm, not by unrolling.

**Corrected gain:** unknown until that ncu; do not book +1.0%. **Priority:** P3, already scheduled. **Venue:** H200 ncu in the session agenda, not a new kernel. **Owner:** Opus attention agent.

### IDEA 11 — 5 K/V stages + 3 V^T slots — ALREADY-TRIED

The 2,928-cycle consumer wait is **PROF NLD1** (`NOTES.md:1119`). After two loader warps, NLD2 PROF is **wait 364**, softmax+pack 1,733 (`NOTES.md:1168–1171`). The ring-only numbers (LOADONLY NLD2 3.93, LOADVT NLD2 3.87, NLD1 2.07, ST3 NLD1 2.19, NLD4 4.01) are real and they are why NLD2 shipped. They are also why R9’s own next sentence says the consumers bind and the ring is the wrong lever.

VTR, VAR 64, is exactly “V^T in its own ring of 3 slots, K/V-raw released after QK, BN128 ST5 + 3 V^T slots = 216 KB” (`NOTES.md:1151–1152`). It was in R9-3. The pre-registered hypothesis was “VTR ~0 now that consumers bind” (`NOTES.md:1231`). The round report says VTR did not help. TS has since taken the smem that budget assumed: “more ring depth needs smem (TS uses 217.8 KB)” (`NOTES.md:312`).

**Corrected gain:** ~0. **Priority:** drop. **Venue:** none. **Owner:** none.

### IDEA 12 — re-sweep sliding-verify routes — PARTLY

Sliding v1 really is the old `wv` kernel, `('wv', (33, 3))`, and `_choice0`’s B16–40 block does not cover B1 (line 3215). That part is stale-looking and was re-measured anyway.

R9-2: best WV9 at sliding v1 was 16.5 µs vs the WV route at 13.5 µs (`NOTES.md:1164`). R10-5 `ff0698ab`: “**B1 WV9 still loses (x0.85–0.90)**” (`NOTES.md:1444`), in the same paragraph as “B8 x1.025 (keep SL)”. “B1 was never in that sweep” is false. WV9-for-B1 and SL-vs-WV9 at B8+ are known losses. The only unmeasured slice is the split count inside the current `wv` kernel, which is idea 4.

**Corrected gain:** 0 for a kernel swap. The split-count slice is idea 4’s +0.4–0.9%. **Priority:** drop the route sweep; keep the split sweep under idea 4. **Venue:** none of its own. **Owner:** Opus attention agent.

### IDEA 13 — two-level merge — PARTLY

`sl_merge` 2.5, `merge_t` 2.3/2.4, `merge_tu` 10.5/11.7 match the profile. merge_t changed the thread map, not the reduction depth. A two-level tree has not been built.

“Linear in the partial count, so two-level is ~4×” does not match `wv_merge`’s 32-wide rounds. `merge_tu` is partly hidden: full v16 sums to 114.8 µs with GPU busy 109.2; full v32 busy 195.6 vs sum 203.8. NOTES put the exposed `merge_tu` tail near 5 µs. A second workspace round trip spends some of that.

**Corrected gain:** +0.2 to +0.4% if the exposed tail is actually a long chain. **Priority:** P3. **Venue:** H200 only as part of the merge work already running. **Owner:** Opus attention agent (split-KV merges).

### IDEA 14 — full d1 `ncl` 132 → 66 — ALREADY-TRIED

The r11 route is `('sl', (2, 0, 8, 132))`. r12’s checked config is `(2, 0, 8, 66, 1, 1)`: ncl 66, push, PIPE. Full d1 moved 17.83 → 17.03 µs inside a three-way change. Booking another −1.0 µs on top of r11 double-counts that. The session agenda already says the PIPE sweep was only six points and should be finished. Isolated ncl, on top of r12, is inside that sweep, not a new idea.

**Corrected gain:** ~0 beyond r12 until that sweep says otherwise. The confounded r12 delta is +0.4% of the r11 score and is already banked. **Priority:** P3, do not duplicate. **Venue:** the session’s six-point sweep. **Owner:** Opus attention agent.

### Long shots

- **L1, 2-D TMA.** Same H200 result as idea 1: `/t` was 2.1× slower. The “emulation says nothing about H200” sentence is false. Drop.
- **L2, warp-specialized SL.** Real, and high effort. Idea 7’s PIPE is the cheap version and does not pay at sliding d1. R12’s swap-AB tile is the session’s actual SL experiment. Drop as a separate kernel.
- **L3, L2 prefetch of the second wave.** The +2..+6 µs loss is real (`dev/h200_lab/RESULTS.md`): a side-stream `cp.async.bulk.prefetch.L2` of the **next GEMM’s weights** during attention, not a KV-window prefetch inside this kernel. Same instruction, different traffic, and it hurt. 224 CTAs at sliding d32 is `32 requests * ns 7 = 224`, yes. Do not schedule.
- **L4, persistent megakernel.** Decode-layer already measured one: `h200/notes/decode_layer_lab_r7.md`, persistent grid slower by 8 µs. Root `NOTES.md` also records a persistent megakernel 2 µs slower. “Tried only on MoE/bf16” understates it. It does not shorten the B1 trip chain. Drop.
- **L5, `scheduler_metadata`.** TASK.md: set on full decode, `None` on sliding and verify, and non-FA3 kernels may ignore it. Reading it inside `kernel_fn` is legal. It does not change a kernel’s bytes or issue. Not a backlog item.

## Rules

No idea as written moves work into `prepare`, caches across calls, or lowers precision. Idea 3 re-reads bytes from several CTAs; the output math can stay identical. Idea 5’s hazard is cross-CTA visibility of the new cache rows, which is a correctness bug if the wait is removed while a producer kernel still exists. Fusing so the producer kernel is gone is legal and was already slower. The consumer `fence.proxy.async` stays; idea 1’s “TMA also removes the fence” (`NOTES.md:268–312`) is exactly the change NOFC was not allowed to make without a new K path, and that path lost when it was tried as `/t`.

## Ranked shortlist

Nothing here is a P1, and nothing here should spend an `okc check` before the H200 session. r12 at 2.150× is the number to beat. The three items below, if they all land, are about **+1.0 to +2.0% on top of r12** (~2.17–2.19×). That is far from 2.989× and from the leader.

1. **Idea 4, sliding verify B1 split count only** (33 / 17 / 9 on the current `wv` kernel). P2. Corrected **+0.4 to +0.9%**. H200 lab, kernel and merge timed separately. Kill unless kernel+merge drops by ≥0.4 µs. Owner: Opus attention agent. Full v1 stays at 132 splits until that result exists.
2. **Idea 3, sliding d1 row-split**, control = r12 push (6.84 µs), not r11. P2. Corrected **+0.4 to +0.8% vs r12**. Local sm_120 correctness, then H200. Owner: Opus attention agent.
3. **Idea 2, loader SASS count only.** P3. Local sm_90a `cuobjdump` of the LD loop. A rewrite is in scope only if the per-tile count is still dominated by address math. Corrected ceiling **+0.3 to +0.6%**. No new owner.

Already on tomorrow’s agenda, so not new work: idea 8’s timeline (session O4), idea 10’s sliding-d1 ncu (NOTES agenda item 1), idea 14 / idea 7’s full-d1 PIPE sweep (agenda item 3).

## Dropped

| idea | why |
|---|---|
| 1, L1 | Per-row TMA lost 2.1× on H200 (r7 `4bb66d03`). 4.25 TB/s is above the 3.74 gather ceiling. The “no bulk copy in this file” fact is true and is not a reason to build it. |
| 5 | FUSE (no pre-kernel) was judged in R9-1 and R9-3 and did not help. Opus already owns the PDL variant. |
| 6 | `PTW=3` already covers every scored SL shape. The in-loop miss never runs. |
| 7 | The two-trip story is wrong; sliding d1 has one tile per warp. Full-d1 PIPE is inside r12. |
| 9 | r3/r4 sweeps were flat; r12 did not move d16/d32. Not worth a 10-point run. |
| 11 | VTR ST5 + 3 V^T slots ran in R9-3 and did not help. The 2,928-cycle wait is the old NLD1 profile. TS already uses 217.8 KB. |
| 12 | WV9 at sliding B1 lost by 10–20% (R9-2, R10-5 `ff0698ab`). The split-count slice is idea 4. |
| 13 | Opus’s merge work. The 4× claim needs a serial chain the merge does not have. |
| 14 | r12 already runs ncl 66 + push + PIPE. Finish the existing six-point sweep; do not open a second one. |
| L2 | Second kernel. PIPE and r12’s swap-AB tile are the cheap experiments, and PIPE does not pay at d1. |
| L3 | Prefetch of the next GEMM during attention cost +2..+6 µs. Do not retry the instruction on a new address. |
| L4 | Persistent megakernel lost on decode-layer (−8 µs) and does not cut the B1 trip chain. |
| L5 | Legal to read, and it does not change the timed kernels. |

Ideas 8 and 10 are not dropped as facts: the 4.63 µs gap is real, and the SL tail is real. They are dropped as new backlog because the session already measures both, and neither supports the gain written next to it.
