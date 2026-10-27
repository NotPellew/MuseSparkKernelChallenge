# Ideas — `muse_attention_decode` (2026-10-27)

Board row: `cand_r11_frozen_b.py`, judge 2.1278x (rank 111), leader 3.032x.
Scored run `6a40ca411b9549c4`, profile `problems/attention_decode/profiles/cand_r11_frozen_b.6a40ca411b9549c4.txt`.
Everything below is a **proposal**: nothing here has been run. Estimates are geomean gains on today's
board row (the same scoring model the judge uses: per-load sum of shape time x weight, geomean over the six
loads), computed from the judge µs below.

Two hard framing facts that decided the ranking:

1. **The bytes are not the problem on the shapes that matter.** Sliding shapes move 512 KiB per request
   (2048 tok x 2 kv heads x 64 dim x 2 tensors x 1 B = 262 144 B) and take 7.3–18.2 µs for a 0.11–3.7 µs floor.
   Sliding decode B32 runs at 1.47 TB/s of DRAM; full d1 at 1.9 TB/s. These are *latency/issue* shapes.
   Only full d16/d32 (C1) and full v16/v32 (WV9) are near bandwidth: 3.47, 3.55, 3.08, 3.36 TB/s of a 4.8 TB/s peak.
2. **The practical floor (DESIGN_r9) is 2.989x, not 3.03x.** Reaching *every* practical floor is not enough;
   the floors themselves have to fall. Conversely, the leader's 3.032 needs all shapes ~1.4% under the
   current floor estimate (or the B1 latency shapes ~4% under it). So the big wins are the ones that
   attack the *assumed* limits: number of dependent DRAM trips, split/merge cost, and per-tile instruction issue.

## Per-shape sensitivity (geomean % per µs saved)

| shape | ours µs | SGLang µs | floor | %/µs | µs for +1% | share of remaining gap to practical floor |
|---|---|---|---|---|---|---|
| sliding d1 | 7.32 | 20.75 | 0.11 | **1.233** | 0.78 | 16.7% |
| sliding v1 | 10.00 | 22.69 | 0.12 | **1.030** | 0.94 | 24.1% |
| full d1 | 17.83 | 31.04 | 4.27 | **0.429** | 2.25 | 14.1% |
| sliding d16 | 9.45 | 26.66 | 1.65 | 0.394 | 2.45 | 4.8% |
| full v1 | 17.79 | 35.87 | 4.28 | 0.358 | 2.70 | 10.8% |
| sliding v16 | 15.17 | 29.18 | 1.86 | 0.319 | 3.03 | 10.2% |
| sliding d32 | 13.34 | 30.94 | 3.29 | 0.215 | 4.50 | 3.4% |
| sliding v32 | 18.18 | 34.51 | 3.72 | 0.194 | 4.98 | 6.1% |
| full d16 | 94.40 | 200.58 | 63.18 | 0.137 | 7.05 | 0.8% |
| full v16 | 106.46 | 204.59 | 63.39 | 0.111 | 8.70 | 5.2% |
| full d32 | 184.77 | 383.58 | 126.35 | 0.075 | 12.93 | 0.8% |
| full v32 | 194.97 | 388.32 | 126.78 | 0.067 | 14.33 | 3.0% |

Read it as: one µs off sliding d1 is worth 1.2% of the score; one µs off full v32 is worth 0.07%.
**A 15% cut on full v32 buys less than a 0.9 µs cut on sliding verify B1.**

All-shapes-at-practical-floor = 2.989x. Sensitivities were derived by re-solving the geomean; the arithmetic
script is trivial (sum shape µs x weight per load, geomean of SGLang/ours) and any candidate change can be
scored in a spreadsheet before it is written.

## Ranked summary

| rank | § | idea | shapes | est. gain | effort | tried before | test venue |
|---|---|---|---|---|---|---|---|
| 1 | 1 | `cp.async.bulk` 1-D row loads | full d16/d32, full v16/v32 | **+9.0%** | M/L | no (2-D `/t` emu only) | `okc check` (C1 d32 first) |
| 2 | 4 | verify B1 split-count cut + in-cluster merge | sliding v1, full v1 | **+2.9%** | S/M | merge_t did B16–40; B1 untouched | `okc check`, forced route |
| 3 | 3 | sliding d1 row-split, L2-replicated window | sliding d1 (+v1) | **+2.7%** | M | no | H200 lab, then `okc check` |
| 4 | 12 | sliding-verify route re-sweep | sliding v1/v16/v32 | **+2.1%** | S | B8–B40 swept, B1 not | `okc check`, forced route |
| 5 | 5 | fold `_pre_kernel_r` into WV9 (SL's `nown`) | sliding v16/v32, full v1/v16/v32 | **+1.9%** | M | PDL variant in flight (Opus) | H200 lab + sanitizers |
| 6 | 2 | WV9 loader address math (522 → ~120 instr/tile) | full v16/v32, sliding v16/v32 | **+1.6%** | S/M | consumer/transposer done, loader not | `okc check` |
| 7 | 6 | page-table prefetch, `PTW` 3 → nt | sliding d1/d16/d32, full d1 | **+1.4%** | S | PTW=3 from r3, never re-tuned | `okc check` |
| 8 | 7 | SL tile-loop pipelining (`wait_group 1`) | sliding d1/d16/d32, full d1 | **+1.3%** | M | PIPE exists, routed to full d1 only | `okc check` |
| 9 | 8 | full d1: 4.63 µs hole (wave/PDL diagnostic) | full d1 | **+1.1%** | S→M | no (item 15 unfunded) | H200 lab, events |
| 10 | 9 | sliding decode geometry re-sweep | sliding d1/d16/d32 | **+1.1%** | S | r3 table, kernel changed since | `okc check` |
| 11 | 10 | SL compact SASS / one-time phases | all SL shapes | **+1.0%** | S/M | `STAMP`s exist, never read | local `STAMP` then check |
| 12 | 11 | WV9 5 K/V stages + 3 V^T slots | full v16/v32 | **+1.0%** | M | ST3/ST4 swept; slots not | emulation → `okc check` |
| 13 | 13 | two-level `sl_merge`/`merge_t` | full d1, sliding/full v16/v32 | **+0.8%** | S/M | merge shape in flight (Opus) | H200 lab |
| 14 | 14 | full d1 ncl 132 → 66 | full d1 | **+0.4%** | S | 6-point sweep under PIPE only | `okc check` |

Sum of the estimates is **not** achievable (IDEAS 6+7+10 attack the same chain on sliding; 1+11 the same kernel;
4+12+13 the same merges and routes). With 70% credit on the non-overlapping stack the model gives **2.51x
(+18%)**; at 100% credit, 2.73x. For calibration: all shapes at the DESIGN_r9 practical floor is 2.99x, so the
leader's 3.032 requires ~1.4% *below* those floors — IDEA 1 is the only item here that changes a rate rather than
a fixed cost, so it is the one that can plausibly go under the floor.

---

## IDEA 1 — `cp.async.bulk` (1-D TMA) row loads in the C1 and WV9 loaders — **est. +9.0%**

**Mechanism.** Every KV tile in this file is moved with `cp.async.ca.shared.global` 16 B per lane,
8 lanes per 128 B row (C1, SL) or a 32-lane page-table ring + `LDGSTS` per row (WV9). The cache row is
exactly 128 B — *one* `cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes` can move it,
and one 128-row tile is one bulk descriptor's worth of contiguous 16 KiB if the page table were linear.
It is not linear, so the right form is **one 1-D bulk per 128-B row** (32 per tile) issued by one elected
thread, with the mbarrier expected-bytes covering the tile. That is 32 instructions per 4 KiB tile instead of
256 `cp.async16`, and it uses the TMA engine's own address generation instead of per-lane address math.
There is **no TMA, no `cp.async.bulk`, no multicast anywhere in `cand_r11_frozen_b.py`** (grep: zero hits).
NOTES (line ~312) lists exactly this as the open option for the K path: *"more ring depth needs smem
(TS uses 217.8 KB), or a TMA-gathered K path (also removes (a))"*.

**Target shapes.** full d16/d32 (C1, 3.47/3.55 TB/s) and
full v16/v32 (WV9, issue-bound at 57% with the loader at 522 SASS instructions per tile per warp —
NOTES R11 line ~110). Sliding shapes are latency-bound; do not expect much there.

**Arithmetic.**

| shape | bytes | floor (4.8 TB/s) | ours | now TB/s | at 4.25 TB/s | delta |
|---|---|---|---|---|---|---|
| full d16 | 327.7 MB | 68.3 µs | 94.40 | 3.47 | 77.1 | −17.3 |
| full d32 | 655.4 MB | 136.5 µs | 184.77 | 3.55 | 154.2 | −30.6 |
| full v16 | 327.7 MB | 68.3 µs | 106.46 | 3.08 (verify also does 2.1 GFLOP) | 91.5 | −15.0 |
| full v32 | 655.4 MB | 136.5 µs | 194.97 | 3.36 | 169.0 | −26.0 |

(Verify reads the same bytes as decode and does 8x the FLOPs: sliding verify d32 = 2.1 GFLOP = 2.2 µs at
989 TFLOP/s, so verify is not FLOP-bound either. It is a data-movement problem with extra math on top.)

Estimated **+9.0%** at the deltas above (fd16 −17, fd32 −31, fv16 −15, fv32 −26 µs). That is the single
biggest item on this list, and it is the only mechanism here that changes the *rate* rather than the
latency of a fixed cost.

**Effort / risk.** M/L. Risk is smem layout: bulk writes are linear, today's tiles are swizzled for
`ldmatrix`/wgmma. Two ways out: (a) keep the current swizzle by issuing **8 bulk copies of 16 B per row**
(no win), or (b) change the consumer to read linear rows with `ld.shared.b128` + `prmt` (the ST/transposer
path already does manual PRMT work, so the code exists to copy). (b) is the real version. Alignment is fine
(128-B rows, 16-B multiple sizes, 16-B-aligned global and smem).
r4's `/t` (**2-D** TMA row copy) measured ~3x slower *in sm_120 emulation only* — that is not evidence about
H200, and 2-D TMA with a per-tile descriptor is the wrong primitive anyway. **Not tried on real hardware.**

**Rule check.** Pure data movement inside the timed kernel; no precision change, no wider copy (rows are
already the whole 128 B row, k and v separately), no host work, no caching between calls.

**Tried before?** No. NOTES R11 §"TMA or wait_group-based K path" is an explicit open item; r4 `/t` is the
2-D variant, emulation-only.

**Test plan.** Local 5070 Ti (sm_120): `cp.async.bulk` does not exist below sm_90 — build the kernel behind
`#if __CUDA_ARCH__ >= 900`, and locally only compile-check + run the non-bulk path for correctness.
The real test is an **`okc check`** on H200 with bulk enabled for C1 d16/d32 only (WV9 second), gated by a
`FUSE`-style constexpr so both paths stay in one file.

**First experiment.** Take C1's tile loader, replace the 8-lane `cp.async16` row copy with one
`cp.async.bulk` per row issued by lane 0 of the loader warp, `mbarrier.arrive.expect_tx` per tile, and
keep everything else identical. Measure at full d32 only (largest signal, 0.067%/µs but a clean 30 µs).
If d32 does not improve ≥10%, stop — the layout rewrite (b) is not worth it.

---

## IDEA 2 — WV9 loader: kill ~490 address-math instructions per tile — **est. +1.6%**

**Mechanism.** NOTES R11 has the SASS census: the WV9 loader warp executes **522 instructions per tile per
warp, of which only 32 are `LDGSTS` and ~490 are 64-bit address math**. Pipes are XU 43 / ALU 48 / FMA 23 /
LSU 19 / tensor 21 with issue at 57% — nothing saturated, everything costs issue slots, and the loader is the
binder because the consumers wait on its barriers. The fix is the same one DS already applied on the consumer
side: 32-bit offsets, a base pointer hoisted per stage, incremental `IADD` instead of full address
recomputation, and a uniform-register datapath (`UR`/`UIADD`) for the per-row step.
Expected 522 → ~120 instructions per tile per warp.

**Target shapes.** full v16/v32 (fv16 102.4 µs kernel, fv32 190.3), sliding v16/v32 (sv16 7.6, sv32 10.8).

**Arithmetic.** Loader issue drops ~77% on the binding warp. If issue is the binder at 57% and the loader is
the critical path, that is worth maybe 4–6% of kernel time on the TU/OVL configs, less where the consumer
is binding:

| shape | ours | assumed | delta |
|---|---|---|---|
| full v16 | 106.46 | −5 µs | 101.5 |
| full v32 | 194.97 | −9 µs | 186.0 |
| sliding v16 | 15.17 | −0.7 µs | 14.5 |
| sliding v32 | 18.18 | −0.9 µs | 17.3 |

**+1.6%.**

**Effort / risk.** S/M, low risk (pure arithmetic, bit-identical addresses; the same class as DS, which
landed as a clean win in R11). Sanity check: `sm_90a` SASS diff, 0 spills, address-equality check on CPU
(the file already has `r11/tr_addr_check.py` logic to copy for this).

**Rule check.** Internal address computation only. No semantic change.

**Tried before?** Not this warp/loop. DS ("descriptor/stage arithmetic") and TR/LD touched the *consumer* and
the *transposer* only; NOTES R11 budget line reads "consumer 441 → 346 … transposer 616 → 345", loader 522
untouched. This is the largest untouched instruction budget in the file.

**Test plan.** Local: emulation run of the existing test shapes (address-equality assertions are CPU-side, so
sm_120 is fine for that). Then `okc check` — full v16/v32 are in the scored set, so a single check prices it.

**First experiment.** Dump the loader SASS for the fv32 config, count instructions in the per-tile loop, then
rewrite only the row-address chain to `base + (row << 7)` with 32-bit `row`, uniform base. Re-count. Land if
≤ 200.

---

## IDEA 3 — Sliding decode B1: row-split with L2-replicated window, no cross-CTA merge — **est. +2.7%**

**Mechanism.** Sliding d1 is 16 CTAs (cluster 16, table entry `('sl', (16, 0))`) key-split over a 512 KiB
window, so every CTA ends up with a partial `o` for all 16 rows and the kernel must do a cluster-wide DSMEM
gather + cluster barrier before the norm/epilogue. That merge is one of the fixed costs standing between
7.32 µs and the 3.84 µs practical floor. **Invert the split: give each CTA 1–2 q head-pairs and the whole
window.** Then each CTA owns its rows end-to-end, the DSMEM gather disappears, and there is *no* cluster
barrier. The window is replicated 8–16x, but it is 512 KiB total: after the first CTA's read it is L2-resident
(H200 L2 ≈ 60 MB), so the replication costs L2 bandwidth, not DRAM. This is a *different* structural bet from
the Opus in-flight merge work (which shortens the gather); this one deletes the merge.

**Target shapes.** sliding d1 (7.32 µs, 1.23%/µs), and sliding verify B1 if the 8-token block is added to the
same CTA's rows (10.00 µs, 1.03%/µs).

**Arithmetic.** Bytes: 0.5 MiB DRAM + up to 8 MiB from L2 (`ld.global.nc` at ~2 TB/s L2 → 4 µs worst case,
but the replicate is concurrent with the first DRAM fill, so realistically the tail is one extra L2 pass of
the last tiles). Fixed-cost saving: DSMEM gather + `barrier.cluster` + the phase-2 arrive/wait pair, which
NOTES put at ~0.6–1.0 µs of "one-time phases" plus the epilogue's 1.3 µs. Expect 7.32 → **5.3** (assumed
−2.0 µs). **+2.7%.**

**Effort / risk.** M. Risk 1: at 16 CTAs x 512 KiB the L2 replication may serialize behind the DRAM fill
(8 MiB over 16 CTAs, L2 at ~2 TB/s = 4 µs if fully serialized *after* the fill — which would lose). Risk 2:
fewer CTAs (8 x 1 head-pair) hurts the load parallelism. Mitigation: 8 CTAs with 2 head-pairs each and
`ld.global.nc.L2::128B`; measure both 8 and 16.

**Rule check.** Re-reads data that is already in the cache; no cross-call caching, no host work, no precision
change, output identical.

**Tried before?** No. R3/R4 tuned cluster sizes for the *key-split* SL (NOTES labs `2e0dda1dd5fd4c01`,
`b3dde664e8a7471f`); the row-split variant was never built. r9 DESIGN chose "cluster-16 sliding v1" as an
L3 stretch item but on the key-split design.

**Test plan.** Local: correctness of a new `sl_row` config on the sm_120 emulation harness (it is plain
`cp.async` + mma, no sm_90-only instruction needed). Then `okc check` with the route forced for sliding d1
only (`FORCE` exists in the file for exactly this).

**First experiment.** Clone SL's decode path with `NS=8`, `ncl=1`, rows split by head (`R=2` per CTA), window
loop unchanged, epilogue local. Time on H200 at sliding d1 + verify B1 in one lab run with the key-split
config as the control.

---

## IDEA 4 — Verify B1: cut the 33-way split, merge inside one cluster — **est. +2.9%**

**Mechanism.** Sliding verify B1 today runs `wv::wv_kernel<true,true>` **plus `wv_merge` (2.6 µs, 30% of the
8.7 µs kernel total)** on 33 splits; full verify B1 runs WV9 + `wv_merge` (5.2 µs, 29% of 17.9). The data is
512 KiB / 20.5 MB and the split count is chosen for *decode* parallelism, not for verify. Two changes:
(a) **reduce the split count** so the merge has 4–8 partials instead of 33 (at B1 the whole job is one DRAM
pass; 8 CTAs x 64 KiB is still one trip), and (b) **merge inside the CTA/cluster** via DSMEM (all 8 partials
in one cluster of 8, one round trip), so `wv_merge` never launches.
**Overlap note.** This overlaps the Opus in-flight `wv_merge`/last-CTA work on (b). (a) is the distinct part — the merge
cost is *linear in the split count*, and nobody has re-derived the split count under that cost.>

**Target shapes.** sliding verify B1 (10.00 µs, 1.03%/µs), full verify B1 (17.79, 0.36%/µs).

**Arithmetic.** 33 splits x 16 rows x 65 floats = 137 KB, read in 2.6 µs = 53 GB/s: a pure latency chain, ~80 ns
per partial. At 8 partials the same code is ~0.6 µs. Saving ~2.0 µs (sv1 10.00 → 8.00) and ~1.5 µs
(fv1 17.79 → 16.29) = **+2.9%**. The kernel side may lose a little (each CTA does 4x the tiles, but the tiles
are independent and the DRAM is idle anyway).

**Effort / risk.** S (config + merge shape) to M (in-cluster merge). Risk: at full v1, 8 splits x 2.56 MB per
CTA may go from latency-bound to per-CTA issue-bound; start with 16 splits for full.

**Rule check.** Same math, same precision; the split count is a schedule choice.

**Tried before?** Partly. R10 replaced `wv_merge`'s one-row CTAs with `merge_t` (warp per row, one wave) and
NOTES says merge_t/merge_tu are already "1.9–2.8x faster" than the old merge — for B16/B32. **B1 still uses
the old `wv_merge`** (profile 6 / profile 7). The split-count reduction itself was never swept.

**Test plan.** Local: emulation correctness for the new split counts (existing `test_local.py` covers verify
B1 shapes). Then `okc check` with the route forced at B1 only.

**First experiment.** Force `('wv', (s, 3))` for s in {33, 17, 9, 8} at sliding/full verify B1 on H200, one lab
run, and print kernel + merge times separately. The winner is whatever minimizes kernel+merge, not the kernel.

---

## IDEA 5 — Sliding verify: fold `_pre_kernel_r` into the attention kernel — **est. +1.9% (overlaps Opus)**

**Mechanism.** Sliding verify B16/B32 pay `_pre_kernel_r` 3.0 µs (23% / 19% of the total) which does q/k RMSNorm
+ RoPE + fp8 conversion for 8 tokens and writes q8 + the new KV rows; the attention kernel then reads the KV
rows it just wrote. **The SL kernel already fuses all of this** (`nown` path: norm/rope in registers, write to
cache *and* the smem tile, no read-back). WV9 does not. Port the `nown` trick: the first warp(s) of each WV9 CTA
normalize the 8 new tokens and stage them into smem directly; the cache write stays (the next step needs it),
but the dependent read-back and the whole pre-kernel launch vanish.
**Overlap note.** The Opus in-flight item is "pre-kernel without PDL". This is the stronger version — the kernel
disappears for these routes instead of starting earlier. Feed it to that workstream; do not run both.>

**Target shapes.** sliding v16 (15.17, 0.32%/µs), sliding v32 (18.18, 0.19), full v1 (17.79, 0.36), full v16/v32.

**Arithmetic.** pre_kernel rows in the judge profile: 3.0 / 3.0 / 1.2 / 1.9 / 1.8 µs. Removing it and its launch
bubble: sv16 −2.2, sv32 −2.4, fv1 −1.0, fv16 −1.5, fv32 −1.5 → **+1.9%** (the per-shape sensitivities are low
here, but the pre-kernel is nearly free to remove).

**Effort / risk.** M. Risk: the 8 new tokens' KV must be visible to the other CTAs of the split (they read the
cache rows), so the *cache write* cannot be skipped — only the pre-kernel's separate launch and its q8
round-trip. If a CTA's tile range does not contain the new tokens, it needs the pre-kernel's output anyway.
Mitigation: keep the write in the same kernel but have tile 0's owner do it early, or (simpler) keep the
pre-kernel and only take the PDL win. Verify with a racecheck run.

**Rule check.** Same precision (E4M3 q/k/v as the rules require); no cross-call reuse; all inside the timed call.

**Tried before?** The fusion itself: no (SL has it, WV9 was never given it). The *PDL* variant: Opus, in flight.
NOTES R12/NOFC and `_pre_kernel_r` history say the pre-kernel has been shrunk repeatedly but never removed.

**Test plan.** Local: correctness (emulation) of a WV9 build where the pre-kernel is skipped for the sliding
verify routes and the `nown` staging is compiled in. Then `okc check` at sv16/sv32 + stress/sanitizers.

**First experiment.** Instrument the WV9 kernel with a `STAMP` (the file has the macro) around reading the new
tokens' cache rows; if that read is on the critical path at sv16, the fusion is worth building.

---

## IDEA 6 — Page-table prefetch: `PTW` 3 → all tiles — **est. +1.4%**

**Mechanism.** The SL loader issues page-table loads for **only the first 3 tiles** per warp ahead of the
`cp.async` issue loop (`constexpr int PTW = 3`), then falls into `if (u >= PTW) pgv = __ldg(...)` *inside* the
tile loop, where the address is needed before the `cp.async` can be issued. A 32-bit `__ldg` that misses L2 is
~600–700 ns, and it is serialized against the tile copy. At sliding d1 each CTA has `nt=4` (2048/32/16) so one
of four tiles pays it; at d16/d32 with cluster 6/7 the tiles per CTA are larger. Raising `PTW` to `nt`
(≤16 registers per warp — trivially affordable at 80 regs) issues all page-table loads at kernel entry,
overlapping them with each other and with the q path.

**Target shapes.** sliding d1/d16/d32 (SL), full d1 (SL path, ncl=132: 9–10 tiles per CTA).

**Arithmetic.** One removed dependent DRAM trip ≈ 0.5–0.9 µs on the tile that paid it, and better overlap on
the rest. Assumed: sd1 −0.5 (7.32 → 6.82), sd16 −0.6, sd32 −0.9, fd1 −0.8 → **+1.4%**. Cheap to test, cheap
to keep.

**Effort / risk.** **S**, very low risk (a loop-bound change and an unrolled register array; the existing code
already has the `pg[PTW]` structure — this is `PTW = 8/16` plus a bounds-checked tail).

**Rule check.** None affected.

**Tried before?** `PTW=3` came from an earlier issue-cost trade (small SASS). The trade-off was never re-measured
after the loop was restructured with `#pragma unroll 1`. NOTES' "one-time phases ~0.6–1.0 µs unexplained"
(line ~58) is consistent with this being part of it.

**Test plan.** Local: correctness only. Then `okc check`: this is the cheapest item on the list and it touches
the highest-sensitivity shape.

**First experiment.** `PTW` 3 → 8 for the sliding decode configs, and time sd1/d16/d32 in one lab run.

---

## IDEA 7 — Pipeline the SL tile loop (`wait_group 0` → 1) — **est. +1.3%**

**Mechanism.** SL issues *all* K/V tiles, then `cp.async.wait_group 0` + `__syncthreads()` before the first
mma. So the first attention instruction waits for the last tile's DRAM round trip: latency = *one* trip for
tile 1 plus *the last tile's* trip, not one trip total. NOTES R12 added a PIPE stage but routed it to **full
decode B1 only** (`--push-b1 --pipe "f1=2,0,8,66,1,1"`); sliding decode and sliding verify still wait for
everything. Splitting the wait (`wait_group 1`, compute tile k while tile k+1 lands) hides the tail.

**Target shapes.** sliding d1/d16/d32, full d1 (SL path).

**Arithmetic.** The tail is the last tile's trip, ~0.4–0.9 µs. Assumed sd1 −0.4, sd16 −0.6, sd32 −0.9, fd1 −0.8
→ **+1.3%**. Overlaps generously with IDEA 6 (both attack the same dependent chain) — expect ~60% of the sum,
not 100%, if both land.

**Effort / risk.** M. Risk: the new-token store ordering (`cp.async.wait_group 0` is used there to make the
zero-fill writes land before the new-token store) must be kept for the *store*, not for the whole loop. The R12
sanitizer (`r12/san_pipe.sh`) already checks the PIPE sync-load protocol — reuse it.

**Rule check.** Internal scheduling only.

**Tried before?** Yes, partially: R12's PIPE exists and won at full d1 (NOTES R12 diff line: "SL decode PIPE").
Sliding decode is on the old code path. So this is a **routing/port** job, not a new design, which is why it is
cheap for the value.

**Test plan.** Local: run `r12/san_pipe.sh`-equivalent on the ported sliding configs (sm_120 emulation), then
`okc check` with PIPE on for sliding decode.

**First experiment.** Enable the existing PIPE template path for the sliding d32 table row and compare sd32 +
sd16 kernel times with the control in the same lab run.

---

## IDEA 8 — The 4.63 µs hole in full d1 — **est. +1.1% (overlaps item 15 + Opus merges)**

**Mechanism.** Full d1 has a **4.63 µs** discrepancy the profile does not explain: scored 17.83, kernels
10.7 (sl_kernel) + 2.5 (sl_merge) = 13.2. Sliding shapes' discrepancy is 1.2–1.9 µs; this one is 2.5–4x that.
Candidates, in order: (a) the 132-cluster grid (264 CTAs) is not one resident wave, so `sl_merge`'s PDL overlap
degrades into real serialization; (b) `sl_merge`'s grid is 16 blocks and its 132-partial serial read is 2.5 µs of
*latency* that PDL cannot hide because the last partial arrives at the end; (c) a fixed launch/serialization
cost of a cluster launch with `ncl=132`.
**This is a diagnostic first, not an implementation.** OVERHEAD_SWEEP item 15 already flags it; this adds the
concrete hypothesis (a).

**Target shapes.** full d1 (17.83, 0.43%/µs — the 3rd highest sensitivity on the board).

**Arithmetic.** If half the hole is real work that can be overlapped: fd1 −2.5 µs → **+1.1%**. Every µs here is
0.43% — the best remaining non-B1 shape.

**Effort / risk.** S for the diagnostic (nsys/`STAMP` timeline of one replay, plus `cudaOccupancyMaxActiveClusters`
for the chosen geometry), then S/M for the fix (ncl 132 → 66/99, or 2 CTAs/SM → 3).

**Rule check.** None.

**Tried before?** No — OVERHEAD_SWEEP explicitly says "diagnostic first"; item 15 is unfunded. Opus's merge work
covers (b); (a) and (c) are unowned.

**Test plan.** H200 lab: capture the two-kernel sequence in a graph, timestamp with `cudaEvent` around each
kernel and around the whole call, and print `sl_clusters(1, 2, smem, 8)` for the exact geometry. 15 minutes.

**First experiment.** The event timestamps. Do not guess before measuring — the 4.63 µs is larger than every
idea below IDEA 4.

---

## IDEA 9 — Sliding decode cluster geometry re-sweep under the current code — **est. +1.1%**

**Mechanism.** The sliding decode rows are `('sl', (16,0))` for B1, `(6,0,8,1,1)` for B16, `(7,0,8,1,1)` for B32,
tuned at **r3** (NOTES: "r3 frozen sliding entries"). Since then SL gained push-merge, the PTW prefetch, the
compact loop, and 16-warp verify. The geometry interacts with all of them: at B32 the grid is 224 CTAs and the
occupancy note says only "30 clusters of 8 / 32 of 7 / 39 of 6" are co-resident — B32's 32 clusters sit exactly
on the wave boundary, and at B1, `NS=16` puts 16 CTAs on 16 of 132 SMs while 8 of 8 warps have `nt=4` tiles
(so half the warps never issue a copy).
Sweep: B1 (NS 8/16/32, warps 8/16), B16 (NS 4/6/8, 2 CTAs/SM), B32 (NS 6/7/8).

**Target shapes.** sliding d1/d16/d32.

**Arithmetic.** A 0.5–0.9 µs win from better wave fit / more copy warps. Assumed sd1 −0.6, sd16 −0.5, sd32 −0.7
→ **+1.1%**. Zero new code, all table.

**Effort / risk.** **S**. Low risk: `_sl_geom` already validates every (NS, pad, warps) combination and the
harness has `FORCE`.

**Rule check.** None.

**Tried before?** The geometries were swept at r3–r4 on the *then-current* kernel; NOTES R12's push/PIPE check
only swept B1 (12:32 note "full d1 config sweep under PIPE (only 6 points measured)"). Sliding B16/B32 have not
been re-swept since the kernel changed. Cheap enough to redo.

**Test plan.** Local: none needed (config only, and local emulation can still check correctness for each).
`okc check` with the best three rows.

**First experiment.** One H200 lab run over 10 geometry points, 3 shapes, kernel-time only.

---

## IDEA 10 — SL compact SASS + one-time phases — **est. +1.0%**

**Mechanism.** NOTES line ~58: *"~0.6–1.0 µs of unexplained time in the one-time phases (tiles 1.0 µs for ONE
tile per warp, epilogue 1.3 µs for 8 …)"*. On a 6.1 µs kernel that is 15–25%. The epilogue does a DSMEM gather
(one round trip), an RMSNorm over 64 dims, a sigmoid, and a bf16 store; the tile path has a `#pragma unroll 1`
loop chosen for "small SASS". Either the loop bound is now too conservative (full unroll for nt≤8) or the
epilogue's per-row work is spread over too few threads (R=16 rows over 8 warps = 2 rows/warp).

**Target shapes.** all four SL shapes (sliding d1/d16/d32 + full d1).

**Arithmetic.** −0.35/−0.5/−0.7/−0.5 µs (sd1/sd16/sd32/fd1) → **+1.0%**. Conservative; if the unexplained
0.6–1.0 µs is really on the critical path it is worth double.

**Effort / risk.** S/M. Risk: unrolling grows SASS and can hurt the i-cache (the file has a lot of template
instantiations). Measure, do not assume.

**Rule check.** None.

**Tried before?** The unroll decision is from r3; NOTES R11 measured lines 58 for the **WV9** kernel, not SL.
SL's one-time phases have never been instrumented with `STAMP` (the macro is already in `_SL_CU` — `STAMP(1..5)`
are in the loader).

**Test plan.** Local: `STAMP` timings print on sm_120 too (they are `clock64()`-based). Then `okc check`.

**First experiment.** Read the `STAMP` output for sliding d1 (it already exists!) and see which of the 5 stamps
the 6.1 µs sits between. That costs nothing and should precede any rewrite.

---

## IDEA 11 — WV9: 5 K/V stages + 3 V^T slots (deeper ring at equal smem) — **est. +1.0%**

**Mechanism.** WV9's measured PROF at fB16 is unambiguous: **consumers wait 2,928 cycles per tile against 2,175
cycles of active work** (QK 375, softmax+pack 1,767, PV 33). The ring alone (LOADONLY, NLD2) already runs at
**3.87–3.93 TB/s** — faster than the kernel achieves — so the loss is *coupling*: the consumers stall on a ring
that is 4 stages deep because the loader and the transposer warps share the MIO pipe (LDVT NLD1 collapsed to
2.07 TB/s for exactly this reason). R9's own conclusion is the fix: **5 K/V stages + 3 V^T slots inside the same
216 KB** (V^T does not need the same depth as K/V because V^T is consumed one slot behind), which decouples the
producer from the consumer without new smem and without the TMA path.

**Target shapes.** full v16/v32 (106.46 / 194.97; WV9 is 89–93% of the profile time and 3.08/3.36 TB/s).

**Arithmetic.** Consumer wait is 57% of the tile's cycles. Removing a quarter of it is 10–14% of kernel time on
paper; assume a conservative −4%: fv16 −4, fv32 −8 µs → **+1.0%**.

**Effort / risk.** M. Risk: the consumer/producer barrier and parity protocol is the most fragile code in the file
(NOTES NOFC/CLM history), and the stage count is baked into `(kf0 + k) % ST` arithmetic that DS just moved to the
uniform datapath. Only attempt with the existing emulation sweep + stress replays.

**Rule check.** Layout only; bytes and precision unchanged.

**Tried before?** Stage depth: ST4 chosen at r9, only ST3 vs ST4 measured (LOADONLY ST3 NLD1 2.19 vs ST4 3.40 TB/s
— the ring was the limit then, not now, with NLD2). NLD4 was measured (LOADONLY 4.01 TB/s) but is **LOADONLY
only** — with transposers present all four loader warps are not available. So "deeper ring" has been probed with
*loader warps*, never with *slots*.

**Test plan.** Local: the r11/r9 emulation sweep covers stage counts (`test_local.py`, 10–14 shapes), so sm_120
gives correctness + a rough rank. Then `okc check` on fv16/fv32.

**First experiment.** Build ST5 + 3 V^T slots at BN128 for fv16 only, run the emulation sweep, then one H200 lab
point against the board config. If the consumer-wait cycles do not drop, the coupling is elsewhere (likely the
transposer's MIO contention) and the TMA path (IDEA 1) is the only remaining lever.

---

## IDEA 12 — Re-sweep the sliding-verify routes (sv1 off the old `wv` kernel) — **est. +2.1%**

**Mechanism.** Sliding verify B1 runs the **old** `wv` kernel (profile 6: `wv::wv_kernel<true,true>` + `wv_merge`),
not SL and not WV9, because the r3 table row `(True,1,8,...)` says `('wv', (33,3))` and `_choice0`'s B16–40 block
does not cover B1. Since r3, SL gained push-merge/PTW/PIPE and WV9 gained OVL/TU. **The route table is stale for
verify B1.** A sweep of {wv 33/17, wv9 s132 BN64, sl 16w/8w} at sliding verify B1, and {wv9, sl 16w} at B16/B32,
is a pure table change.

**Target shapes.** sliding v1 (10.00, **1.03%/µs**, 2nd highest on the board), sv16, sv32.

**Arithmetic.** If SL(16w) or WV9 wins by 12% at B1: sv1 10.00 → 8.80; sv16 −1.5; sv32 −1.8 → **+2.1%**.
The estimates are deliberately mild: r10 measured WV9 over SL at B16/B32 by 1.05–1.29x, so the upside there is
small; **B1 is the untested one** and it has the highest sensitivity of the three.

**Effort / risk.** **S**. It is config + one lab run. Risk: `_sl_usable`/`_wv9_ok` guards; keep the fallbacks.

**Rule check.** None.

**Tried before?** B8/B16/B24/B32/B40 were compared (r10 lab `41c942ba`/`ff0698ab`, "B8 x1.02 stays on SL").
**B1 was never in that sweep** — the note starts at B8. And SL's kernel has changed since.

**Test plan.** Local: each candidate must pass the emulation check for the B1 verify shape (page 1 and page 64,
kv 1/64). Then `okc check`.

**First experiment.** `FORCE` each candidate at sliding verify B1 on H200, one lab run, kernel+merge times.

---

## IDEA 13 — Two-level `sl_merge` / `merge_t` (overlaps Opus) — **est. +0.8%**

**Mechanism.** `sl_merge` (2.5 µs at fd1) reduces 132 partials per row; `merge_t` 2.3/2.4 µs at sv16/sv32;
`merge_tu` 10.5/11.7 µs at fv16/fv32. All three are latency chains over a partial count that the *split* chose.
A two-level reduce (32 partials per group, then 4–5 group results) turns a 132-long chain into 32 + 5, at the
cost of one extra workspace round trip (1.4 MB → 0.3 µs of DRAM). Cheap arithmetic, real latency win.
**Overlap note.** Opus is doing last-CTA/DSMEM merges for exactly these kernels. This idea is the *shape* of the
reduction, not the launch mechanism — hand it to that workstream.>

**Target shapes.** full d1, sliding/full verify B16/B32.

**Arithmetic.** fd1 −0.6, sv16 −0.6, sv32 −0.6, fv16 −1.0, fv32 −1.2 µs → **+0.8%**.

**Effort / risk.** S/M. Risk: an extra kernel or an extra phase inside the merge; the workspace is already
allocated per call.

**Rule check.** None.

**Tried before?** No (merge_t/merge_tu replaced the *thread mapping*, not the reduction depth).

**Test plan.** CPU model of the reduction depth vs time (the file already has a "CPU model 60,000 cases"
precedent for TU slot coverage), then H200.

**First experiment.** Model `merge_tu`'s 11.7 µs as a function of partials per row; if it is linear in the count,
the two-level shape is a guaranteed ~4x at equal bytes.

---

## IDEA 14 — Full d1: ncl 132 → 66 — **est. +0.4%**

**Mechanism.** Full d1 uses `('sl', (2, 0, 8, 132))`: 132 clusters of 2 CTAs, each CTA ~40 KB / 9–10 tiles, then
132 partials per row. Halving ncl doubles per-CTA bytes (still only ~80 KB, still one wave) and halves the merge
chain. Bytes are unchanged; only the partial count and the per-CTA serialization change.

**Target shapes.** full d1 (17.83, 0.43%/µs).

**Arithmetic.** fd1 −1.0 µs → **+0.4%**. Small, but it is a one-line table change and it *composes* with IDEA 13.

**Effort / risk.** S. Risk: 66 clusters x 2 = 132 CTAs = exactly one CTA per SM, which may under-hide DRAM
latency; sweep 66/99/132.

**Rule check.** None.

**Tried before?** R12's "full d1 config sweep under PIPE (only 6 points measured): n1/n2 x c33/c44/c66/c88"
— only 6 points, and under PIPE. A plain sweep with today's merge is cheap.

**Test plan.** `okc check` with the two best rows.

**First experiment.** 3-point sweep on H200, kernel and merge timed separately.

---

## Long shots (clearly flagged: do not schedule without a reason)

**L1 — True 2-D TMA with a per-tile descriptor.** The "proper" version of IDEA 1: `cp.async.bulk.tensor.2d`
with a smem box of 128 rows x 128 B and the swizzle mode matching the consumers. Would beat 1-D bulk if the
per-row bulk issue cost turns out to matter. Blocked on the same smem-layout rewrite; only worth it if IDEA 1
lands and leaves >5% on the table. (r4's `/t` was 2-D TMA and lost 3x *in sm_120 emulation*, which has no TMA
engine — that measurement says nothing about H200.)

**L2 — Warp-specialized SL (producer/consumer + mbarrier ring).** C1 and WV9 are warp-specialized; SL is not,
and its 8 warps both load and compute. At sliding d1 the CTA has `nt=4` tiles for 8 warps, so the load phase is
already half-idle — specialization would help sliding d16/d32 more than d1. High effort (a second kernel), and
IDEA 7 (PIPE) captures most of the win for a tenth of the work.

**L3 — `cp.async.bulk.prefetch.L2` for the second wave at sliding d32.** 224 CTAs on 132 SMs is 1.7 waves;
the second wave's windows are cold in L2. A prefetch of the not-yet-touched windows issued by the first wave
could overlap 3.3 µs of DRAM with the first wave's compute. Blocked by: prefetch instructions are hints, the
benefit is one wave's DRAM latency (~0.7 µs), and NOTES records that L2 prefetch during attention *lost*
(+2..+6 µs) in an earlier attempt. Only try if IDEA 9 shows the wave boundary is real.

**L4 — Persistent 1-CTA/SM megakernel for sliding decode.** One launch, CTAs pull (request, tile) work items.
Removes the per-shape geometry problem entirely. NOTES records that a persistent megakernel lost for MoE/bf16;
nobody has tried it for attention. High effort, and it does not reduce the B1 dependent-trip chain, which is
where the score is.

**L5 — Use `scheduler_metadata` (FA3's tile schedule) to pick split counts.** It is set on full decode steps and
currently ignored by the non-FA3 routes. It encodes exactly the per-request lengths that `_heuristic_c1` guesses.
Saves nothing in a kernel but removes a host-side table lookup and a guess — worth folding into any of the
full-shape work as a free input, not as an idea on its own.

---

## Cross-cutting constraints (every idea above must respect these)

- All work inside the timed `kernel_fn`: no host-side precomputation cached across calls, no output replay,
  no work moved to prepare. The page table, positions and cache are inputs; anything derived from them must be
  derived inside the timed call.
- Precision no lower than the rules: E4M3 q/k/v bytes unchanged, E4M3 P, every key attended
  (`reference.py` `query_precision_bound`, `CACHE_TOL` 8e-2). No idea here changes precision; IDEA 3 changes
  *which CTA* reads a byte, not which bytes are read.
- No wider weight copy (the projection is not ours to read more of).
- Never read a predecessor kernel's output before `griddepcontrol.wait` — IDEA 5 changes the producer, so it
  must keep the wait (or remove the dependency, not the wait).
- WV9 consumer-side `fence.proxy.async` stays (decided; NOFC rejected).
- Nearby shapes are re-run at review: preferred changes are *table* changes (IDEAS 9, 12, 14) or changes that
  are strictly better at every batch (IDEAS 2, 6, 7). Any change routed by a table row must keep the
  `_choice` fallbacks intact so mixed-length / page-64 / kv-1/64 remains on the old route.

## Suggested 2–3 h H200 session (ordered by value per minute)

1. **IDEA 10's `STAMP` read + IDEA 8's event timeline** (~20 min, no code) — tells you where the 6.1 / 10.7 µs
   actually go before anything is rewritten.
2. **IDEA 12's route sweep** (~20 min, table only) — sv1 is the #2 sensitivity and it is running a kernel from r3.
3. **IDEA 6 `PTW`** + **IDEA 9 geometry** in one lab run (~40 min) — both are config, both hit sliding decode.
4. **IDEA 2 loader address math** (~60 min) — the largest untouched instruction budget in the file.
5. If time remains: **IDEA 4's split-count sweep at verify B1**.
