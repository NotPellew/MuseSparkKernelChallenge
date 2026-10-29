# Independent correctness review — `problems/moe_w4a16/reread_kimi/cand_rr.py`

- **Role**: read-only extra correctness review of the split-expert re-read reorder. No repository file except this
  report was written; no compiles, no GPU, no `okc`, no git writes. I did not consult `reread_sonnet/` or any other
  review of this candidate; the analysis and verdict below are independent.
- **Candidate**: `problems/moe_w4a16/reread_kimi/cand_rr.py`, md5 `60ec37b177753b2693d329af3a783da6` (4899 lines).
- **Base**: `problems/moe_w4a16/unitready/cand_push_c1b.py`, md5 `832a2eaefea0f102a92c17009a3010a7` (4817 lines).
- **Change description**: `problems/moe_w4a16/reread_kimi/make_rr.py` md5 `0ae95761d4f7b11d86caa265bc84f6ea`;
  `HANDOFF.md` for the author's claims. Method: full `diff -u` base→candidate (15 hunks), then a line-by-line audit
  of every `rr_unit` call site, every unit→job conversion, every credit, and the edge cases named in the brief.

## VERDICT: **FINDINGS**

1. **F1 (new; verified by reading; MID build only)** — the phase-A `doneA` credit is still computed from the
   *logical* unit band, so after the reorder `doneA[j] == RB_A` no longer means job `j`'s phase-A `inter` output is
   written. The MID phase-B gate can release a consumer that reads `inter` columns that are still in flight
   (`cand_rr.py:2693-2696` + `cand_rr.py:2417`). This also covers the author's own `bs16 one expert 16 tok
   (MID split J=2)` case.
2. **F2 (CLAIMED — measured by the author, not re-run here; WGS build)** — with the reorder the WGS kernel is
   compiled to 112 registers (`cand_rr.py:3526`), which cannot be placed for the 576-thread block in a cooperative
   launch, so every M ≥ 17 launch on that build fails (`HANDOFF.md:35`). I did not re-run this; it is recorded, not
   newly discovered.

---

## 0. Scope of the reorder (which launches it touches)

`S.reread` is set when two adjacent jobs share an expert (`cand_rr.py:891-896`):

- **TINY (M ≤ 4), TINY2 (4 < M ≤ 8)**: an expert can hold at most M ≤ 8 = `SK_T` routes, so the job table has one
  job per expert and `reread` is never set. The `OKC_UR` credit (`ur_credit`, `cand_rr.py:2600-2606`) and the
  non-UR credit are therefore never used with a permutation.
- **MID (`-DOKC_SPLIT=1`, 8 < M ≤ 16 — the scored `decode 16` bs16 shape)**: an expert with ≥ 9 routes becomes
  `ceil(cnt/SK_T)` adjacent jobs (`cand_rr.py:852-853`, `870`), so `reread=1` and every expert group of the launch
  is enumerated through `rr_unit` (identity for single-job groups).
- **MAIN WGS (`-DOKC_WGS=1`, M ≥ 17)**: `reread=1` iff an expert gets two jobs (fat jobs of 64 tokens, `FT_T`).
- **Fallback** (`MAIN_FALLBACK_DEFINES`, no WGS, no SPLIT): `rr_unit` is the identity (`cand_rr.py:785`).

## 1. F1 — the MID phase-B gate can open before job `j`'s `inter` is written

### Location and mechanism (verified by reading)

- `cand_rr.py:2652` — the helper computes the **physical** unit `v = rr_unit(a0 + q, RB_A)` and derives
  `j = njF + v/RB_A`, `rb = v%RB_A` (`cand_rr.py:2655`), so the epilogue store at `cand_rr.py:2675` writes
  `inter[(S.jS[j]+tk)*ID + rb*8 + gg]` for the **physical** `(job, block)`.
- `cand_rr.py:2693-2696` — the end-of-phase-A credit is still computed from the **logical** range:
  `jf = njF + a0/RB_A`, `jl = njF + (a1-1)/RB_A`, `atomicAdd(doneA + jj, |[a0,a1) ∩ band_jj|)`. `a0/a1` are the
  CTA's `S.wsr[0..1]` (`cand_rr.py:2628`), i.e. `muldiv_g(njS*RB_A, c, G)` (`cand_rr.py:3738-3739`) — no `rr_unit`.
- `cand_rr.py:768-783` — with `reread`, `rr_unit` maps a group of `chunks` same-expert jobs so that logical
  `lu = base+rel` writes job `j0 + rel%chunks`, block `rel/chunks`.

For the MID layout an expert with 9..16 routes gives exactly **chunks = 2** (`cand_rr.py:853`). The CTAs covering
logical band 0 (`rel < 512`) compute blocks 0..255 of **both** jobs; the CTAs covering band 1 compute blocks
256..511 of both. The credit, however, is charged by *logical band* (`cand_rr.py:2693-2696`): a CTA wholly inside
band 0 adds only to `doneA[j0]` even though half of its stores land in job `j1`, and only the CTA straddling the
boundary splits its credit.

Modeled from the code's own split (standalone arithmetic, no GPU): with `njS=26`, `G=132`, jobs 10/11 split,
`doneA[10]` reaches 512 from CTAs **50..55**, while job 10's blocks **264..511** are written by CTAs **56..60**,
which credit job 11; symmetrically `doneA[11]` reaches 512 from 55..60 while job 11's blocks 0..212 come from
50..54. The CTAs that credited `doneA[10]` also consume job 10's phase-B blocks 0..127; at
`cand_rr.py:2417`-`2420` each waits on `doneA[j] >= RB_A` and does `load_x_regs<true>` (`cand_rr.py:1101-1112`),
which reads the **whole** `inter` row (all 4096 columns) for those units, one warp-slice per warp — including
blocks 264..511, written by CTAs that credited job 11.

### Concrete failure

`doneA[j] == RB_A` is racy: it can be satisfied while the upper `inter` blocks that only the sibling-band CTAs
write are still in flight — those CTAs credit the other job and are not ordered by anything the consumer acquires.
The crediting CTA's `__threadfence()` (`cand_rr.py:2690`) covers only its own stores. The phase-B warp can therefore
read the sibling band's unwritten columns: zeros on a fresh `inter`, or the previous launch's (other-input) values
in steady state. Those values then
also enter the phase-B `ss` sum (`cand_rr.py:2717`) and the job's normalization. This is a read-before-write race,
not a deadlock: per-job credits sum to exactly `RB_A` (the logical bands partition `[0, njS*RB_A)`), so the gate
always opens eventually.

Reachability: MID covers the scored `decode 16` (bs16, weight 60) shape and any nearby M=9..15 shape; `reread=1`
needs one local expert to take ≥ 9 of the launch's routes. The busiest-GPU relabel makes that common at bs16: in a
CPU-only check of `reference.generate_input` over 300 seeds, the busiest GPU's hottest local expert takes ≥ 9 routes
in 35% of normal routings and in all skewed ones (the author's explicit `bs16 one expert 16 tok` and
`bs16 one expert 9 tok + rest` tests are the extremes). Timing-dependent: the two bands are
cost-matched and concurrent, so the usual exposure is the sibling band's in-flight tail (a few blocks per CTA), not
its whole half; but nothing bounds it, and the load is a full 4096-column read at the gate.

### Why the author's PASS does not see it

`unitready/local_check.py:139-143` runs `kernel_fn` 3× on the **same** `data` and checks only the 3rd output. The
stale values are then exactly the previous launch's correct values for that same input, so the case at
`local_check.py:130` (`bs16 one expert 16 tok (MID split J=2)`) passes even though launch 1 can read the zeroed
`inter`. The judge's timed reps are fresh inputs and each is checked (`TASK.md:75`, "Fresh inputs"; `reference.py:29`,
"each is checked"), which is exactly the case this hides.

### Fix direction

Credit the jobs that were actually computed: accumulate per-job counts over `rr_unit(a0+q)` for `q < nA` and add
them at `q == nA-1`. The WGS path already does this from the physical unit (`doneAs[j*16+(ub>>1)]` with
`j = pd.u >> UBL`, `cand_rr.py:3157`, `3208`), which is why the WGS stage reorder does not have this hole.

## 2. F2 — the WGS build is unlaunchable (recorded; measured by the author, not re-run here)

`cand_rr.py:3524-3529` replaces `__launch_bounds__(NTL, 1)` with `__maxnreg__(112)` for the WGS build; `NTL` is
576 (18 warps, `cand_rr.py:535-536`). At 112 registers a warp needs 3,584 registers; 5 warps on one SMSP
(18 = 5+5+4+4) need 17,920 > 16,384, so no block can be placed, and the driver's per-CTA check is stricter still
(it charges roundUp(18,4) = 20 warps' worth, 20 × 3,584 = 71,680 > 65,536). Cooperative occupancy is 0. The
base's 96 registers charge 20 × 3,072 = 61,440 and fit, which is why only the candidate dies.
Measured by the author's job `0611`: `moe_fused cooperative launch (mode 1, grid 132): too many blocks in
cooperative launch` on the first bs32 launch (`HANDOFF.md:35`); the handoff's SASS note that the whole-kernel
allocation rose from 96 to 112 (`HANDOFF.md:29`) and `WGS 112 registers / 0 spills` (`HANDOFF.md:17`) are the same
pressure. Consequence:
bs32/bs128/bs256 (and the bs33/bs257/bs128-skew tests) never run. A cap of 96 registers (the base's allocation;
with the 8-register/thread allocation granularity, 100 already rounds to 104 and fails) would fit, as would a
512-thread block (4 warps per SMSP) at 112.

## 3. Cleared after reading (not findings)

- `rr_unit` (`cand_rr.py:768-783`) is a bijection per expert group (`rel → (rel%chunks, rel/chunks)`); the group
  scan matches the `jE` ordering built at `cand_rr.py:866-873`, so no unit is dropped or duplicated.
- Every unit→job conversion on a path reachable in a `reread` build applies `rr_unit` with that phase's `upj`:
  `ring_issue` (`1073`), `skinny_ring_ws` (`2383-2390`, `2528-2534`, `2649/2652`, `ws_issue` `2583`), WGS producers
  (`2982`, `3020`), `wgs_seg` (`3343`), WGS debug (`3426`). The two unpatched conversions (`skinny_ring`
  `1471-1527`, `fat_stream` `1778-2106`) are dead for a `reread` build: MID/TINY use `OKC_WS=1` (so `skinny_ring`
  is not used) and have `nfj = 0` (`OKC_SPLIT`, `cand_rr.py:852`), and WGS calls neither.
- WGS stage model: `wgs_stage_at`'s reread branch (`3380-3402`) is the cost-order inverse of `rr_unit`
  (`rel = ub*chunks + (j-j0)`); positive costs make it monotone, so `wgs_range` (`3409-3414`) tiles
  `[0, nj*stages)` and `wgs_cta_of` (`3435-3445`) returns the CTA holding the stage. The `slot` change
  (`3343-3345`, `gs - s0` instead of `u << 4`) is algebraically identical when `reread=0` and is the logical unit
  base otherwise, so the fixup owner is the CTA holding the unit's first stage.
- WGS `doneAs` is credited from the physical `pd.u` (`3157`, `3208`) and waited per (physical job, phase-B stage)
  (`3030`); the designated-finisher chains are acyclic (phase A downstream waits on upstream, phase B the reverse).
- `doneA`/`doneAs` are reset after the grid barrier (`3824`, `3827`), so no cross-launch state.
- FAST1: `n1` is zeroed when any expert exceeds `SK_T` (`3589-3595`) and is read only inside the lane-0 issue block;
  the `fex` ballots run before that assignment but are warp-uniform and unused once `n = 0` — no divergent ballot.
- `S.reread` is written by tid 0 after `CTA_SYNC` (`891-896`) and read by the helper/producer warps only after
  their `WS_JOIN` (`3743`, `2628` region), so the flag itself is ordered.
- M=385: host chunks at `MMAX=384` (`4714`, `4748-4751`) while the build is chosen from the full M; the 1-token
  chunk then runs with one job, `reread=0` and `rr_unit` identity, i.e. base-identical on every reread-gated
  branch (the `slot` line is algebraically the same). Empty experts are not in the job table; the group scan
  skips them. Single hot expert: covered by F1 (MID) and correct in WGS (physical credits).
- `__maxnreg__(112)` is only compiled in the WGS build (the MID/TINY builds keep
  `__launch_bounds__(NTL, 1)`, `NTL=288` with the helper warp), so the 112-register placement issue does not touch
  MID/TINY.

## 4. Notes (not findings)

- With `reread`, the physical job alternates within a CTA's range, so `curj` flips every unit
  (`cand_rr.py:2382-2390`, `2412-2420`) and `load_x_regs` re-reads the job's x rows for **every** unit (64 KB per
  CTA per unit). That is a large extra L2 stream that works against the reorder's L2 goal; it is a performance
  question, not a correctness one, and it is worth measuring beyond the author's single-seed box numbers.
- `local_check`'s 3-launch/same-input pattern hides first-launch races in general (see F1); checking launch 1, or
  alternating two inputs, would have shown it.
