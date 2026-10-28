# Independent correctness + efficiency review — `cand_vj_np1b.py` (np1 + K6/K7)

**Reviewer:** DeepSeek V4.1 Flash (independent reviewer; np1 was reviewed by the same reviewer as CLEAN WITH NITS)
**Date:** 2026-10-28
**Target:** `problems/decode_layer/rebase/cand_vj_np1b.py`
md5 `5e530be356b7a493b1953cf029dce453`, sha256 `0a19d4da8d8b879ebe9344a0b9095c2f71a688afffcb2d9fbaecf16b6a2eff4b`, 14,300 lines
**Predecessor:** `cand_vj_np1_frozen.py` md5 `eb7250df366ed351cb548c64618dfbe0`, sha256 `080eb104…bdc942` (unchanged)
**Base:** `cand_vj_base.py` md5 `4ecfc001c886769d18a650d69516d71a`; upstream `h200/vjeux_cmp/vjeux/muse_decode_layer.py` (v157e)
**Generator:** `rebase/make_h1.py`, step `build_np1b` (lines 689–735), chained off the frozen np1 output
**Repo state:** HEAD `71bbeeb`; all tracked files under `problems/decode_layer/rebase` are unmodified (`cand_vj_np1b.py`
itself is tracked clean); the only untracked entries there are the team's np2 lab artifacts (`ab_np2.json`, `out_np2/`,
`out_aa4/`, …), untouched by this review.

**Scope:** read-only. No `okc` call, no GPU execution, no candidate edit. The local box is sm_120 and cannot execute
sm_90a cubins, so runtime evidence is the existing H200 records; everything new here is CPU-side (AST/byte/SASS/ptxas)
plus an independent recomputation of the stored A/B data. The only file written is this report.

---

## Verdict: **CLEAN WITH NITS**

The delta is exactly K6 + K7 (plus three `load_inline` extension-name strings). Both changes are correct, complete for
the handoff they target, and cheap: the five nit-level points below are micro-placement, redundancy and documentation
issues, not defects. Measured cost is inside the team's A/A noise band overall (+0.08% [−0.05%, +0.19%] vs an A/A
control that itself reads +0.07%), with one marginal +0.20% [+0.02%, +0.39%] on the single shape whose hot kernel is
the fenced one.

| # | Severity | Area | Finding |
|---|---|---|---|
| N1 | NIT (efficiency) | x-producer | The reader-side fence runs once per *stage*; in phase A the acquire is once per *job* (`j != curj`), so a per-acquire placement is equally correct and runs once per 16-stage row unit instead of 16 times. Not worth changing: the lane is the idle producer lane and the measured total is ≲0.2% of a layer. |
| N2 | NIT (redundancy) | `wgs_flush` | The `!PB` fence at 8053 also executes for `kind == 2` (a split share that performed no `xB` store). Rare path, harmless. |
| N3 | NIT (doc) | `wgs_range` | K7's invariant `nj == 0 <=> tot == 0` is implicit; a one-line comment would help the next reader. |
| N4 | INFO (pre-existing) | `wgs_split` | With `g0 == g1 == 0` it computes `(g1 - 1) >> 4` on −1 (implementation-defined, not UB; the value is unused and short-circuited). So "already safe at nj = 0" is true *in practice*, not by an explicit guard. Unchanged by this delta. |
| N5 | INFO (doc) | fence form | `fence.proxy.async.global` is the *bi-directional* proxy fence: per PTX 9.4 it "take[s] effect within a single thread … and compose[s] with other forms of synchronization". The reader-side fence is therefore part of the ordering argument, not merely belt-and-braces. Keep it; do not "optimise" it away on the strength of the writer fence alone. |

---

## 1. Reproducibility and the delta (CHECK 1)

### 1.1 Regeneration is byte-exact

`make_h1.py` + `cand_vj_base.py` copied to an empty directory and run there (`/tmp/opencode/np1b/regen`):

| generation | md5 | equals in-repo file |
|---|---|---|
| base | `4ecfc001c886769d18a650d69516d71a` | yes |
| h1a | `55157377332d19699312f983e7857799` | yes |
| h1b | `35d6e678477ced0bcbaa651b7984edb6` | yes |
| np1_frozen | `eb7250df366ed351cb548c64618dfbe0` | yes |
| **np1b** | **`5e530be356b7a493b1953cf029dce453`** | **yes** |

The np1 md5 the brief names (`eb7250df`) still regenerates, and np1b regenerates from it — the K6/K7 build is a
single deterministic step, not a hand edit.

### 1.2 AST / literal-hash diff of np1 → np1b (independent of `review_hunks.py`)

Parsed both files with `ast` (no import). 289 top-level items in each, same order, no added/removed item.

Changed items (4): `_att7`, `MOE_CUDA_SRC`, `_ma_ext`, `bfp__get_ext`.
The three function changes are one string each — the `load_inline` name, for cache-busting:

```
np1_muse_att_v298w1_            -> np1b_muse_att_v298w1_
np1_dl_okc_moe_w4a16_v216x_     -> np1b_dl_okc_moe_w4a16_v216x_
np1_dl_okc_bf16proj_v86y4_      -> np1b_dl_okc_bf16proj_v86y4_
```

Literal multisets over the whole file: strings 1464/1464 with exactly those 4 replaced (`MOE_CUDA_SRC` 169,503 →
170,352 bytes; the three names), **numeric literals 2,943/2,943 identical (2,782 int + 161 float), none added, none
removed, none changed**; no bytes literals. `MOE_CPP_SRC`, `ATT7_*`, `bfp_*` are byte-identical.

The complete executable CUDA delta (comments stripped, whitespace collapsed, string literals preserved) is six hunks:

| # | where (np1b line) | content |
|---|---|---|
| 1 | 5629–5634 | `NP_GLOBAL_PROXY_FENCE` macro (`fence.proxy.async.global`, arch ≥ 900) |
| 2 | 7934 | reader fence in `wgs_xproducer`, after the `xready`/`doneAs` acquires |
| 3 | 7991 | writer fence in `wgs_gather`, before `CTA_SYNC()` and tid 0's `xready` release |
| 4 | 8053 | writer fence at the top of `wgs_flush<PB>` (`!PB`), before the 128-thread barrier and `doneAs` release |
| 5 | 8107 | writer fence in the split-unit finisher (`!PB`), after the epilogue, before its `doneAs` release |
| 6 | 8288 | K7: `if (nj == 0) { g0 = g1 = 0; return; }` at the top of `wgs_range` |

That is K6 (items 1–5) and K7 (item 6) and nothing else — **CHECK 1: CONFIRMED.**

### 1.3 The same conclusion from the SASS

Compiled the extracted `MOE_CUDA_SRC` of both files with the judge's define set (`-DOKC_NS=3 -DOKC_FNST=4 -DOKC_NSF=3`,
`MOE_DEFINES`, `-DOKC_PRMTSC=1 -DOKC_DQ7=1`) for `-gencode=arch=compute_90a,code=sm_90a`, with explicit
`moe_fused<true>/<false>` instantiation (the host launcher lives in the pybind half of the literal, which is not needed
to inspect device code). Both compile clean; **96 registers, 0 spill stores/loads, 16 barriers** for both kernels in
both files (matches the note's "stays at 96 registers").

Per-kernel instruction counts and opcode delta (`moe_fused<false>` and `<true>` are identical):

| | np1 | np1b | delta |
|---|---|---|---|
| instructions | 21,831 | 21,862 | +31 |
| `FENCE.VIEW.ASYNC.G` | 0 | **20** | +20 |
| `ISETP.NE.AND` / `STS` / `STS.64` / `IMAD.MOV.U32` / `RET` / `NOP` | — | — | +1 / +3 / +1 / +4 / +2 / +1 |
| `BRA` | — | — | −1 |

i.e. **20 fence instructions plus the net 11-instruction K7 early-out and nothing else changed** — no scheduling or
register reshuffle elsewhere. `FENCE.VIEW.ASYNC.S` (the K2 coherency fences) is 66 in both, unchanged.

---

## 2. K6 — is the generic→async handoff correct and complete? (CHECK 2)

### 2.1 Inventory: who writes `xA`/`xB`, who reads them through the async proxy

* `xA` (`p.xA`, global): written **only** by `wgs_gather` (generic `STG.E.128`), read **only** by
  `cp.async.bulk.shared::cluster.global` in `wgs_xproducer` (phase A, `xsrc = p.xA`).
* `xB` (`p.xB`, global): written **only** by `wgs_epi_tile<false>` (generic bf16 stores, both the whole-unit path in
  `wgs_seg` and the split-unit finisher in `wgs_flush`), read **only** by the same bulk copy (phase B,
  `xsrc = p.xB`).
* Publication: `red.release.gpu.global.add.s32` on `xready[j]` (phase A, rows) and `doneAs[j*16 + st]` (phase B, one
  per half-stage, 8 arrivals); consumption: `ld.acquire.gpu.global.b32` in the producer warp's lane 0, then the TMA
  issue. The acquires are at 7928 (`xready`) and 7931 (`doneAs`); the releases at 7998 (`xready`) and 8058 / 8109
  (`doneAs`, whole-unit and split-unit flush).

I checked the other four TMA reads in the MoE source (`ring_issue`, `fat_issue`, the WGS weight producer
`wgs_wproducer`, the FAST1 pre-issue): every source is a prepare-time weight buffer (`p.wA*`/`p.wB*`), never written by
the timed kernel. The only other in-file TMA reads (attention page table at 2052, K/V `tma_row` at 2233/2234, bf16_proj
`bulk_g2s`) read host/prepare-time data or tensors written by an earlier kernel (kernel boundary / `griddepcontrol.wait`).
So `xA`/`xB` really are the only in-kernel generic-write → async-read handoffs, and covering them covers the finding.

### 2.2 Why a fence is required at all (not just conservatism)

PTX ISA 9.4 §9.7.10.28.2 (Async Proxy): *"The `cp{.reduce}.async.bulk` operations are performed in the asynchronous
proxy … Accessing the same memory location across multiple proxies needs a cross-proxy fence. For the async proxy,
`fence.proxy.async` should be used to synchronize memory between generic proxy and the async proxy."*
§9.7.15.4 (`membar`/`fence`) defines `.proxykind = { .alias, .async, .async.global, .async.shared::{cta,cluster} }` and
states that bi-directional proxy fences **"take effect within a single thread and therefore do not have a `.scope`
qualifier. Their cross-proxy synchronizing effect composes with other forms of synchronization according to the rules of
the Memory Consistency Model."**

Two consequences the implementation gets right:

1. **It is a per-thread fence** → every lane that wrote `xA`/`xB` must execute it, not just the releasing lane. np1b's
   writer fences sit in all threads *before* the collective barrier (`CTA_SYNC()` = `bar.sync 1, 512` for 512 consumers,
   `bar.sync 3+wg, 128` per warpgroup), and the SASS shows them **unpredicated, immediately before** those barriers — so
   the pattern does not have the lane-0-only defect that `dev/research/ARGON_lds_tma_war_2026-10-27.md` documents for a
   fence placed after a warp sync.
2. **It composes with release/acquire** → the GPU-scope release/acquire on the counters carries the ordering to another
   CTA. np1b also fences on the *reader* side, which is the right reading of "the thread that performs the async access
   needs the edge" (see N5: do not remove it).

### 2.3 Per-site check

| site | writers covered | fence before release? | divergent/conditional? |
|---|---|---|---|
| 7991 `wgs_gather` | all 512 consumer threads (only `tid < NT` reach the body; the two producer warps `return` at 8398–8402) | yes: fence → `CTA_SYNC` → tid 0 `red.release` `xready[j]` per job | unconditional |
| 8053 `wgs_flush` top | every thread of the warpgroup that wrote the deferred unit's `xB` | yes: fence → `bar.sync 3+wg,128` → `wt==0` `red.release` `doneAs` | `pd.kind != 0` and `PB` are uniform across the warpgroup |
| 8107 split finisher | the finisher warpgroup, right after its `wgs_epi_tile` loop | yes: fence → `bar.sync` → `wt==0` `red.release` `doneAs` | `!PB` (template) |
| 7934 `wgs_xproducer` | n/a (reader) | after `ld_acquire` of `xready` (phase A) and `doneAs` (phase B), before `mbarrier.arrive.expect_tx` + `cp.async.bulk` | lane 0 of the x-producer warp only, which is the only lane that issues x TMAs |

Deferral does not open a hole: any thread that writes `xB` sets a pending record (`pd.kind = 1` whole unit, 2/3 split),
and `pd` is flushed either behind the next segment's group `OKC_WGSFCI` or at the end of the phase — both after the
store, both before the only two `doneAs` increments in the file. `pd` never carries across a phase (`wgs_phase` starts
from `{0,0,0,0}` and the phase-end flush clears it). There is no path where a release precedes the fence for stores it
publishes.

### 2.4 SASS confirmation (check 2's second half)

`cuobjdump -sass` on the sm_90a cubin — 20 `FENCE.VIEW.ASYNC.G` per kernel instantiation (1 gather + 18 inlined
`wgs_flush` copies, 9 inline contexts × 2 sites + 1 x-producer), 0 in np1. The three neighbourhoods:

```
gather      @0x5ec0  STG.E.128 ...                       // the gather's xA stores
            @0x5f00  FENCE.VIEW.ASYNC.G
            @0x5f10  BAR.SYNC.DEFER_BLOCKING 0x1, 0x200  // CTA_SYNC over the 512 consumers
            ...
                     @P0 MEMBAR.ALL.CTA / MEMBAR.ALL.GPU  // tid 0's red.release(xready)

flush       @0x87c0  @!P0 STG.E ...
            @0x87d0  FENCE.VIEW.ASYNC.G
            @0x87e0  BAR.SYNC.DEFER_BLOCKING R19, 0x80   // warpgroup barrier
            @0x8890  @P0 MEMBAR.ALL.CTA / MEMBAR.ALL.GPU // wt 0's red.release(doneAs)

x-producer  @0x57d60 NANOSLEEP / @0x57d70 LDG.E.STRONG.GPU + CCTL.IVALL (acquire loop)
            @0x57db0 FENCE.VIEW.ASYNC.G
            @0x57e80 SYNCS.ARRIVE.TRANS64                // mbarrier.arrive.expect_tx
            @0x57ee0 UBLKCP.S.G                          // cp.async.bulk.global->shared
```

The acquire is `ld.acquire.gpu.global.b32` (helper at 5781) and the release `red.release.gpu.global.add.s32` (7998,
8058, 8109) in source, so
the chain fence→barrier→release→acquire→fence→TMA is complete at GPU scope.

### 2.5 Build coverage

| build | defines | np1b compiles sm_90a | fences emitted |
|---|---|---|---|
| WGS main (judge path, M ≥ 17) | `-DOKC_NW=16 -DOKC_FAST1=0 -DOKC_EPI4=0 -DOKC_WGS=1` + PRMTSC + DQ7 | yes, 96 reg | 20 |
| tiny / tiny2 / mid | `OKC_WS=1` variants | yes, 142/142/144 reg | 0 (WGS code compiled out; macro defined but unused) |
| non-WGS main fallback | `-DOKC_NW=16 -DOKC_FAST1=0 -DOKC_EPI4=0` (no WS/WGS) | yes, 128 reg | 0 (macro not even defined — it sits inside `#if OKC_WS || OKC_WGS`, and no use survives) |

Also compiled the same fence in isolation for `compute_120a`: accepted (`FENCE.VIEW.ASYNC.G`), so the arch guard does not
break a Blackwell dev box (the WGS kernel itself needs wgmma and stays sm_90-only, as before).

**CHECK 2: the fences are correct and complete for every writer lane and for the issuer.**

---

## 3. K7 — is the zero-job early return safe? (CHECK 3)

Reachability (verified in the Python, 14274–14280): `_after_attention` (the file's `kernel_fn`) picks the extension once
with `ext = _moe(T)` and then loops `for m0 in range(0, T, _MA_MMAX)` with `_MA_MMAX = 384`, so **T = 385 runs the M = 384
chunk and then an M = 1 launch on the same WGS extension**; if that token's 8 routes are all `-1` (another GPU's experts)
the launch has `nj == 0`.
Same for T = 392/512 and any nearby length with an all-foreign tail chunk. The scored shapes launch a single chunk
(T ≤ 384), so they cannot produce an empty tail; and they cannot be all-foreign either, because the judge derives
`local_start` per input from that input's busiest 32-expert range (`reference.py` `case_fields` / `_busiest_load`), so a
whole call always keeps at least one local route. K7 is therefore a tail-chunk fix for the scored set — but a real one
for nearby lengths, and it costs one branch.

Semantics of the guard:

* `nj == 0 <=> tot == 0` (a job only exists with `cnt >= 1`, `S.jC[j] >= 1`), so `g0 = g1 = 0` is exactly what the
  general formula degenerates to (`wgs_stage_at(0) == 0` for every `c`, and the `c == G-1` branch is `nj << 9 == 0`).
  The guard removes the undefined behaviour without changing any defined case.
* Everything downstream is empty by construction: `wgs_prefix(S, 0)` writes `wcp[0]/wcpB[0]/wtot/wtotB = 0`; the jrow
  scan leaves `S.jrow[0] = 0`; `wgs_gather` gets `R = 0` (no stores, no `xready` releases); the weight and x producers
  loop `i < g1 - g0 == 0` times; `wgs_phase` breaks immediately (`wgs_split(pb,0,0) == 0 >= ge`), the pending record is
  empty so the phase-end `wgs_flush` returns at once; `wgs_cta_of` (which divides by `tot`) is never reached because it
  needs a split unit.
* The parts that must still run do run: `griddepcontrol.launch_dependents`, the grid barrier, the counter/flag zeroing,
  and the `OKC_WGSFINSS` final pass, which walks **all** `p.M` tokens of the chunk and writes `out` unconditionally
  (`S.pos[...] == -1` leaves the accumulator at 0 → the row is exactly zero, which is what the reference expects for a
  token with no local route).
* No other unset-`S.jC` read exists: every other `jC[...]` use is inside a loop over jobs (`j < nj`) or over stages
  (now empty). SASS of `wgs_ranges` (`<false>` and `<true>`, same code) shows the zero path directly:

```
@0x5b0f0 ISETP.NE.AND P1, PT, R2, RZ      // nj != 0 ?
@0x5b150 @!P1 BRA .L_x_968                 // nj == 0 -> skip both wgs_range bodies
.L_x_968: STS [UR5+0x914], RZ ; STS.64 [UR5+0x918], RZ ; STS [UR5+0x920], RZ ; RET
```
i.e. `S.wgr[0..3] = 0` and return, with no `LDS` of `S.jC` (offset 0x1680) on that path (np1 has no such path).

Evidence quality: `lab/moe_empty_chunk.py` genuinely builds the case (`ids[384] = -1`, M = 385, after differently
routed M = 300/64/200 calls, 6 iterations) and asserts the strong property (`out[384]` exactly 0, rows 0–383 within 2e-2
of Marlin, all finite). The notes' 0138/0139 runs report ALL OK for both np1 and np1b, and 0140/0141 memcheck/synccheck
0 errors for np1b — consistent with "np1 happened to produce empty/inverted ranges; K7 removes the UB".

**CHECK 3: K7 is safe** (and strictly a reduction in undefined behaviour, with no change in any defined case).

---

## 4. Efficiency (CHECK 4)

### 4.1 Independent recomputation of the block A/B

I did not take the notes' "NOISE 1.0008, A/A ±0.15%" on trust: I recomputed from the raw block JSONs with my own
script (per block × shape: median of paired per-rep ratios `B/A`; judge weights sliding 46 / full 16; geomean over
shapes; Student-t interval over the 6 block geomeans, seed-independent).

| | geomean B/A | 95% CI | blocks |
|---|---|---|---|
| np1b vs np1 | **1.00080** | [0.99950, 1.00190] | 0.99950 1.00098 0.99950 1.00170 1.00156 1.00158 |
| A/A (np1 vs rebuilt copy, same time window) | **1.00069** | [0.99992, 1.00146] | 0.99943 1.00157 1.00085 1.00040 1.00074 1.00116 |

These reproduce `results/verdict_np1b.json` (geo 1.000804, aa geo 1.000692; the stored interval uses the team's
bootstrap+t, mine a plain t over the six block geomeans, hence the slightly wider low end) — and note the A/A arm is
*itself* +0.07%, so np1b's +0.08% is indistinguishable from the harness bias. Per shape, against that shape's own A/A
(difference of log ratios, Welch t, df ≈ 10):

| shape (T) | A/A | np1b | np1b − A/A [95% CI] |
|---|---|---|---|
| decode 1 sliding (1) | 1.0050 | 1.0032 | −0.17% [−0.79, +0.45] |
| decode 1 full (1) | 1.0052 | 1.0055 | +0.04% [−0.47, +0.54] |
| decode 16 sliding (16) | 0.9990 | 0.9975 | −0.15% [−0.65, +0.36] |
| decode 16 full (16) | 1.0018 | 1.0024 | +0.05% [−0.05, +0.16] |
| decode 32 sliding (32) | 0.9997 | 1.0003 | +0.06% [−0.26, +0.39] |
| decode 32 full (32) | 0.9983 | 1.0010 | +0.27% [−0.26, +0.79] |
| verify 1 sliding (8) | 1.0005 | 1.0012 | +0.07% [−0.43, +0.57] |
| verify 1 full (8) | 1.0050 | 1.0016 | **−0.34% [−0.66, −0.01]** |
| verify 16 sliding (128) | 0.9999 | 1.0002 | +0.03% [−0.43, +0.49] |
| verify 16 full (128) | 0.9978 | 0.9989 | +0.11% [−0.07, +0.28] |
| **verify 32 sliding (256)** | 0.9980 | 1.0000 | **+0.20% [+0.02, +0.39]** |
| verify 32 full (256) | 1.0023 | 1.0023 | −0.01% [−0.23, +0.22] |

This matches the notes' per-shape claims exactly. The only fence-attributable candidate is verify 32 sliding (+0.20%);
verify 1 full is T = 8 → the tiny2 build, which contains **zero** `FENCE.VIEW.ASYNC.G` (verified in SASS), so its −0.34%
cannot be K6 (and is one of twelve marginal intervals, at the edge of resolution).

### 4.2 Is any fence on a hot path where a cheaper correct placement exists?

Context from the judge profile (`profiles/cand_vj_np1b.d0f244ec08ab45af.txt`, profile 10 = verify 32 sliding): the fenced
kernel is `moe_fused<true>` at **190.9 µs of 328.1 µs = 58.2%** of the layer. So +0.20% of the layer is ≈ **+0.34% of
the MoE kernel**, ≈ 0.65 µs per call over a grid of ~130 CTAs — i.e. ≈5 ns of extra fence time per CTA for the whole
call, spread over every fence execution in it. Each fence is individually at the noise floor; only the aggregate is even
measurable.

Site by site:

* **`xB` writer fences (8053, 8107)** — not hot, and already at the cheapest correct point. The `doneAs` release is
  deliberately *deferred* (flushed behind group `OKC_WGSFCI` of the next segment or at phase end), which gives the
  epilogue stores maximal time to drain naturally before the fence has to order them. Moving the fence earlier (next to
  the stores) would only add stall; a single fence per thread per flush already covers all of that thread's earlier
  stores (the fence is not per-store).
* **`xA` gather fence (7991)** — one per thread per call, immediately before the barrier that precedes the release.
  No cheaper correct placement exists (each writing thread must fence, and it must be before the release).
* **x-producer fence (7934)** — one per stage, but on the single lane of the dedicated x-producer warp, whose job is to
  sleep on mbarriers; the ring is 3 slots deep, so this lane is normally waiting, not issuing. Strictly cheaper
  equivalent: in phase A the acquire is per job (`j != curj`), so the fence could live inside that branch (once per
  16-stage row unit instead of once per stage); in phase B the acquire is per stage, so it must stay. At T = 256 the
  whole grid runs ~512 stages (~4 per CTA), so the saving is a couple of executions per CTA per call — far below the
  measurement floor. **Recommendation: leave it** (see N1).

Nothing else changed: no new fence in the wgmma inner loops, no fence in the tiny/tiny2/mid builds, register count and
spill count unchanged, and the non-fence codegen is bit-identical (opcode delta = 20 fences + the K7 branch).

**CHECK 4: no fence sits on a hot path, and the places that could theoretically be cheaper are below resolution; the
observed +0.08% overall is inside the A/A band.**

---

## 5. Evidence audit (what I could verify locally)

| claim in `NOTES_np1b_np2.md` | my check |
|---|---|
| judge `d0f244ec08ab45af` = this file, 2.0721×, 13/13, prepare 93.8 s | `profiles/cand_vj_np1b.d0f244ec08ab45af.{txt,json,log}` present: `speedup 2.0720865567667373`, CI [2.0410, 2.1032], `tests 13/13 passed`, `[np1b] prepare 93.8s … moe_bad []`, `[np1b] moe vs Marlin … 'main': '5.69e-03'`. The log carries np1b-only tags (`[np1b]`) and the coop sweep covers M = 1…384, so the fenced WGS build was exercised and numerically accepted at prepare time. |
| block A/B 0144–0157, NOISE 1.0008, A/A ±0.15% | recomputed independently, §4.1 — matches. Raw data exists (`lab/results/out_np1b`, `out_aa3`, `ab_np1b.json`, `verdict_np1b.json`), 6 blocks × 40 interleaved reps, AB/BA alternation. |
| finding-2 regression 0138–0143 | test source (`lab/moe_empty_chunk.py`) builds the exact case and asserts the strong property; results are in the team's job log (not re-runnable here, no GPU of the right arch). |
| gate 0158 / soak 0159–0160 | not reproducible locally (sm_120 box, judge kernels sm_90a); noted as accepted-on-report. |

The submitted artifact is the file under review: `cand_vj_np1b.py` is committed clean at HEAD, the profile's
`submission` path points at it, and the md5 in the notes matches. (The okc record does not embed a content hash, so this
is path + tag + timing consistency rather than a cryptographic proof.)

---

## 6. Nits (all optional)

* **N1** — `7934`: per-stage fence on the x-producer lane. A per-acquire placement (inside `if (j != curj)` for phase A,
  unchanged per stage for phase B) is equally correct and cheaper. Below measurement resolution; do not touch a
  correctness-critical delta for it.
* **N2** — `8053`: the `!PB` fence also runs for `kind == 2` shares (which wrote nothing to `xB`). Harmless; narrowing it
  would add a branch on a rare path.
* **N3** — `8288`: state the invariant `nj == 0 <=> tot == 0` in the comment (a job always has `cnt >= 1`), so a future
  reader does not have to re-derive why `0,0` is the right degenerate range.
* **N4** — pre-existing, unchanged: `wgs_split(pb, g0, g1)` computes `((g1 - 1) >> 4)` on `g1 == 0` (−1, arithmetic,
  implementation-defined; the value is unused because `(g1 & 15) != 0` short-circuits). The notes' "already safe" holds
  in practice; an explicit `g1 <= g0` early return would make it safe by construction.
* **N5** — keep the reader-side fence. It is not redundant decoration: bi-directional proxy fences are per-thread
  (§9.7.15.4), so the thread that issues the `cp.async.bulk` needs its own edge after the acquire. A future "remove one
  fence to save time" change should be rejected; the measured cost does not justify the risk.

---

## 7. What this review did not do

* No GPU execution: no memcheck/synccheck/racecheck, no soak, no gate — those are the team's 0138–0160 records. The
  local box is sm_120 and cannot run the sm_90a WGS cubin.
* No `okc` submission or check; no attempts/limits consumed.
* ptxas here is CUDA 13.4 against the judge's 13.0; the reported 96-register/0-spill result matches the team's own local
  sm_90a note, and the fence instruction selection (`FENCE.VIEW.ASYNC.G`) is not version-sensitive.
* Not re-litigating np1 itself (reviewed separately as CLEAN WITH NITS); this review covers only the delta and the
  places the delta touches.

**Bottom line:** ship it. K6 installs the documented generic→async handoff on both `xA`/`xB` publication paths with the
fence on every writer lane before the release and on the issuer after the acquire; K7 turns an undefined `S.jC[0]` read
into the correct degenerate range with all joins intact; the file regenerates byte-exactly, compiles to 96 registers with
no spills, and the measured cost is inside the A/A band.
