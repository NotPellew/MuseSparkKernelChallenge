# Second opinion — `IDEAS_decode_2026-10-27.md` (decode_layer, row `cand_o10k_cz_frozen.py`)

Independent review. No GPU, no `okc`, no ssh, no edits. Everything below was re-derived from the row's source,
its judge profile (`profiles/cand_o10k_cz_frozen.50a62b8b7d9f427b.txt`), `reference.py`, `TASK.md`,
`problems/decode_layer/NOTES.md`, `dev/research/OVERHEAD_SWEEP_2026-10-27.md` and `IDEAS_crosscut_2026-10-27.md`.
Where a number differs from the list, the recomputation is shown.

**Headline.** Two facts that the list gets wrong move almost every bandwidth idea:

1. The harness floor is **4.8 TB/s, not 4.17** (proof in §0.1). The list's 4.17 is backed out of its own byte
   count, which is ~15 % below what `reference.py` charges.
2. The projections are **not at 1.5–3.1 TB/s**. They are at **one rate ≈ 3.6–3.9 TB/s plus a 2.1–2.5 µs fixed
   cost per launch** (§0.2). The 1.51/2.29/3.06/1.98 spread is that fixed cost divided out, on *pre-cz bf16*
   byte counts taken from a *different file*.

Consequences: I1 is real but worth **+1…+2.9 %**, not +5. Its d1/v1 deltas are ~5× high (it starts from the 53.9 µs
LAB-CT *iso* sum, measured pre-cz on `cand_r4c_frozen.py`, instead of the row's 38.4 µs), while its d16/d32
deltas are about right; the sum only survives because the two errors partly cancel. I2 is **already shipped** in
this row. The cheapest real lever in the file is not on the list at all: **extend the shipped 12-bit compression
to `o` (all buckets ≤ 32) and to `qkv`/`unpooler` at bucket 32** (+1.1 %, effort S).

---

## 0. The two facts

### 0.1 The floor rate is 4.8 TB/s (the list's 4.17 is a derivational artefact)

`reference.py:681–697` charges pure bytes at `hw["hbm_bytes_per_s"]`, and `h200/replica_core.py:59` sets
`JUDGE_HW["hbm_bytes_per_s"] = 4.8e12`. The one place where the byte delta between two scored shapes is
unambiguous confirms it twice:

| pair | Δ floor | Δ bytes (KV only) | implied rate |
|---|---|---|---|
| d1s → d1f | 44.18 − 40.02 = 4.16 µs | (80 000 − 2 048) tok × 2·128 B = 19.96 MB | **4.80 TB/s** |
| v1s → v1f | 66.44 − 62.29 = 4.15 µs | 19.96 MB | **4.81 TB/s** |

(The agentic pairs agree to ~1 % with `AGENTIC_SPREAD = 0.075`, i.e. share 0.925.) `copy_tbps = 4.33`
(`h200/replica_core.py:64`) is the realistic *copy* ceiling; the floor function is the 4.8 spec number.

The list's "d1s: 130 MB dense + 8.4 + 28.3 + 0.6 = 167 MB → 40.0 µs ⇒ 4.17 TB/s" undercounts the reference:
40.02 µs × 4.8 = **192 MB**. So every rate the list derives with 4.17 is ~13 % below what the harness actually
charges, and the projections-vs-floor gap it describes is smaller than it says.

### 0.2 The projection "rates" are one stream rate + a per-launch cost

Taking only rows that are unambiguously one matrix (the compressed qkv+pooler pair share a template and a row)
from the o10k d1s profile:

| kernel | bytes read | µs | raw TB/s |
|---|---|---|---|
| qkv + pooler, `lsk_kernel<1,1,2,false,4,true>` ×2 (12-bit) | 28.31 + 50.33 = 78.64 MB | 26.5 | 2.97 |
| `o` (`_skinny_kernel`) | 16.78 MB | 7.1 | 2.36 |
| unpooler slice (`lsk_kernel<1,1,2,false,2>`) | 8.39 MB | 4.8 | 1.75 |

Fit `t = B/r + c` on the two single-launch rows: 8.39/r = 2.3 ⇒ **r = 3.65 TB/s, c = 2.50 µs**. Predicted for
the compressed pair: 78.64/3.65 + 2·2.50 = **26.56 µs** vs 26.5 measured (0.2 %). Same fit at the other buckets:

| bucket | matrix (µs) | fit | implied r | c |
|---|---|---|---|---|
| 16 | o 6.8, unpooler-cz 16.2, pair 28.7 | exact on o/unp; pair 2.5 µs slow | 3.57 | 2.1 |
| 32 | pooler 19.7, unpooler 19.1, qkv+o (`_skinny`×2) 20.9 | all three within 1.9 µs | 3.9 | 2.5 |

So: **the projections read DRAM at 3.6–3.9 TB/s (75–81 % of the 4.8 spec, 83–90 % of the 4.33 copy ceiling) and
pay 2–2.5 µs per launch.** The 1.51–3.06 TB/s "per-stage bandwidth" headline is what you get by dividing bf16
bytes by (bytes/3.65 + 2.5 µs) — a size effect, not a bandwidth effect. It is not evidence that a GEMV is 3× off
what the hardware can do.

The one remaining piece of real headroom is the 15 % between 3.65 and 4.33, plus bytes (see the cz-extension,
§3.1). The 2.5 µs × 4 launches of fixed cost is the chain lever, and LAB-CT has already closed it
(80.98 < 84.00).

### 0.3 The score model and the per-µs table (re-verified, since every gain below uses them)

Recomputing the 46:16 geomean from the 12 scored medians gives 1.79439 vs 1.7943958 reported, so §0.1 of the
list is exact. The per-µs table also checks: `dgeo = 1/6·w·dt/L_T` summed over all 12 shapes is **0.5884 %/µs**,
matching the list's "1 µs off all 12 = 0.588 %" (largest single-term deviation: d1s 0.1455 vs 0.1447 listed,
0.5 %). So the gains in §2 are as good as their µs deltas, and the interesting errors are all in the µs.

---

## 1. The three questions

### (a) What was divided for the "1.51–3.06 TB/s" projection headline, and is it sound?

**Bytes used:** *uncompressed bf16* weights — qkv 37.75, o 16.78, pooler 67.11, unpooler **8.39 (the T ≤ 8
slice)** — divided by the **isolated-stage graph-replay times from LAB-CT** (`NOTES.md:741`: qkv 19.09, o 7.33,
pooler 21.94, unp 5.54). Three things are wrong with using that as the o10k row's projection rate:

1. **Wrong file.** LAB-CT was measured on the pre-cz row (`cand_r4c_frozen.py`, O6 era). The cz block landed in
   O8-5; at buckets 1/8/16 the o10k row reads **0.75×** the bytes for qkv, pooler and (at 16) unpooler.
2. **Wrong byte count for the shape it is applied to.** `SLICED_MAX_TOKENS = 8`, so the 8.39 MB unpooler slice
   exists only at T ≤ 8. At T = 16/32/128/256 the unpooler is the **full [4096, 8192] = 67.11 MB** matrix — as
   large as the pooler, and 39 % of the 188.75 MB the four T≥32 projections read. The §0.4 table is a d1s table
   (where the slice *is* correct) and §0.5's "projection weights 134.2 MB" is the d1s number (it also contains
   the 4.19 MB fp32 router); a reader carries both into the T≥32 buckets, where the four projections read
   **188.75 MB**. I1's own d16/d32 deltas do use the right bytes — the list just never says so.
3. **No fixed-cost correction.** The per-projection µs are `B/3.65 TB/s + 2.1…2.5 µs`, so the small matrices
   *must* look slow. The ordering 1.51 < 1.98 < 2.29 < 3.06 tracks matrix size, not kernel quality.

The compounding error is #1 × #3 at d1s: I1's −25 µs comes from taking `§0.4`'s 53.9 µs (the LAB-CT *iso* sum of
qkv+o+pooler+unpooler, pre-cz, bf16 bytes, on `cand_r4c_frozen.py`) as the base. The o10k row's projection time
at d1s is **38.4 µs** (`_skinny` 7.1 + `lsk<…,false,2>` 4.8 + the cz pair 26.5), so even the full 4.4 TB/s target
buys −4.8 µs, not −25.

**Recomputed per projection, o10k row, bytes actually read:**

| shape | qkv | pooler | o | unpooler | total µs | rate |
|---|---|---|---|---|---|---|
| d1s/d1f (b1) | 28.31 cz | 50.33 cz | 16.78 bf16 | 8.39 slice | 38.4 | 2.70 raw → 3.65 fitted |
| d16s/d16f (b16) | 28.31 cz | 50.33 cz | 16.78 bf16 | 50.33 cz | 51.7 | 2.82 raw → 3.57 |
| d32s/d32f (b32) | 37.75 bf16 | 67.11 bf16 | 16.78 bf16 | 67.11 bf16 | 59.7 | 3.16 raw → 3.90 |
| v16s/v16f (b128) | 37.75 | 67.11 | 16.78 | 67.11 | 78.7 | 2.40 raw (flop-bound, §I2) |
| v32s/v32f (b256) | 37.75 | 67.11 | 16.78 | 67.11 | 92.0 | 2.05 raw (flop-bound, §I2) |

**Is the "MoE already demonstrates 4.61, so the projections can too" existence proof sound? No.**
LAB-CT's MoE rows are `w13 ×2 experts = 75.50 MB` and `w2 ×2 = 37.74 MB`, but 75.50 = **4 × 18.87** and
37.74 = **4 × 9.44**: those are four expert passes, not two. 4.61 TB/s is therefore 96 % of the 4.8 spec, which
is not a number a kernel that also reads activations and writes outputs produces; either the label is wrong and
the byte count is right (then the kernel is at 96 % of peak — implausible), or the count is 2× high (then it is
~2.3 TB/s). Either way it cannot be used to set a target for the projections, and the projections' fitted 3.65
is *better* than the MoE's plausible DRAM rate at T=1, not worse. The list's central premise is inverted.

**Verdict on (a):** the headline is unsound as a rate comparison, sound as a size-vs-time description. Keep the
`NOTES.md:741` table as evidence that small stages pay a fixed cost; delete "1.5–3.1 TB/s" and "the MoE streams
at 4.61".

### (b) Decode list vs. crosscut ("no independent decode lever")

Crosscut's two load-bearing pieces of evidence:

- **Chain tax 80.98 < 84.00** (`NOTES.md:741–743`, reproduced exactly): plain 91.17 | PDL 88.24 | PDL+32 KB
  80.98 | megakernel 82.98 | sum_iso 84.00. **Supported.** The fused/pre-staged chain already runs below the sum
  of its isolated stages, so at d1s *launch/fusion* headroom is ≤ 0 and a boundary-kernel overlap needs the
  timeline to show gaps that this measurement says are not there. This kills I9, I11, I12 and the ambitious half
  of I5/I7/I8 — it does **not** touch bytes or stream rates.
- **"MoE 78–79 % at T16/T32"** — **not supported.** 132.5 µs is the *profile* MoE sum and 170.9 is the *scored*
  median for the same shape, whose profile total is 229.6 µs. Correct shares: d16s 112.8/193.2 = **58.4 %**,
  d32s 132.5/229.6 = **57.7 %**, d16f 35.1 %, d32f 34.2 %; 71–72 % only at T=256 (v16s, v32s). The MoE dominates
  the T16/T32 sliding layers, but at d16s 30 % of the layer is still projections, and at d1s 47 %.

**Which list does the evidence support?** Neither wholesale.

- Crosscut is right that there is **no independent *launch*** lever and that its XC1 boundary-overlap plan
  should wait for a timeline; and right that the MoE is the biggest single stage. Its leap from "no launch lever"
  to "no independent lever" is wrong: the projections are a decode-owned, byte-level lever at 3.6–3.9 TB/s
  against a 4.33 copy ceiling, plus the uncompressed `o` (16.78 MB read at every bucket ≤ 32 while its three
  neighbours are at 0.75×).
- The decode list is right to rank a projection item first and right that nothing else in the file is worth more
  than ~1 %; it is wrong about *why* the projections are slow and therefore about which projection work pays.
- Note the two lists disagree on the same mechanism: crosscut prices boundary overlap at **+1–2 % decode**, the
  decode list prices I5+I7+I8 at **+0.75 %**. My recomputation sides with the smaller numbers (§I5, §I7, §I8).

### (c) `_ms_fused2` and the `fz` path; combine-into-K2 0.27 % vs 1.9 %

**Code facts, checked line by line:**

- `_ms_fused` (line 3422) contains the `fz` branch and is **never called** (one grep hit, the definition).
- The live path is `_ms_fused2` (3602). It reads `fz` from `_ms_knobs(choice)` (3607) and then:
  `if fz or not (_ms_is_dfl(v1) and _ms_is_dfl(v2)): df = 0` (3612). **This disables `df` (the DFL release
  chain), not `fz`.** `fz` is never read again anywhere in the function; `ext.combine(...)` is launched
  unconditionally at 3630. So the list's conclusion ("the fz path is unreachable") is right, but its mechanism
  sentence is wrong, and the consequence it misses matters for the experiment: **setting `fz=1` today silently
  turns off the DF chain**, so an A/B that only flips `fz` measures "no combine fusion *minus* DF" and will look
  worse than the idea is. The first experiment must pass `df` explicitly or port the branch first.
- `state["fz_ok"]` is never set in this file (only read, and only inside the dead `_ms_fused`). A ported fz must
  set it or the guard keeps it off.

**0.27 % vs 1.9 %.** The `moe_combine` rows are 28.1 µs (v32s), 29.3 (v32f), 20.6 (v16s), 29.6 (v16f), 8.4 (d1s).
At T=1 the work is 131 KB — 8.4 µs is at least 5 µs of kernel latency and/or the K2 wait, so the row is not a
work measurement. At T=256 the byte floor is 37.7 MB / 4.33 = 8.7 µs against 28.1 measured, so ~19 µs is
non-byte time (launch, K2 tail, small-grid latency) and a fused version can only capture the part of it that is
*not* the predecessor's tail. The list's −5…−8 µs at T=256 and −2 at v16s is therefore the right order;
`OVERHEAD_SWEEP` #1's "decode 8–15 at T≥128, 3–8 at T≤32" reads the T≤32 rows as work when they are mostly wait.
**0.27 % (range 0.1–0.5 %) is correct; 1.9 % is not.** The upside, if the TMA-reduce keeps `y` in L2, is ~0.5 %.

---

## 2. Per-idea verdicts

Gains are geomean % of the 1.7944, computed with the list's own per-µs table (re-verified in §0.3).
Venues: **L** = local 5070 Ti sm_120, correctness only | **C** = `okc check` | **H** = tomorrow's
`h200/DEV_SESSION_2026-10-28.md`.

| idea | verdict | corrected gain | P | venue | key correction |
|---|---|---|---|---|---|
| **I1** projections 1.5–3.1 → 4.4 TB/s | **PARTLY** (premise wrong, ceiling right) | **+1.0 … +2.9** | P1 | H (counter first) → L/C | Not a 1.5–3× gap: one rate 3.65–3.9 TB/s + 2.1–2.5 µs/launch. "S=2 → 64 CTAs" is wrong: the T=1 pooler launches **512** CTAs (16 cols/CTA × S=2), so the "12–16 MB in flight, need 3 MB" story is void. Ceiling at the 4.33 copy ceiling: d1 −4.4, d16 −9.6, d32 −6.1 µs ⇒ +2.9 % max, ~+1.2 realistic |
| **I2** cuBLAS algos at 128/256 | **ALREADY-TRIED** (and live in this row) | **+0 (−0.3 … +0.3)** | P3 | — | `LT_FROZEN = {256: qkv 66/27, o 66/20, pooler 66/135}` + `_lt_setup` (12109–12163, called at 12337) is in this row and **ran in the scored job**: `[lt] T256 o: lt; T256 pooler: lt; T256 qkv: lt`. O9-7/LAB13 measured it: **0 at T=128, −10/−17 µs per T256 layer, adopted**. Its "128 µs for 188.7 MB" double-counts: 36.3 µs is already 2 calls ⇒ **92.0 µs, 2.05 TB/s**. At M=128/256 the GEMMs are **flop**-bound (24.4 / 48.9 µs at 989 TF/s; measured 31 % / 53 % of peak), so 12-bit bytes and "1.47 TB/s" are the wrong axis. Remaining work = custom M=128 GEMM = the bf16 track's in-flight `rk_zero`/no-reduce split-K |
| **I3** W2 rate 3.35 → 4.4 | **PARTLY** | **+0.6** (+1.1 max) | P2 | L → C | Arithmetic OK. Mechanism premise wrong: W2's bs1 variant is already `ks=4` (`8,4,1,1,18945`), W13's is `ks=8` — not "a single k-split", and per-task bytes are then *equal*. `_ms_VARIANTS` knobs exist as claimed (`(nw, ks, rb, nt8, dss, adapt, minb)`) |
| **I3b** r19/mkw into bucket 256 | **PARTLY** | **+0.4** | P3 | H | `mkw` does not exist in the decode row (0 hits), so it is the M path, not S. Prepare is ≈202 s of 250 with a 0.9 GB second copy; −4 % of the T=256 MoE is what r19 actually measured |
| **I4** combine → K2 `fz` + TMA reduce | **PARTLY** | **+0.27** (0.1–0.5) | P2 | L → C | See §1(c): `_ms_fused2` *ignores* `fz` and `fz=1` also kills DF; `_ms_fused` dead; `fz_ok` never set. `y` is [T·8, 4096] fp32 = 33.55 MB at T=256, so the read cannot become a 16.8 MB store — it becomes ~33.6 MB of reduce traffic or stays a read; the win is the launch + tail, not half the bytes |
| **I5** `ffn_bnd` → unpooler epilogue | **PARTLY** (mechanism not implementable as written) | **+0.17** cheap / **+0.5** (0.2–1.2) full | P3 | L → C | `cbnd=(1,0,1,1)` already gives the *cluster* boundary at buckets 1/8/16 (`bnd::ffn_bnd` 2.6–6.3 µs); only bucket 32 still runs `_ffn_boundary_kernel` (8.7/8.4). The unpooler is `lsk` with **S=1**, not S=1/4, and at bucket 16 it is the compressed variant with **rbw = 2** (`CZ_LSKC_VARS_ALL[104] = (2,2,2)`) ⇒ 32 columns/CTA, 256 CTAs for the 8192-wide output, so the row norm needs a **grid-wide** sync, not `barrier.cluster`. Cheapest real step: add `cbnd` to bucket 32 |
| **I6** attention merge → o prologue | **PARTLY** | **+0.2** | P3 | H | `merge_tu` 9.4/10.0 µs at v32f/v16f ✓, but **no merge row at v32s** (profile 10) ⇒ the −4 there is unsupported; and `o` at 256 is cuBLASLt, so there is no "prologue" to fuse into — this needs a custom o-GEMM (effort L, two tracks) |
| **I7** `row_norm` → qkv prologue | **PARTLY** (wrong kernel named) | **+0.3** | P3 | L → C | `_row_norm_kernel` is 1.8–2.0 µs (5 of 12 profiles), but it runs *after* the pooler, so the target is **K1/W13's prologue**, not qkv's (the body says K1, the title says qkv). `cbnd[1]` (`_bnd_rownorm_run`) is a *replacement kernel*, not a fusion — forcing it buys nothing |
| **I8** `qkv_post` → attention prologue | **PARTLY** | **+0.07** | P3 | L | 6.9 µs at v32s only: `_qkv_post_kernel` is **absent at v32f/v16s/v16f** (already folded into the wv9 full-layer prologue), so the −3/−3 split is wrong. `wv8f` precedent still applies |
| **I9** router → pooler fusion | **VERIFIED** (closed) | 0 (+0.06 ceiling) | drop | — | All LAB12 numbers reproduce (91.4/88.8/89.2; 166.7/169.1) and `o9/pr_src.cu` is unbuilt. Retire `NOTES.md:585` |
| **I10** PDL trigger placement | **PARTLY** | **+0.05** | P3 | L | "Unpooler mode 1 adopted at T16/T32, absent at 1/8" is wrong: `O8E_PLANS` sets the unpooler upd field to **2** at buckets 1/8 and 1 at 16/32. The attention-before-merge lever nets ~3 µs at v32f = 0.03 % for an M-risk audit |
| **I11** concurrent CTAs in one kernel | **VERIFIED** | 0 | drop | — | Correct: only router ∥ pooler is dependency-free, and it is I9 |
| **I12** megakernel post-mortem | **VERIFIED** (closed) | 0 | drop | — | Numbers match `NOTES.md:741–743`. One nit: "the pooler wants 64 CTAs with S=2" — it launches 512 |
| **I13** four graph audits | **VERIFIED as audits**, no lever | ~0 | drop | — | G3 ✓ (`main.wait_stream(side)` immediately before `row_norm`, 6759–6761) but only under `if k1pdl`, which is 0 at buckets 128/256; G1 depends on the closed I9; G2/G4 are notes |
| **L1** lossless NVFP4 *scale* compression | **PARTLY** (arithmetic ok, owner wrong) | **+0.5 … +0.8** | P3 | H (MoE track) | 1 B/16 values = 11.1 % of 0.5625 B/value ✓ and explicitly allowed (`TASK.md:102` "or smaller, losslessly"). At v32s the MoE moves ~0.9 GB ⇒ 5.5 % ≈ 50 MB ≈ 11–18 µs, so the order is right, but it lives in the MoE kernel, not this row |
| **L2** `y` in bf16 | **RULE-RISK** | — | drop | — | Below the reference's fp32 accumulate; not worth 0.1 % |
| **L3** split KV across two streams | **overlap (attention A2)** | +1–2 (theirs) | drop | — | The Opus attention agent owns split-KV/merge; the layer would only add a second merge |
| **L4** `s` L2-resident | **PARTLY** | +0.1 | drop | — | 4 passes × 8.4 MB, but the pooler + MoE stream 1.4 GB in between; persistence must be re-asserted and is evicted |
| **L5** second 0.9 GB copy | **WRONG label** (not a rule risk) | — | drop | — | `TASK.md:102` forbids a *different precision*, not a same-precision second copy, so this is legal; it is still pointless without r19 and does not fit the 250 s prepare |
| **L6** `prefetch.L2` of next stage | **ALREADY-TRIED 4×** | 0 | drop | — | `pfa`/`pfr2`/`pfw2`/`pfu` all lost; the mechanism (evicting KV L2 reuse) is understood |
| **L7** router from `s1` | **VERIFIED** ~0 | 0 | drop | — | Needs the 8192-wide norm anyway |

---

## 3. Ranked shortlist

### 3.1 P1 — extend the shipped 12-bit compression to `o`, `qkv@32`, `unpooler@32` (**+1.1 %**, effort S)

Not on the list as an item; it is the largest cheap gain in the file and it is a pure byte cut on machinery the
row already has, with the exception guard, the on-device check (`_cz_check`), the in-layer history (O8-5:
−2…−4 µs per T ≤ 16 layer) and the prepare admission already in place.

- `CZ_LSKC_LAYERS` already contains `"o"`, but `_CZ_W = {"qkv", "pooler", "unpooler"}` (line 12847) never packs
  it, and `CZ_PLAN` (12841) has no bucket-32 entry. So today `o` reads **16.78 MB of bf16 at every bucket ≤ 32**
  while its three neighbours read 0.75×.
- Bytes and gain at r = 3.65–3.9 TB/s: `o` 16.78 → 12.59 MB (−1.15 µs at buckets 1/8/16, −1.07 at 32) ⇒ 0.58 %;
  `qkv@32` 37.75 → 28.31 (−2.42 µs) ⇒ 0.19 %; `unpooler@32` 67.11 → 50.33 (−4.30 µs) ⇒ 0.33 %. **+1.10 %.**
- Why it is cheap: the kernel, the packer and the 16-column cluster geometry are shared; the work is one dict
  entry, three plan entries and a per-bucket A/B. `o`'s K = 1024 is legal (`k % 64 == 0`, `n = 8192 % 16 == 0`)
  but is a *different shape regime* from the K = 8192 matrices — the first experiment is `o` alone at T=1/32.
- Kill: if the lskc `o` is not ≥ 0.8 µs/layer better than `skinny` at d1s (small K ⇒ more CTAs, more launch
  cost), keep `skinny` and take the bucket-32 half only (+0.5 %).
- Venue: LAB in prepare (measure only) → `okc check`; local 5070 Ti for the exception-probe correctness only.

### 3.2 P1 — I1, but as a measurement first (**+1.0 … +2.9 %**)

The D/S sweep is worth running, but only after one nsys counter run settles whether 3.65 is a real DRAM rate.
Pass criterion rewritten in the row's own terms: *if the counter shows the projections at ≥ 3.9 TB/s, I1 is
dead — the gap to the 4.33 copy ceiling is < 10 % and no tile change will find it; if it shows ≤ 3.2, the D/S
sweep is worth a full session.* The list's "kill if no combination exceeds 3.5 TB/s" is unmeasurable as stated
because it compares a bf16-bytes rate to a compressed-bytes rate. Delete the "32–64 CTAs / 3 MB in flight"
diagnosis (512 CTAs at T=1) and the "4.6 TB/s MoE" target (§1(a)).

### 3.3 P2 — the rest

- **I3** (+0.6 %): the ks/dss A/B is cheap and the effect is measured, but fix the premise ("already ks=4").
- **I4** (+0.27 %): port the `fz` branch **with `df` passed explicitly** (otherwise the A/B is confounded by the
  DF loss), and expect the win to be launch+tail, not bytes.
- **I5-cheap** (+0.17 %): add `cbnd` to bucket 32 (one plan line) and see whether the boundary is on the critical
  path before attempting the epilogue fold; the fold itself needs a grid-wide sync.

### 3.4 P3 — only after the above

I3b (+0.4 %, H200, prepare-risk), L1 (+0.5–0.8 %, MoE-owned), I7 (+0.3 %), I6 (+0.2 %), I8 (+0.07 %), I10 (+0.05 %).

**Shortlist total: P1+P2 ≈ +3.6 %, P3 adds ~+0.9 %** → 1.794 → **1.86–1.87** (band 1.84–1.90). The list's +8.7 % →
1.95 is about 2× optimistic; its own §7 statement that "a decode-only agenda tops out near 1.95–2.00" should
read **1.85–1.90**.

---

## 4. Dropped, with reasons

| item | reason |
|---|---|
| **I2** | Already live in this row (`LT_FROZEN` + `_lt_setup`, `[lt] T256 qkv/o/pooler: lt` in the scored job's log; LAB13 measured it). Remaining M=128/256 work is flop-bound and belongs to the bf16 track's in-flight no-reduce split-K |
| **I9, I11, I12** | Measured and closed; I12's numbers reproduce but its lever (chain tax) is already ≤ 0 |
| **I13** | Audits, not levers; G1 depends on the closed I9 |
| **I10** | 0.03–0.05 % for an M-risk PDL audit; the "skipped bucket" claim is wrong (buckets 1/8 use mode 2) |
| **L2** | Below reference precision for +0.1 % |
| **L3** | Attention track owns split-KV; the layer would only add a merge |
| **L4** | Evicted by 1.4 GB of MoE/pooler streaming between passes |
| **L5** | Legal (the "rule risk" label is wrong) but pointless without r19 and does not fit the prepare budget |
| **L6** | Tried four ways, all lost, mechanism understood |
| **L7** | ~0 |

---

## 5. What I could not verify

- Whether the ~19 µs of non-byte time in `moe_combine` at T=256 is the K2 tail or the kernel's own small-grid
  latency. `GPU busy` equals the profile total at every shape, so the profile cannot separate a PDL wait from
  work; only the nsys timeline (the list's §8.4) can, and I4/I5/I6 are all sized against that unknown.
- The `lsk` (non-cz) geometry per variant id, so the "16 columns/CTA" statement is proven for the cz variants and
  inferred for `lsk`.
- Why `_row_norm_kernel` appears in only 5 of 12 profiles (absent at buckets 8/128/256); it does not change I7's
  size, but the "2 µs on every shape" reading is not right.
- The exact per-call split of the 26.5 µs compressed qkv+pooler row (the profile aggregates 2 calls), so the
  per-matrix rates at bucket 1 are a pair.
