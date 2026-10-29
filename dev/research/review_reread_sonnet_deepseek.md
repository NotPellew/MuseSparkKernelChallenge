# Review — problems/moe_w4a16/reread_sonnet/cand_reread_sonnet.py (md5 5735aed8), read-only, DeepSeek lane

Reviewer brief: extra correctness review of the RR (equal-chunk + block-interleave + unit-table) WGS build. No
compile, no GPU, no okc, no git writes. Everything below is **verified-by-reading** (source + an independent CPU
transcription of the device index math) or **CLAIMED** (= not verifiable here, taken from HANDOFF.md).

## Verdict: CLEAN

No finding. I could not construct a wrong-index, OOB, deadlock or result-changing failure in the changed code.
The one thing that looks alarming at first glance (equal chunks make the *stage cost* of the last chunk differ from
the rest of the region) is handled correctly: `ssum` is the **sum** of the region's per-stage costs, not the average
(`(pre[j0+m]-pre[j0]) >> sh` = `Σ_q c_q`), so the row cost `B*ssum`, the row base `r*B*ssum`, the chunk offset
`B*Σ_{k<q}c_k` and the inverse in `wgs_rr_at` are all exact for unequal chunks. Confirmed numerically (§2).

## 1. Provenance of the shipped file — verified-by-reading

- Re-running `make_rr.py`'s exact-string edits in memory (no write) reproduces `cand_reread_sonnet.py`
  byte-for-byte: `md5 5735aed84883766979f81b5a85ac6eac`, 244,259 B, `regen == cand` True. So the candidate is
  exactly the generator's output — no hand edits on top of `make_rr.py`.
- Full base→cand diff is 211 lines in 9 hunks: header comment, `OKC_RRB` knob (`cand:407-409`), the 3 Smem fields,
  `RRK` (`cand:600`), equal chunks (`cand:854-863`), the RR helper block (`cand:2960-3073`), the three position→unit
  decodes (`cand:3087`, `cand:3127`, `cand:3451`/`3453`), the region/prefix/stage_at/cta_of changes
  (`cand:3486-3499`, `3504-3513`, `3553-3562`), the table fill (`cand:3107-3110`), extension name. Nothing else moves,
  so the TINY / TINY2 / MID builds are untouched (their chunk loop is the `#else` at `cand:861-863`).

## 2. Equal chunking (`cand:854-863`) — verified-by-reading + exhaustive arithmetic

- `nfj = ceil(tot/64)` (`cand:843`), `csz = ceil(tot/nfj)` (`cand:857`), chunks `jS = off + q*csz`,
  `jC = min(csz, tot - q*csz)` (`cand:859`).
- Exhaustive over every `tot` in 9..384 (the only values reachable: per-launch M ≤ 384 via the `MMAX` chunk loop at
  `cand:4845`, top-8 of 256 is `torch.topk` so a token hits an expert at most once ⇒ `tot_e ≤ M`): every decomposition
  is positive, sums to `tot`, tiles `[off, off+tot)`, `1 ≤ csz ≤ 64`. The named edge cases: n=65 → 33+32,
  n=128 → 64+64, n=129 → 43+43+43, n=130 → 44+44+42, n=201 → 51×3+48, n=256 → 64×4, n=384 → 64×6. **No last-chunk
  wrong-index bug**: the last chunk is the only one that can be short, `jS+jC` never exceeds `off+tot`, and every
  consumer of `jS/jC` (`wgs_gather` `cand:3170-3174` and `3185-3188`, `wgs_xproducer` `npad/jb` `cand:3130-3136`,
  `wgs_epi_tile` `cand:3216`, `ntt` in `wgs_phase` `cand:3454`) recomputes from `jC[j]`, so the token/row index follows the
  chunk, not a `64*q` assumption.
- Consequences I checked because the chunk sizes are now ≤ 64 *and* several are short: `ntt = ceil(jC/8) ∈ [1,8]`
  (switch at `cand:3455-3466` covers all), padded rows ≤ 64 so an x ring slot (`WGS_XS = 32768 B = 64 rows × 512 B`,
  `cand:2759`) is not overrun, and `wgs_cost`'s 8-entry tables stay in range. Max `nfj` over `tot ≤ 384` is 6, so the
  4-bit `m` field (`WGS_RR_MSH`) is not at risk on this workload (§6).
- Total padded rows `R = Σ ceil(jC/8)*8 ≤ E + 7*nj ≤ 3072 + 7*79 = 3625` (worst nj over 32 experts with Σ ≤ 3072,
  `tot ≤ 384`, is 79) < `WGS_XROWS = 3776` (`cand:3101`) < the launcher's 4160 (`cand:4814`), and `nj ≤ 79 < JMAX = 88`
  (`cand:601`) ⇒ `jE/jS/jC/jrow/xA/xB` cannot overflow.

## 3. The reordered mapping and the unit table — verified-by-reading + independent CPU model

I transcribed the device code (`wgs_rr_fwd`, `wgs_pos_jt`, `wgs_rr_cost`, `wgs_rr_at`, `wgs_rr_pick`, `wgs_prefix`'s
region loop, `wgs_stage_at`, `wgs_range`, `wgs_cta_of`, `wgs_rr_table`, and the `wgs_split`/walk logic of `wgs_phase`
and both producers) into Python and ran 200+ routings at G=132 (plus G=120/90): single expert n = 65/66/96/128/129/
130/192/201/256/257/300/384, hot-expert (one expert holds all 256/384 tokens), 32×(1,2,7,8,33,65,96), and random
32-expert routings with Σ ≤ 3072. All checks passed:

1. `wgs_range` (`cand:3518-3523`) tiles `[0, nj*spj)` exactly: `g0(0)=0`, `g0(c+1)=g1(c)`, `g1(G-1)=nj<<sh`, no empty
   range.
2. The position→(job, stage) map is a **bijection** over every phase (each canonical (job, stage) exactly once), so
   no weight block or x slice is read twice or skipped; the multiset of (expert, unit, stage) weight reads is
   identical to c1b.
3. `wgs_stage_at(wgs_rr_cost(p)) == p` for **every** position p, and `wgs_cta_of(p)` is the CTA whose range contains p
   for every p. Hence `stage_at∘cost_before` and its inverse agree exactly, including at region boundaries and on
   range boundaries that land exactly on a stage boundary (`wgs_stage_at` `cand:3504-3513` vs `wgs_cta_of`
   `cand:3553-3562` are the same cost model).
4. Each 16-position unit of a range decodes to **one** canonical unit, and the offset within the position unit equals
   the offset within the canonical unit (`B` is a multiple of 16 for both the full rows and the `Bl` tail, and
   `nfull*B` is 16-aligned), so `s0/s1` at `cand:3450` are canonical stage offsets and `wgs_seg`'s `s0..s1` split is
   what `wgs_flush` assumes.
5. Per-CTA cost is `tot/G` ± one stage in the reordered cost space (so the partition stays balanced, as claimed).
6. `K = ((g1-1)>>4) - (g0>>4) + 1 ≤ 14` at G=132 over all routings (`RRK = 56`, `cand:600`); the `__trap()` at
   `cand:3065` is unreachable at G=132.
7. The chosen block lengths are exercised, i.e. the feature is not a silent no-op: 4×65 → B = 32 (A) / 80 (B);
   32×96 → B = 496 (A, `nfull=1, bl=16`, the tail path) / 256; hot-384 → B = 112 (B). For the hottest routing
   (one expert, 256 tokens, m=4) the pick degenerates to `B = spj` = c1b's layout in both phases — a *perf* note, and
   with `B = spj` the decode reduces algebraically to c1b (`nfull=1, bl=0, base=0`).

## 4. Unit fixup / `doneAs` ordering — verified-by-reading

- **The `slot` change (`cand:3453`) is algebraically identical to c1b.** `S.rrlead[PB]` is filled as
  `wgs_cta_of(PB, (g0>>4)<<4, G)` (`cand:3071`) and is read only when `s0 != 0`, which happens only for the range's
  leading unit; c1b computed exactly `wgs_cta_of(PB, (gs>>4)<<4)` for that same segment, and `gs>>4 == g0>>4` there.
  So no semantics change, only one hoisted call. `rrlead` is left `-1` exactly when `g0 & 15 == 0`, i.e. exactly when
  no segment can have `s0 != 0`.
- Because the permutation only reorders *which canonical unit sits at a position*, the fixup structure stays
  position-space: a unit split by a CTA boundary is still (a) the head's trailing piece with `s0 == 0` at the end of
  the head's range and (b) the tail's leading piece with `s0 != 0` at the start of the next range, and `(unit → head
  CTA)` is still injective, so the per-CTA slot buffer (and its `zero-after-read` tile invariant) is still safe. The
  model confirmed, for every split unit: the shares' stage counts sum to 16, exactly one share has `s0 == 0`, that
  share's slot is its own `blockIdx.x`, and every other share's slot is that CTA — including the >2-share case
  (a 16-position unit can span several CTAs when `nj` is 1–2; c1b has the same property and the atomic/DF paths both
  handle N shares).
- **Phase B cannot run ahead of phase A.** The phase-B x producer spins on `doneAs[j*16+st] < 8`
  (`cand:3137`) and the TMA/`BX_F` barrier keeps the consumer behind it; the job/stage keys are the canonical
  `(job, stage)` (`ubl = 5 - pb`), which RR does not touch, so the "2 phase-A units (2st, 2st+1) → 1 phase-B stage"
  pairing is unchanged.
- **No deadlock.** A CTA enters phase B only after `wgs_phase<false>` returned, i.e. after its own end-of-phase
  `wgs_flush` credited all of its phase-A units, so a phase-B wait on phase-A data can never be blocked by a CTA that
  is itself blocked in phase B. The phase-B designated-finisher edges point from the head (lower position) to the
  tails (higher positions) of the *same* unit, and the tiling is a total order on positions, so the wait graph is
  acyclic. Phase A never waits (atomic "last adder finishes" path).
- Ring pairing is count-based, and consumer/producer walk the same position sequence (`[sp,g1)` then `[g0,sp)`,
  `cand:3081/3119/3445`), so the reorder cannot desynchronise `seq`/`ws`/`xs` barrier phases.

## 5. Smem — verified-by-reading (hand layout, no compile)

Field list of the WGS build (`cand:647-676`) laid out by hand: 1024 (lut) + 16 (red) + 192 (bars) + 16 + 356×3
(wcp/wcpB/jrow) + 352 (rgn) + 224 (rru) + 8 (rrlead) + 8 (wtot*) + 16 (wgr) + 16 (seq…) + 128 (fcnt) + 8 + 512
+ 2048 + 1408 + 16 + 8 + 32 + 352 + 8 + 3072 (eid) + 6144 (ent) + 6144 (pos) ≈ 22,824 B → 128-aligned 22,912 B.
`okc_smem_bytes()` (`cand:4074-4078`) = base + 3×36864 (weight ring) + 3×32768 (x ring, `WGS_XS` is a byte count and
is used as a byte stride both in `wg_desc(xring_s + xs*WGS_XS, …)` and as `xs*(WGS_XS>>4)` 16-B units) = **231,808 B**
— exactly the HANDOFF's measured number, 640 B under the 232,448 B sm_90a limit. `sizeof(Smem)` is compile-time and
`xbuf`'s size is fixed, so there is no input-dependent edge case; `__launch_bounds__(NTL,1)` with 576 threads, 1 CTA/SM.

## 6. Latent fragilities — NOT findings (unreachable on this problem, no failing case)

Listed so the owner can decide whether to harden; each needs a workload the judge does not produce.

1. `cand:3495` — the chunk count is packed into 4 bits (`(m << WGS_RR_MSH)`, bits 7-10, read back as `(rg>>7)&15`).
   `m ≥ 16` would collide with the A-block field and be read back as `m & 15`, silently decoding a region with the
   wrong row length (a wrong (job, stage) layout, not an OOB). Today `m = ceil(tot/64) ≤ 6` because `tot_e ≤ M ≤ 384`
   (per-token topk is distinct, MMAX chunking at `cand:4845`) and `m = 16` at `tot ∈ (960, 1024]` is impossible with
   `tot ≤ 384`. A `static_assert`/clamp in `wgs_prefix` would make the assumption explicit.
2. `cand:3065` — `if (K > RRK) __trap();` is a *device trap* (whole launch fails) rather than a fallback. At G=132
   (the H200's SM count, `cand:4789`) the model gives K ≤ 14, so it is unreachable there; at G=64 I measured K = 57,
   i.e. it is only safe because the grid is the SM count of a 132-SM part.
3. `cand:3531`/`cand:3109` — the table is filled from the x-producer warp between `bar.sync 7` and `WS_JOIN`;
   correctness relies on `barrier.sync 2` (all 576 threads) ordering the `S.rru`/`S.rrlead` stores against the weight
   producer's and the consumers' first reads. That is the base's pattern and is sound, but it means `wgs_rr_table`
   must stay on the `WS_JOIN` side of that producer.

## 7. Not verified here (CLAIMED by the author, HANDOFF.md)

Local sm_120 correctness of TINY/MID (`LOCAL_CHECK OK`), the judge-image `UR_WARM_OK` build, the `smoke.py`
split/hot-expert diff on the box, and the smem number itself (`smem_size.py` with the judge's nvcc — my hand layout
reproduces it to the byte, which is the cross-check I can do without compiling). No GPU, no okc and no compile were
run in this lane, so the runtime fixup/`doneAs` ordering argument above is a protocol argument, not a measurement.
