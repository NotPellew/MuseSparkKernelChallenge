# decode_layer: 14 layer-level ideas, ranked (2026-10-27)

Row analysed: `cand_o10k_cz_frozen.py` (job `50a62b8b7d9f427b`, 1.7944×, rank 166, 13/13). Read-only
research: no GPU, no `okc`, no source edits; this file is the only output.

Sources: `problems/decode_layer/TASK.md`, `reference.py` (`speed_of_light_ns`), `NOTES.md`,
`profiles/cand_o10k_cz_frozen.50a62b8b7d9f427b.{txt,json}`, `dev/research/OVERHEAD_SWEEP_2026-10-27.md`,
`dev/research/RENTAL_2026-10-27.md`, root `NOTES.md` "12:23 UTC — gap analysis",
`dev/research/hypotheses_decode_layer.md`, `problems/moe_w4a16/NOTES.md` (r19), `lb_muse_decode_layer.json`.

---

## 0. The arithmetic, fixed once

### 0.1 Score model (verified exactly)

`TASK.md`: one *load* = one sliding + one full layer, weighted 46:16. Load time `L_T = 46·t_s + 16·t_f`;
score = geometric mean over the 6 loads of `L_T(SGLang)/L_T(ours)`. Recomputing from the 12 scored
medians reproduces the judge to 5 digits:

```
geo = 1.79440   reported 1.7943958
load        base L   ours L   speedup
decode 1    10845.4   5270.6   2.058
decode 16   18914.2  10286.7   1.839
decode 32   21260.7  13355.9   1.592   <- worst
verify 1    16377.8   7721.0   2.121
verify 16   34336.5  20981.0   1.637
verify 32   49848.7  31221.7   1.597   <- 2nd worst
```

### 0.2 Value of one microsecond (exact, `dgeo = 1/6 · w · dt / L_T`)

| shape | %/µs | shape | %/µs | shape | %/µs |
|---|---|---|---|---|---|
| d1s | 0.1447 | d16s | 0.0743 | d32s | 0.0573 |
| d1f | 0.0505 | d16f | 0.0259 | d32f | 0.0200 |
| v1s | 0.0990 | v16s | 0.0365 | v32s | 0.0245 |
| v1f | 0.0345 | v16f | 0.0127 | v32f | 0.0085 |

1 µs off all 12 shapes = **0.588 %**. 10 µs at every *sliding* shape = 0.436 %; at every *full* shape = 0.152 %.
The 46/16 weighting is why sliding work is worth 2.9× full work per µs.

Targets: **2.40 needs −25.2 % off every load**; the leader's *screened* 2.2446 (see §5) needs **−20.0 %**.
Rank context (board): 1.8020 = rank 160, 1.8780 = rank 120, 1.9202 = rank 100, 2.0356 = rank 60. So
**+1 % geo ≈ 15 ranks, +5 % ≈ 45, +8.7 % ≈ 80**.

### 0.3 Where the time is (profile stage shares; absolute profile µs are inflated 0–28 % vs the scored
medians, so use shares, and use LAB-CT's graph-replayed iso times for absolute bandwidth)

| shape | scored | MoE % | attn % | proj % | bnd % |
|---|---|---|---|---|---|
| d1s | 82.07 | 43 | 6 | 39 | 7 |
| d1f | 93.47 | 39 | 12 | 36 | 5 |
| d16s | 143.67 | 58 | 6 | 30 | 4 |
| d16f | 229.88 | 35 | 37 | 23 | 3 |
| d32s | 170.90 | 58 | 6 | 29 | 5 |
| d32f | 343.42 | 34 | 45 | 16 | 4 |
| v1s | 122.85 | 66 | 4 | 24 | 5 |
| v1f | 129.36 | 56 | 9 | 28 | 2 |
| v16s | 311.23 | 72 | 4 | 13 (cublas) | 3 |
| v16f | 416.53 | 58 | 38 | (cublas) | 1 |
| v32s | 453.87 | 71 | 3 | 28 (cublas) | 3 |
| v32f | 646.49 | 50 | 46 | (cublas) | 2 |

(`v16s/v32s`: the `nvjet_*` rows are cuBLAS *projections*, not attention; at v32s the four of them are
36.3×2 + 32.2 + 23.5 = 128 µs plus `_skinny` 9.1 = 28 % of the call. Net: projections are 24–39 % of the
call at T ≤ 32 and 13 % (T=128) / 28 % (T=256).)

### 0.4 The byte wall, and the one anomaly that matters

The floor function is pure bytes at a fixed rate. Solving the floor table against known byte counts gives
**4.17 TB/s** (d1s: 130 MB dense + 8.4 MB router + 28.3 MB one expert + 0.6 MB KV = 167 MB → 40.0 µs;
d32s: 189 MB dense + 8.4 + 4·28.3 + 13 MB KV + 25 MB acts = 353 MB → 84.5 µs). So the harness assumes every
byte moves at 4.17 TB/s (≈87 % of HBM peak — a realistic STREAM number).

Now the anomaly. From LAB-CT (in-prepare graph replays, same measurement style as the judge; `NOTES.md:741`):

| stage | time | bytes | rate |
|---|---|---|---|
| qkv | 19.09 µs | 37.75 MB | **1.98 TB/s** |
| o | 7.33 µs | 16.78 MB | **2.29 TB/s** |
| pooler | 21.94 µs | 67.11 MB | **3.06 TB/s** |
| unpooler (T≤8 slice) | 5.54 µs | 8.39 MB | **1.51 TB/s** |
| router (hilo, fp32 out) | ~2.4 µs | 8.39 MB | ~3.5 TB/s |
| MoE W13 ×2 experts | 16.37 µs | 75.50 MB | **4.61 TB/s** |
| MoE W2 ×2 experts | 11.28 µs | 37.74 MB | **3.35 TB/s** |

**The MoE streams at 4.61 TB/s — above the floor's own 4.17. The four projection GEMVs stream at
1.5–3.1 TB/s.** At d1s the projections are 53.9 of 82.07 µs (66 %). If they ran at the rate the MoE already
demonstrates, d1s would be ~57 µs (2.9× instead of 2.10×). This is the single largest layer-level lever
(I1), and it is *not* what the current backlog assumes ("the projections are DRAM-bound", `NOTES.md:656`) —
that conclusion was never checked against a DRAM byte counter.

### 0.5 Why the ceiling is where it is (d1s, decomposed)

| term | µs | note |
|---|---|---|
| projection weights at 4.17 TB/s | 32.2 | 134.2 MB |
| MoE expert weights, ~3 local experts at 4.6 TB/s | 36.0 | 166 MB: 8 routes, `local_start` maximises overlap; the floor's `touched=1` is 3× optimistic |
| attention + boundaries | 7.5 | |
| chain/launch tail (PDL already applied) | ~6 | LAB-CT: chain tax 7.17, PDL recovers 2.93, pre-stage 7.26 |
| **sum** | **81.7** | measured 82.07 |

Two consequences. (a) **d1s cannot improve by more than ~30 %** with any implementation that reads the
routed experts once: the routing costs ~29 µs of expert bytes the floor does not charge for. (b) The
remaining 22–25 µs at d1s is *projection bandwidth*, and the same is true at v1/d16/d32 (projections are
24–39 % of those calls). This is what I1 attacks.

### 0.6 The DAG is serial — this bounds every fusion idea

```
qkv → attn → o → attn_bnd → {router ∥ pooler} → row_norm → K1 → K2 → combine → unpooler → ffn_bnd
```

Only one concurrency pair exists (router ∥ pooler) and it is already exploited (side stream). Every other
fusion must *remove bytes or launches*, not expose parallelism, because each stage already saturates (or
under-saturates) DRAM on its own. That is why the megakernel lost (I12) and why the sum of I5–I10 is ~1 %,
not 10 %.

---

## 1. Bandwidth ideas (projections, cuBLAS, MoE weight streams)

### I1. Make the four projection GEMVs run at 4.4 TB/s (deeper pipeline, real split-K, TMA ring)
- **Mechanism.** `lsk` streams W with `ld.global.nc v4` straight into registers (`_LSK_SRC` comment, line
  ~3707): "no smem ring". At M=1 the kernel is *bytes-in-flight*-limited: 8 warps × D=2 stages × 64 B/lane
  ≈ 32 KB per CTA; with 32–64 CTAs that is 1–2 MB in flight, and 4.4 TB/s at ~700 ns latency needs ~3 MB.
  Three knobs, in increasing effort: (a) **D = 3…5 stages** (registers only, same source, new template arg);
  (b) **cluster split-K S = 4…8** so `ntiles × S ≥ 264` CTAs (today: T1 pooler S=2 → 64 CTAs; T32 qkv is
  `skinnyR`, not lsk); (c) **a TMA (`cp.async.bulk`) producer warp + 4–6 stage smem ring**, 96–160 KB/SM —
  this is hypotheses_decode_layer.md H1's mechanism, which was proposed for the MoE (already at 4.6) and
  belongs on the projections instead.
- **Shapes.** all 12; biggest at d1/v1/d16/d32 (lsk or skinny path). At T=128/256 the matrices are cuBLAS
  and are a separate problem (I2).
- **Arithmetic.** If qkv/o/pooler/unpooler reach 4.4 TB/s at buckets 1/8/16/32:
  d1s −25, d1f −16, v1s −19, v1f −14, d16s −18, d16f −12, d32s −14, d32f −9 →
  `0.1447·25 + 0.0505·16 + 0.0990·19 + 0.0345·14 + 0.0743·18 + 0.0259·12 + 0.0573·14 + 0.0200·9`
  = 3.62+0.81+1.88+0.48+1.34+0.31+0.80+0.18 = **+9.4 %** (theoretical). At half the gap closed: **+4.7 %**;
  at a quarter: +2.3 %. Take **+5 % (range +2 … +9)**.
- **Effort / risk.** D-sweep **S** (one template arg, ~20 s build, measure-only in prepare). TMA ring **L**
  (new lsk variant; `lsk` is a pinned snapshot shared with the bf16 track, so it must be a *new* variant, and
  the prepare budget is 202 s used / 250 s hard). Risk M: if the kernel is actually issue-bound
  (`mma.sync` + `ld.global` in the same warps), a deeper pipeline adds registers and may lose — that is why
  the D-sweep comes first.
- **Rules.** No new weight copies, no prepare-time dequant, nothing outside the call. A smem ring is
  per-CTA scratch, fine. Keep bf16 weights as they are.
- **Tried before?** The lsk table is inherited from the bf16_proj track's *m=1…128* winners and only the
  PDL modes were A/B'd in-layer (`NOTES.md:655–656` TUNE10/11/12 changed `pool`, `qkv5`, `o0`, `pfr2`, not
  tile shape/depth). No `cp.async.bulk` variant of lsk exists. Precedent that the *stage* is bandwidth-poor
  is already in `NOTES.md:741` ("per-stage bandwidth only 1.5–3 TB/s … the remaining 2× vs floor is
  per-stage bandwidth"), never acted on. Not tried.
- **Test plan.** Prepare-time LAB (measure only, no row change): for each of (T=1 pooler, T=1 qkv, T=1 o,
  T=1 unpooler, T=32 pooler, T=32 qkv), build `lsk` with D ∈ {2,3,4} × S ∈ {1,2,4,8} and time isolated graph
  replays. Then the whole layer at d1s/v1s/d32s. Then an exact-file `okc check`. Local 5070 Ti: correctness
  of the new variants only.
- **First experiment.** `LAB-D`: 12 new `lsk` variants × the 6 stage/verbosity pairs above, 4 graph replays
  each, print achieved TB/s. Pass if any pair beats the frozen plan by ≥ 3 % of the *whole layer* at d1s.
  Kill if no D/S combination exceeds 3.5 TB/s (then the limit is issue-bound, and only a TMA rewrite can help).

### I2. Re-tune the cuBLAS projections (and their split-K reduces) at T = 128 / 256
- **Mechanism.** At buckets 128/256 `qkv/o/pooler/unpooler` are cuBLASLt (`_lt`, per-(M,N,K) `algos`
  table, line ~10920). Three separate symptoms in the profile:
  v16s pays `cublasLt::splitKreduce_kernel` **6.3 µs ×2 = 12.6 µs** (pure overhead — the reduce re-reads
  fp32 partials); v16f picks a `splitK_NNT` GEMM (22.9 µs) whose reduce lands in its tail; and at v32s the
  four projection rows total **128 µs for 188.7 MB = 1.47 TB/s**, and the `96x64_64x10` row (22.7 µs) is
  plausibly the o-GEMM — 16.78 MB, i.e. **0.74 TB/s** if so. Those tilings are for large-M GEMMs; at
  M=128/256 with K=8192-1024 they are 3× off what the same weights do at T=32 (lsk: 2.9–3.5 TB/s) and at
  T=256 the *MoE* streams the same kind of data at 4.6. Fix, in order: (a) enumerate the `algos` list per
  matrix at M=128/256 and pick by *total* time including any reduce; (b) if no cuBLAS algo beats ~2.5 TB/s,
  run the T=32 `lsk` path at 256 tokens too, *with* the lossless cz 12-bit compression already used at
  T ≤ 16 — that drops the projection bytes from 188.7 to 141.5 MB as well as fixing the rate (four buckets
  already prove lsk works at M=32; the frozen plan switched to cuBLAS on a *time* A/B, never on an
  achieved-bandwidth check, `NOTES.md` TUNE3C/O9-1).
- **Shapes.** v16s, v16f, v32s, v32f.
- **Arithmetic.** v32s: 128 → 60 µs (−68 µs) = 0.0245·68 = 1.67 %; v32f: 128 → 60 (−68) = 0.0085·68 = 0.58 %;
  v16s: 66 → 45 (−21) = 0.77 %; v16f: 66 → 45 (−21) = 0.27 %. Sum **+3.3 %** if cuBLAS is really at
  1.5–2.9 TB/s. Discount heavily for profile mis-attribution and for the fact that the T=256 replay may
  include a second pass: take **+1.5 % (range +0.6 … +2.5)**.
- **Effort / risk.** **S** (algos table / plan switch) / low. If it needs our own GEMM at 256, effort M but it
  is the *same* `lsk` kernel the row already uses at 32 — only the bucket mapping and the prepare builds.
- **Rules.** cuBLASLt already used and allowed; no precision change.
- **Tried before?** Exactly this mechanism on **bf16_proj** (`BACKLOG` B2/B3: "qkv m=128 cuBLAS
  splitKreduce 2.8 µs (18 %) → no-split / in-place algo"), never on decode's 128/256 buckets. The decode
  A/B that adopted cuBLAS there compared *time* against a `skinny` config, i.e. it could not see that both
  options were 3× off the achievable rate.
- **Test plan.** (1) Attribute the 4 `nvjet` rows to matrices at v32s (nsys, 10 min) — this decides whether
  the 128 µs is real. (2) Sweep every `algos` entry for (128|256, 2304|1024|4096|8192, 8192|4096|1024).
  (3) If cuBLAS stalls, A/B `lsk` at M=128/256 against it, in-layer, both layer kinds.
- **First experiment.** Time the four matrices at M=256 standalone with each `algos` index and with the
  frozen `lsk` variant; print TB/s. Pass: any combination ≥ 2.5 TB/s (it will beat the 1.47 TB/s baseline by
  ≥40 µs at v32s).

### I3. MoE W2 stream rate at T ≤ 16 (3.35 → 4.4 TB/s)
- **Mechanism.** At T=1 the W2 pass runs at 3.35 TB/s vs W13's 4.61 (`moe_gemm<8,4,1,1,18945>` with a
  single k-split, half the tile bytes). W2 has half the bytes per (expert, tile) task, so it needs twice the
  pipeline depth to keep the same in-flight bytes. Ask the MoE owner for `ks=2` / `dss` +1 on the *bs ≤ 16*
  W2 variants; the knobs already exist in `_ms_VARIANTS` (`ks`, `dss`, `nt8`).
- **Shapes.** d1s, d1f, v1s, v1f, d16s/d16f (small buckets only; at bs ≥ 128 mkw/r19 governs).
- **Arithmetic.** 3.35 → 4.4 saves 24 % of the W2 time: −2.7 µs d1s, −3.0 d1f, −3.4 v1s, −2.6 v1f, −2.0 d16s
  → `0.1447·2.7+0.0505·3.0+0.0990·3.4+0.0345·2.6+0.0743·2.0` = 0.39+0.15+0.34+0.09+0.15 = **+1.1 %**.
  Discount for partial success: **+0.6 %**.
- **Effort / risk.** **S** (variant table only). Risk: W2's tasks are latency-bound by the DFL release
  granularity, not by depth — then the fix is `nt8`/release granularity, still cheap.
- **Rules.** none touched.
- **Tried before?** The MoE track tuned bs=1 variants (`_ms_VARIANTS` `(8,4,1,1,18945,...)` and the `2049`
  twin) but by *end-to-end* time, where a 2.7 µs change at bs=1 is inside their noise; the 4.61 vs 3.35
  asymmetry was never looked at. The decode profile shows it plainly (23.1 vs 16.6 µs for 2× the bytes).
- **Test plan.** Prepare-time A/B of ks/dss variants for K2 at bs 1/8/16, isolated + in-layer, all 12 shapes.
- **First experiment.** Add `ks=2` and `ks=4` W2 variants for the bs1/bs8 buckets and time them in isolation
  (the harness already builds extra variants via `_ms_extra_variants`). Pass: K2 iso ≥ 15 % faster at bs=1.

### I3b. Port the MoE track's r19 ("mkw" hot/cold hybrid) into decode bucket 256
- **Mechanism.** `problems/moe_w4a16/NOTES.md:216–292` (round 12): r19 = prefill F4's ckw decode-once NVFP4
  RS-wgmma "pair" kernel as `mkw`, **static task order = expert → 64-row group → chunk of ≤ NTMAX pairs**,
  hot/cold split (experts with > thr pairs on mkw, the rest on the board's kernels), combine on the original
  ids. Their measured result at bs256: **H2 confirmed, −4.2 % / −3.5 %** (and +9 % at bs128, which is why it
  must be bucketed). Our bucket 256 = 256 tokens and currently uses `r15_f2` (a4both was adopted in O8-3 and
  then *dropped* in O8-5 for T136–200). Port r19's task order for bucket 256 only.
- **Shapes.** v32s, v32f (and v16s/v16f if the crossover allows; the MoE notes' H3 says 512–700 pairs, our
  T=128 is 1024 routes and T=256 is 2048 → likely both qualify).
- **Arithmetic.** −4 % of the T=256 MoE (323 µs profile, ~285 real) = −11…13 µs: v32s 0.0245·12 = 0.29 %,
  v32f 0.0085·12 = 0.10 %, plus half of that at v16 = +0.15 % → **+0.5 %**.
  (The team's earlier "+1.2 %" assumed the −38 µs of an 11 % MoE win; the measured r19 win at bs256 is
  4 %, so the honest figure is a third of that.)
- **Effort / risk.** **M** / M. Two hard constraints: the mkw layout needs its own weight repack, and the
  prepare budget is at ~202 s of 250 s with a 0.9 GB second copy — this was the reason the port stalled.
  Reuse the *existing* repack if r15_f2's layout already matches (check `_ms_repack`'s `mkw` key first);
  do not add a build that cannot be admitted inside the remaining-time admission check.
- **Rules.** No wider weight copies; the repack must stay NVFP4 + scales. Static task order must read only
  `ids`/`lids` (written before the wait) in any PDL-launched variant → PDL audit.
- **Tried before?** On the MoE problem, yes (r19, measured). On decode, only r15_f2 (adopted then dropped).
  The r19 kernels are not in this file.
- **Test plan.** H200 session: build r19's variant table into a *temporary* module (not the row), time
  v32s/v32f/v16s/v16f in isolation and in-layer, then decide whether the prepare admission fits.
- **First experiment.** Check whether `_ms_repack` already has the `mkw` layout for 32 experts (grep for
  `mkw`); if yes, this is a plan-table change (S). If no, measure the build time first.

## 2. Fusion ideas

### I4. MoE tail: fold `combine` into K2's last arriver (`fz`) at buckets 128/256
- **Mechanism.** `_ms_fused` has the `fz` path (K2's last arriver does weighted sum + post-expert norm +
  residual); `_ms_fused2` — the path the row actually uses — computes `fz` from the knobs and then
  *disables it* (`if fz or not (...): df = 0` → `ext.combine(...)` separately, line 3612/3630). Port the
  `fz` branch into `_ms_fused2` for the r14/r17 variants at buckets 128/256 (with `df=0`, no DFL counters).
  Use TMA reduce (`cp.reduce.async.bulk` f32 add) for the cross-expert sum so the fp32 `y` read (33.6 MB at
  T=256) becomes a 16.8 MB reduce-store.
- **Shapes.** v16/v32 (T=128/256). Dead at T ≤ 32 (`y` is 4.2 MB or less).
- **Arithmetic.** At T=256: combine's own traffic 35.7 MB → ~17 MB, plus one launch and its PDL wait:
  −5…8 µs at v32s, −5…8 v32f, −2 v16s. `0.0245·6 + 0.0085·6 + 0.0365·2` = 0.15+0.05+0.07 = **+0.27 %**.
  (Not the "+1.9 %" in `OVERHEAD_SWEEP` #1: that number compared chained rows whose times *include* the
  predecessor wait — `moe_combine` is 8.4 µs at T=1 for 131 KB of work.)
- **Effort / risk.** **M** / M. `fz` exists and is validated for the non-DF path; the risk is a lost DFL
  release and a PDL audit finding (the row's SASS audit is strict, `NOTES.md:28–34`).
- **Rules.** Still fp32 accumulation; no extra weight storage; `norm_w` read as given.
- **Tried before?** `BACKLOG` D1 ("`_ms_fused2` ignores the `fz` knob `_ms_fused` has"), never built.
  Caution: the MoE track's fused combine lost on **mkw** buckets at bs ≥ 256 (`OVERHEAD_SWEEP` #1,
  "ring-load stalls") — that is the mkw task ring, not the r14 pair-indexed K2 we would fuse; keep the two
  separate and do not port their fusing code.
- **Test plan.** Prepare-time A/B: fz on/off at buckets 128/256, sliding+full, 24 fresh inputs × 2 layers
  (the r15 replay-gate pattern), then a full-layer drift check (rel ≤ 2.8e-3 as in O8-3).
- **First experiment.** Build `_ms_fused2(fz=1)` for the bucket-128 K2 and time v16s/v16f. Pass: ≥3 µs.

### I5. `ffn_bnd` into the unpooler epilogue (T ≤ 32)
- **Mechanism.** `_ffn_boundary_kernel` reads `f` (T·8192 bf16), `s1` (fp32), writes `hidden` + `s2` +
  moments: 25 MB at T=256 → 5.7 µs at 4.17, measured 8.4–8.7 µs. At T ≤ 32 the unpooler is `lsk` with
  `S = 1/4` and one CTA owns 128 output columns of the *same* row block → a cluster-wide reduction
  (`cbnd` machinery exists, `(1,0,1,1)` active) can produce the f-norm inside the unpooler, then each CTA
  writes α2·s + β2·norm(f) + the output norm. Saves the kernel (one launch), the `f` round trip
  (2·T·8192·2 B) and one `s1` pass.
- **Shapes.** d32s/d32f, d16s/d16f, v16s/v32s (where the unpooler is ours); at 128/256 the unpooler is
  cuBLAS → only the *boundary* half applies.
- **Arithmetic.** −3 µs at d32s (0.17 %), −3 d32f (0.06), −2 d16s (0.15), −1.5 d16f (0.04) ≈ **+0.4 %**.
- **Effort / risk.** **M** / M: needs a cluster barrier at the end of the unpooler (latency of one
  `barrier.cluster` ≈ 1 µs, i.e. it can eat the gain at T=16) — measure with and without.
- **Rules.** none.
- **Tried before?** `fuse_boundary` (the *moments* design, `NOTES.md:1021`: T1 +17, T32 +46 µs) is a
  different, much more invasive design (it recomputed the moments in the o epilogue and carried `mom`
  through the pooler prologue). This one only moves the *last* kernel into the unpooler's epilogue and keeps
  the existing moment buffers. Precedent is bad; the difference is real but the bar should be high.
- **Test plan.** Prepare-time A/B at buckets 16/32 (sliding+full), plus a `--graph` drift check.
- **First experiment.** Unpooler variant with a cluster-wide sum reduction in the epilogue, measure the
  barrier cost first (add a `barrier.cluster` alone to the frozen unpooler and time it).

### I6. Attention merge → o-projection prologue (buckets 128/256)
- **Mechanism.** `wv9t::merge_tu<8>` (9.4 µs at v32f) reduces the attention split-K partials into `attn`
  (T·1024 fp32 + LSE). The o-GEMM reads all of `attn`'s row for its K=1024 range anyway, so let o's CTAs
  read the *split partials* and apply the LSE weights on the fly (−1 kernel, −1 write+read of 1 MB, and the
  merge's 9.4 µs of latency hides inside a 90 µs GEMM).
- **Shapes.** v16f, v32f, v32s (where `merge_t`/`merge_tu` appears: 9.4 µs at v32f).
- **Arithmetic.** −9 µs at v32f (0.08 %), −8 v16f (0.10 %), −4 v32s (0.10 %) ≈ **+0.28 %**.
- **Effort / risk.** **M** / M — the attention track owns the partial layout; the o-GEMM's K-loop must read
  `splits` first (an extra dimension in the prologue). Coordinate, do not duplicate.
- **Rules.** none.
- **Tried before?** No. (`merge_t`/`merge_tu` were *added* by o10b/o10c/o10d to cut attention work; nobody
  moved the merge into its consumer.)
- **Test plan.** H200 only (the layout change touches two tracks). q: does the merge cost 9.4 µs because of
  the LSE rescale or the fp32 traffic? If the latter, fusing is worth the full 9.
- **First experiment.** Count merge traffic: 8 splits × T × 1024 × 4 B = 8.4 MB at T=256 → 2 µs at 4.17, so
  7.4 µs of the 9.4 is latency. Fusing removes it; a cheaper interim is `merge_t` with fewer splits.

### I7. `row_norm` into the qkv prologue (all buckets ≤ 32)
- **Mechanism.** `_row_norm_kernel` (1.9–2.0 µs) normalises the pooler output into `xm` and the K1 GEMV
  then reads `xm`. Each K1 CTA already reads the whole `xm` row (16 KB) for its K-chunk, so the norm can be
  computed by the first CTA of each row block and broadcast through the cluster (or: each CTA computes it
  redundantly from its own read — 16 KB of extra reads per CTA at T=1 is 64 CTAs × 16 KB = 1 MB, 0.24 µs).
  Saves a kernel + one write+read of `xm` (T·4096 bf16 = 2 MB at T=256, 8 KB at T=1).
- **Arithmetic.** −1.5 µs at d1s (0.22 %), −1.5 v1s (0.15 %), −1.0 d16s/d32s (0.09 %), −0.5 each full
  (0.04 %) ≈ **+0.35 %**.
- **Effort / risk.** **S–M** / low (the `bnd_rownorm` path with `cbnd` already exists; this is making it the
  default rather than a `cbnd` variant).
- **Rules.** none.
- **Tried before?** `cbnd (1,0,1,1)` already fuses some boundaries at T ≤ 32 (`NOTES.md:741`), so the
  *machinery* is proven; what is untested is doing it unconditionally at buckets 1/8/16/32 where the 2 µs
  kernel is 2.4 % of d1s.
- **Test plan.** Prepare A/B, all 12 shapes.
- **First experiment.** Force `_cb(plan,1,T)=1` at buckets 1/8 and time d1s/v1s.

### I8. `qkv_post` into the attention prologue (buckets 256)
- **Mechanism.** `_qkv_post_kernel` (6.9 µs at v32s/v32f) does RoPE + fp8 quantisation of q/k/v. The
  attention kernel reads exactly those buffers. Fold it into the attention kernel's prologue (the cz `lskc`
  qkv writes bf16; the attention could rope+quantise in registers before the first KV tile).
  Saves a kernel + 0.6 MB of round trip. The attention track tested a *fused WV8 prologue* at T8f and it
  lost (`NOTES.md:656` wv8f −2.7 %), but that was for a different reason (it removed `_qkv_post` from a
  path where it was already overlapped).
- **Arithmetic.** −3 µs at v32s (0.07 %), −3 v32f (0.03 %) ≈ **+0.1 %**.
- **Effort / risk.** **M** / M. Low value; listed so nobody re-derives it.
- **Tried before?** Partially (`wv8f` at T8f, lost). Different bucket, different path.

## 3. Overlap ideas (concurrent CTAs, PDL trigger placement, early triggers)

### I9. Router → pooler fusion: the honest arithmetic (closed, do not build)
- **Claim in `NOTES.md:585–586`:** "ranked next step: fuse the router into the pooler lsk kernel".
  **What LAB12 actually measured** (`NOTES.md:655`): `rt4` (router GEMM + routing *removed entirely*)
  88.8 µs vs base 91.4 at T1s, 131.5 vs 133.9 at T8s, and `rt1` (routing removed, router GEMM kept on main)
  was within 0.4 µs of `rt4`. So the *whole side stream* is worth 2.4–2.8 µs and the router's **bytes**
  (8.39 MB) are 2.0 µs of it at 4.17 TB/s. A fused launch still streams those bytes: **ceiling ≈ 0.4–0.5 µs
  = +0.06 %**. At T ≥ 16 rt4 is *worse* (T16 169.1 vs 166.7), so the fusion would have to be bucketed off.
- **Arithmetic.** +0.06 % at best; effort M because it changes the routing epilogue and the K1 `ids`
  producer. **Rank: last.**
- **Tried before?** Measured twice (LAB12 `rt1/rt4/rt2/rt3`, `NOTES.md:655`) plus the pooler PDL sweep
  (`NOTES.md:656`: any PDL mode on the pooler costs +4…+9 µs at every bucket, "the penalty is the pooler grid
  being launched early at all"). The draft kernel is at `o9/pr_src.cu` (unbuilt). **Both levers are dead;
  the note at line 585 should be retired.**

### I10. PDL trigger placement: what is left after the sweeps
- **State.** Every stage is PDL-launched except the pooler (measured loss), K1 at T≥128 (measured loss,
  `NOTES.md:713`) and the cuBLAS calls. Unpooler mode 1 (weights pre-issued before `griddepcontrol.wait`) is
  adopted at T16/T32 only (−0.3…−1.2 µs, `NOTES.md:713`).
- **Idea.** Extend unpooler mode 1 to buckets 1/8 and 128 where it is currently mode 0/absent. Expected
  −0.3…−1.2 µs at d1/v1; +0.05 % geo. **Effort S.** No new mechanism, just an A/B cell the table skipped.
- **Second, larger lever: the *trigger point* inside the attention kernel.** `sl`/`wv9` trigger dependents
  as soon as their last KV tile is reduced. At full shapes the kernel has a long split-K merge tail
  (`merge_tu` 9.4 µs): triggering *before* the merge would let the o-GEMM's weight loads start 9 µs early.
  But o reads `attn` (the merge output) — illegal before the wait, and our PDL audit forbids reads before
  `griddepcontrol.wait`. Instead trigger before the merge and have o *wait*: o's pre-wait work is only its
  W loads (16.8 MB, 4 µs). Net ~2–4 µs at v32f. **Effort M, risk M** (audit). Note: this is exactly what
  `cudaTriggerProgrammaticLaunchCompletion` before the epilogue store does in CUTLASS
  (https://docs.nvidia.com/cutlass/4.7.0/media/docs/cpp/dependent_kernel_launch.html).
- **Tried before?** Early/late trigger placement was swept on the *pooler* (all modes lost) and the qkv
  (mode 5), not on the attention→o edge at 128/256.

### I11. Concurrent CTAs in one kernel (single-launch fusion of two stages)
- **Verdict: no.** The only pair without a data dependency is router ∥ pooler (I9, ≤0.5 µs). Every other
  pair is a true dependency, so a single kernel would need a grid-wide barrier — which is I12's failure mode
  (a barrier costs ~0.5–1 µs and caps each stage at the fused grid's occupancy). A "fused" qkv+pooler+o
  kernel cannot exist at all (attention is in between).

## 4. Megakernel and graph structure

### I12. Instruction-stream megakernel: post-mortem (closed)
- **Measured** (`NOTES.md:741–743`, LAB-CT, d1s): plain 91.17 | PDL 88.24 | PDL + 32 KB pre-stage **80.98** |
  megakernel (G=264, 64 KB pre-stage) **82.98** | sum of isolated stages 84.00.
- **Why it lost, quantitatively.** (a) The chain tax it can remove is 7.17 µs total and PDL already
  removed 2.93, leaving 4.2; (b) it won back only 2.0 of that and paid 2.0 elsewhere — net +2.0 µs vs the
  best chain; (c) G=264 = 2 CTAs/SM caps every stage at 2 CTAs/SM, but the pooler wants 64 CTAs with S=2 and
  the MoE wants 132×2–3, so the MoE's stream rate (the one stage at 4.6 TB/s) is exactly what a 2-CTA cap
  hurts; (d) each of the 11 stage barriers is paid by all SMs, including stages with 18 CTAs (qkv at T=32);
  (e) an 11-stage instruction stream costs I-cache and prevents per-bucket plan changes.
- **Consistent with prior art.** Hazy's Llama-1B megakernel
  (https://hazyresearch.stanford.edu/blog/2025-05-27-no-bubbles) wins because vLLM/SGLang waste ~50 % of
  bandwidth on *launch and tail effects at small per-stage work*. Our per-stage work is already 4.6 TB/s at
  the MoE and 20–200 µs at the large stages, so there is no bubble to remove: the ceiling for a megakernel
  here is the 4.2 µs residual chain tax = +5 % at d1s and ~1 % at v32.
- **What would make it worth revisiting.** If I1 lands and the projections reach 4.4 TB/s, the layer becomes
  ~57 µs at d1s with 7.2 µs of chain = 12 % — then a *domain-specific* persistent kernel (one CTA per
  output tile, stage hand-off through mbarriers, no global barrier) could be worth 3–4 %. Do not build it
  before I1.
- **Rules.** A single-kernel layer is legal (all work inside the call), but the "instruction stream" version
  needs the whole DAG in one source; the current row's per-bucket plans (34 plans) would be lost.

### I13. Graph structure: four cheap audits
- **G1. Single-stream after I9.** Fusing the router removes the only side stream → fewer event nodes
  (2 `wait_stream` per call become 0). Under CUDA-graph replay an event record/wait node is ~0.2–0.4 µs at
  d1s. **+0.05 %.**
- **G2. `join_all()` at the end.** `pfs` (prefetch stream) is forked only when `pfa_*`/`pf*`/`pfu` > 0, all
  0 in the frozen plans — so no cost today. Keep it that way: any future prefetch knob re-adds a join.
- **G3. The `k1pdl` join position.** `main.wait_stream(side)` sits *before* `row_norm` so K1 can pre-read
  `ids` (line ~6764). It forces `row_norm` (2 µs) to wait for the routing kernel even though it does not
  read `ids`. In practice the routing finishes during the pooler, so this is free — but it is free *because*
  the router is hidden, i.e. it would silently become the critical path if the router ever slows. Do not
  reorder; document it.
- **G4. Allocation inside the captured region.** `torch.empty` calls are captured into the graph's private
  pool (fine), but `inter`/`y` (33.6 MB at T=256) are re-allocated per call from that pool; with the
  allocator's graph pool that is a no-op at replay. No action.

## 5. What the leaders may be doing

Board facts (`lb_muse_decode_layer.json`, 790 ranks): leader `pjmullin3` 2.3986 with **screened 2.2446**
(−6.4 % on rerun); ranks 3–15 span 2.3104 → 2.1909 with 1–34 attempts each (five of them at 2.19–2.23);
`caoshiyi` reached **2.2571 on 1 attempt**; we are 166th with 7 attempts.

- **The screened number is the real target.** A 6.4 % drop between submission and screening means a plan
  that is shape- or routing-sensitive (or a lucky median). 2.2446 is what a rerun produced, and our −20 %
  target should be measured against it, not 2.3986.
- **1 attempt at 2.257 is a different implementation, not tuning.** The plausible recipes that get 2.25
  from a clean start, in the order they match our measurements: (a) FA3 flash-decoding for the full layers
  (the KV path is our 2.2 TB/s stage; FA3 with proper TMA multicast + deep stages reaches 3.5–4 TB/s),
  (b) grouped/decode-once W4A16 MoE (Marlin-style, exactly the r19/mkw mechanism), (c) fused norms (one
  kernel per boundary), (d) cuBLASLt for all projections. Nothing exotic.
- **What would NOT get there:** layer fusions (our I4–I8 sum to ~1 %), PDL placement (swept), persistent
  megakernels (measured to lose here). The size argument is sharper than the mechanism one: a 2.30 geomean
  implies ≈2.6× at d1s, i.e. ~63 µs, and our routing-forced wall for d1s is 73 µs at 4.17 TB/s (66 µs at
  4.8 TB/s *and* the four projection matrices compressed to 0.75×, which is what the cz path already does for
  three of them). So the leaders are **at the byte wall with lossless-compressed projections and peak-rate
  streams**, not structurally different: cz everywhere + 4.6–4.8 TB/s on every stage reproduces 2.3.
  That also means our own cz block (already in the row at T ≤ 16) is more valuable than any fusion on this
  list — extending it to `o` and to the 128/256 path is part of I2's fix (b).
- **Where I would look for their code.** The board's `job` values are per-submission; the only public
  artefacts are the challenge repo and the per-problem reference. Prior art worth reading (not copying):
  Hazy megakernel (https://hazyresearch.stanford.edu/blog/2025-05-27-no-bubbles), CUTLASS dependent launch
  (https://docs.nvidia.com/cutlass/4.7.0/media/docs/cpp/dependent_kernel_launch.html), CUDA PDL chapter
  (https://docs.nvidia.com/cuda/cuda-programming-guide/04-special-topics/programmatic-dependent-launch.html),
  and the MoE track's own r19 notes (`problems/moe_w4a16/NOTES.md:216–292`), which is our best in-house
  copy of the "grouped decode-once" recipe that the MoE leader (2.620) is presumably using.

## 6. Long shots (flagged: higher variance, some have bad precedents)

| id | idea | why it could work | why it probably won't | est. | rules |
|---|---|---|---|---|---|
| L1 | **Lossless compression of the NVFP4 block scales.** Scales are 1 B per 16 values = 11 % of the expert stream; if their exponent set is small, a 3–4 bit code halves that (→ 5.5 % fewer MoE bytes) | at v32s −80 MB ≈ −19 µs; at d1s −9 MB ≈ −2 µs | unpack cost per 16 values may exceed the 0.3 B saved; prepare must re-encode 1.8 GB inside 250 s | +0.5–0.8 % | "compress losslessly if you like" — allowed |
| L2 | **`y` in bf16 instead of fp32** for the combine (T ≥ 128) | halves 33.6 MB at T=256 | the reference sums 8 expert outputs in fp32; per-expert bf16 rounding adds ~1e-3 relative, and the tolerance tail is already ~0.1 % per call at B32 (`NOTES.md:178`) | +0.1 %, risky | probably *below* reference precision — do not |
| L3 | **Split the full-attention KV read across two streams** (head blocks) with one merge | wv9 reads 524 MB at 2.2 TB/s; two grids double the in-flight bytes | that is attention-backlog A2 (split-KV)→merge, i.e. the merge cost we already pay; the layer would just be adding a second merge | +1–2 % (if the attention track does not) | fine |
| L4 | **Keep `s` (8.4 MB) L2-resident with an access-policy window** across its 4 passes at T=256 | L2 is 50 MB; 4 passes × 8.4 MB = 33.6 MB of traffic, ~7 µs | the pooler + MoE stream 1.4 GB in between; persistence would have to be re-asserted per call, and the MoE's own streaming would evict it | +0.15 % | allowed (within-call) |
| L5 | **A second 0.9 GB MoE weight copy** in an mkw-friendly layout to enable r19 at 256 without a prepare rebuild | avoids per-call repack | explicit rule risk: "don't store them at a different precision"; a *wider* copy is forbidden and the prepare budget cannot take another 0.9 GB build (202 s used, 250 s hard) | — | no |
| L6 | **`cp.async.bulk.prefetch.L2` of the *next* stage's weights during a latency-bound stage** | the attention at full shapes leaves ~2 TB/s idle for 100+ µs (200 MB of slack) | measured four ways already: `pfa` (+2…+6 all 12), `pfr2` (+2…+7), `pfw2`, `pfu` all lost. Mechanism: the prefetch evicts the KV tiles whose L2 reuse is what makes the attention work at all | − | do not repeat |
| L7 | **Recompute the router from `s1` instead of routing on `h`** to start it before the pooler's norm | would overlap the router with the attention/o phase | needs `h = rmsnorm(s1)·(1+w)` anyway; the norm is 8192-wide per token, i.e. the same read | ~0 | fine |

## 7. Ranked top 10

Est. geo = my per-µs table (§0.2) applied to the expected deltas, discounted once. "Check" = exact-file
`okc check`; "LAB" = measure-only A/B inside prepare; "H200" = the 2–3 h dev session + nsys.

| # | idea | shapes | est. geo | effort | tried before? | test venue |
|---|---|---|---|---|---|---|
| 1 | **I1** projection GEMV bandwidth: D-sweep → S-split-K → TMA smem ring (1.5–3.1 → 4.4 TB/s) at T ≤ 32 | all, biggest d1/v1/d16/d32 | **+5.0 %** (2–9) | S then L | not tried (lsk tile/depth never tuned in-layer; H1's TMA ring was aimed at the MoE, which is already at 4.6) | LAB (D/S) → H200 (TMA) |
| 2 | **I2** re-tune the cuBLAS projections at 128/256 (1.5–2.9 → 3.5+ TB/s, kill `splitKreduce`) | v16s/v16f/v32s/v32f | **+1.5 %** (0.6–2.5) | S (→M) | same mechanism done on bf16_proj (B2/B3); decode's 128/256 never bandwidth-checked | H200 (attribute rows) → LAB → check |
| 3 | **I3** MoE W2 stream rate 3.35 → 4.4 TB/s (ks/dss on bs ≤ 16 W2 variants) | d1, v1, d16 | +0.6 % (1.1 max) | S | not looked at; K2 is 2× less efficient per byte than K1 at bs ≤ 16 | LAB |
| 4 | **I3b** port MoE r19 (decode-once, expert-major task order) into bucket 256 | v32s/v32f (+v16) | +0.5 % | M | r19 measured −4.2 % at bs256 on the MoE problem; only r15_f2 was tried here | H200 (build) → LAB → check |
| 5 | **I5** `ffn_bnd` into the unpooler epilogue (cluster reduction) | d16, d32, v16s | +0.4 % | M | `fuse_boundary` (moments design) lost badly (`NOTES.md:1021`); this is narrower | LAB → check |
| 6 | **I7** `row_norm` into the qkv prologue | all ≤ 32 | +0.35 % | S–M | `cbnd` fuses some boundaries already; never forced at buckets 1/8 | LAB → check |
| 7 | **I6** attention merge → o-projection prologue | v16f, v32f, v32s | +0.28 % | M | no | H200 (two tracks) |
| 8 | **I4** combine into K2 (`fz`) + TMA reduce at 128/256 | v16, v32 | +0.27 % | M | `BACKLOG` D1, never built; MoE's own fused combine lost on mkw | LAB → check |
| 9 | **I10b** attention trigger before its split-K merge (o waits, its W loads pre-issue) | v16f, v32f, d32f | +0.15 % | M | trigger placement swept only on pooler/qkv | H200 + SASS audit |
| 10 | **I8** `qkv_post` into the attention prologue | v32 | +0.1 % | M | `wv8f` fused prologue lost at T8f (different path) | LAB |
| — | **I9 + G1** router→pooler fusion (ceiling 0.4–0.5 µs) + single-stream graph | d1, d16 | +0.1 % | M | LAB12 `rt1/rt4/rt2/rt3` measured; `o9/pr_src.cu` unbuilt — **retire it** | LAB |

Sum ≈ **+8.7 %** → 1.794 → **~1.95**. The remaining ~10 % to the screened leader is **not on this list**:
it is the attention KV path at full shapes (+3–6 %, attention track A2/A3) and the MoE's grouped
decode-once at ≥ 128 pairs on the *large* buckets (+1–2 %, MoE track r19 beyond what I3b captures). A
decode-only agenda tops out near **1.95–2.00**; 2.24 requires the attention track's KV work as well.

## 8. Test protocol for tomorrow's H200 session (2–3 h)

Order matters; each step either kills or funds the next.

1. **Counter run (20 min).** One nsys profile at d1s, d32s, v32f with `dram__bytes_read.sum` +
   `dram__throughput.avg.pct_of_peak_sustained_elapsed` per kernel. This single measurement decides the whole
   agenda: if `moe_gemm` shows ≥ 4.4 TB/s and `lsk`/`nvjet` show ≤ 3.2, I1 is the target (as modelled). If
   `moe_gemm` shows ≤ 3.5 TB/s, the MoE has 20–25 % of headroom instead and becomes the #1 target.
2. **LAB-D (40 min).** `lsk` D ∈ {2,3,4} × S ∈ {1,2,4} at T=1 pooler/qkv/o and T=32 pooler → achieved TB/s.
   Kill criterion: no combination > 3.5 TB/s (then it is issue-bound and only a TMA rewrite helps).
3. **Algo sweep (30 min).** cuBLASLt algos at M=128/256, total time incl. reduce.
4. **Chain timeline (40 min).** The `D4` task from the backlog: real idle gaps per link, so I4/I5/I6 are
   sized against the truth rather than the profile.
5. **Correctness only, local 5070 Ti:** any new `lsk` variant, the `fz` path, the cluster ffn epilogue
   (rel ≤ 2.8e-3, 0 device errors, `--graph`).

Hard constraints that apply to every idea above: all work inside the timed call; no output caching; nothing
input-dependent in `prepare` (only weight prep, and it must be admitted against the remaining-time guard —
the current row is ≈202 s on the dev node, hard deadline 250 s, failsafe 290 s); no wider or
lower-precision weight copies (NVFP4 stays NVFP4, BF16 stays BF16, compression must be lossless); no read of
a predecessor's output before `griddepcontrol.wait`; no harness or timing tampering. Every idea above is
byte- or launch-level and passes all of these.

## 9. What I would do first, in one line each

- Today (no GPU): I2's attribution question can be half-answered by re-reading the v32s profile with the four
  `nvjet` rows attributed to matrices — if the 128 µs is real, that is the cheapest 1.5 % on the board.
- Tomorrow, H200, first 20 minutes: the DRAM-counter run in §8.1. Everything else is conditional on it.
- This week, if I1's D-sweep passes: a TMA-ring `lsk` variant, bucketed at 1/8/16/32 only.
- Do not spend any more time on: router→pooler fusion, pooler PDL, L2 prefetch, megakernels, or K2+combine
  fusions below T=128.

## 10. Citations used

- `problems/decode_layer/NOTES.md`: 28–34 (PDL SASS audit), 178 (tolerance tail), 585–586 (router-into-pooler
  "ranked next step"), 654–656 (O9-1 LAB12 / O9-3 TUNE12 — the two decisive measurements), 685–691 (chain
  tax, megakernel), 712–713 (O8-5 cz, O8-6 pooler PDL/unpooler), 741–743 (LAB-CT stage table), 1021
  (`fuse_boundary`).
- `problems/moe_w4a16/NOTES.md`: 216–230 (r19 mkw design), 253–292 (H2: −4.2 %/−3.5 % at 256, +9 % at 128).
- `dev/research/OVERHEAD_SWEEP_2026-10-27.md`: #1 (fused combine), #4 (boundaries), #6/#7/#8 (bf16
  splitKreduce), per-problem summary.
- `dev/research/RENTAL_2026-10-27.md`: chain tax 7.5 µs, PDL saves 1.5 µs, Marlin JIT 217 s.
- `dev/research/hypotheses_decode_layer.md` H1 (TMA/deep-ring mechanism, applied here to the projections).
- `dev/research/ideas/BACKLOG_2026-10-27.md` D1–D4, B2/B3.
- Web: Hazy Research megakernel (https://hazyresearch.stanford.edu/blog/2025-05-27-no-bubbles); CUDA PDL
  (https://docs.nvidia.com/cuda/cuda-programming-guide/04-special-topics/programmatic-dependent-launch.html);
  CUTLASS dependent launch (https://docs.nvidia.com/cutlass/4.7.0/media/docs/cpp/dependent_kernel_launch.html).
