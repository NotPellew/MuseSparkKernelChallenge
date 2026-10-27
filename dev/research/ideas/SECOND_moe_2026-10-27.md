# SECOND opinion on `IDEAS_moe_2026-10-27.md` (muse_moe_w4a16)

Independent verification for `dev/research/ideas/SECOND_OPINION_BRIEF.md`. Read only: the problem dir
(`TASK.md`, `reference.py`, `nvfp4.py`, `baseline.py`, `cand_r19_fc.py`, `NOTES.md` 1,476 lines, `DESIGN_r20.md`,
`DESIGN_r9_prior-art.md`), `profiles/cand_r19_fc.9578a411f18646a5.txt`, `dev/research/RENTAL_2026-10-27.md`,
`dev/research/OVERHEAD_SWEEP_2026-10-27.md`, `dev/research/ideas/lb_muse_moe_w4a16.json`, `r20/`. No GPU, no `okc`,
no ssh, no edits outside this file. One CPU-only helper (`/tmp/opencode/fp8_check.py`, torch 2.11 CPU) for the §(f)
numbers.

Row verified: `problems/moe_w4a16/cand_r19_fc.py`, judge 1.9299 (profile 9578a411f18646a5 = 1.93002905227001,
`to_first` 1.3573, rank 221/909 — all match the leaderboard JSON). The six `sglang` / `yours` / `sol` columns in the
list's §0 table are **byte-for-byte the profile**, and the geomean of the six ratios is 1.9299. That part is clean.

**Headline.** The byte model, the 4.05→2.62 arithmetic and the "no algorithmic shortcut" conclusion survive every
check. Four load-bearing things do not:
**(1)** the issue-ceiling argument compares a measured-IPC kernel with an IPC-1.0 ceiling, so its "55 % of 5.7 TB/s"
understates how close the kernel already is (~90 % of its own practical ceiling); **(2)** the bs1 wave-quantization
diagnosis (I4) is built on a tile width the shipped table does not use — bs1 already runs 32-row tiles and ~660 tasks;
**(3)** "r20a/r20b refuted the TMA producer" is false — r20b's result is the opposite, and v3 (built, local-green)
already contains most of I7; **(4)** the combine's (I2/I9) byte counts are ~5× too high because it loads only live
slots. Also the scale share is **11.1 %**, not 6.25 %.

---

## Answers to the six questions

### (a) Byte model, floor, and the 4.4 TB/s roof — **VERIFIED, with two corrections**

Recomputed from source, independently of the list:

| quantity | recomputed | list |
|---|---|---|
| per-expert codes | 3·4096·4096·0.5 = 25.1658 MB | — |
| per-expert scales | 3·4096·4096/16 = 3.1457 MB | — |
| per-expert total | **28.3116 MB** (`0.5625 B/param`, `nvfp4.BLOCK=16`) | 28.31 MB ✓ |
| scales as a share | **11.11 %** | 6.25 % ✗ |
| floor (bs1…bs256) | 11.42 / 37.32 / 52.52 / 70.76 / 101.34 / 108.94 µs | identical ✓ |
| `touched = 0.75·distinct`, 1/0.75 = 1.333 | ✓ `reference.py:122-136`, `ROUTING_SHARE=0.75` | ✓ |
| 4.05 TB/s + 4 µs | **2.6191** | 2.62 ✓ |
| 4.2 / 4.4 / 4.0 | 2.7101 / 2.8306 / 2.5889 | 2.71 / 2.83 / 2.59 ✓ |

The byte model is exact and the geomean arithmetic reproduces to 4 digits at every rate tested. Two corrections:

1. **4.4 TB/s is the hardware roof, not this workload's roof.** `NOTES.md:703` (H6, measured on *real* routed expert
   slabs, 369/470 MB) gives 3.40–3.53 TB/s slab-ordered, 3.80–3.85 block-ordered, and **4.02–4.10 with plain
   `ld.global.v4`** — i.e. the best rate ever measured *on this problem's weight data* is ~4.10, not 4.4. The 4.40–4.45
   figure is a 512 MB flat-buffer microbenchmark (`r20b`, `NOTES.md:120-128`). Also relevant: the ldg path needs
   **4 CTAs/SM** to reach 4.31–4.37, and every scored MoE kernel runs 1–3; only cp.async (4.38–4.41 at 1–2 CTA/SM) and
   TMA 1D ≥8 KB (4.37–4.41 at 1 CTA/SM) reach the roof at the low occupancy this problem runs. So the target "4.05
   TB/s uniformly" is not just below a nominal roof, it is at the measured practical ceiling, and it is only reachable
   with an async-copy producer. The list's framing is right; the label "4.4 (measured H200 roof)" should be "4.02–4.10
   measured on this data; 4.4 hardware".

2. **The "max speedup at 4.4" column (and the 46.6 %) is a bound on a rate nobody has hit, and it ignores the
   non-weight traffic.** The kernel also moves x, inter, y (fp32, live slots only) and out: ~1.6 % of the stream at
   bs128, ~3.3 % at bs256 — so "4.4 TB/s of weight bytes" implies ~4.47–4.55 TB/s of real DRAM. Headroom quoted
   against the **leader** (2.6196 = the 4.05 row) rather than against 2.83 is the useful table:

   | shape | list "max at 4.4" | at 4.05 (leader) | headroom | worth |
   |---|---|---|---|---|
   | bs256 | 3.88 | 3.58 | **1.72×** | +9.4 % |
   | bs1 | 3.73 | 3.49 | **1.50×** | +7.0 % |
   | bs128 | 3.15 | 2.91 | **1.39×** | +5.6 % |
   | bs16 | 2.35 | 2.17 | 1.23× | +3.4 % |
   | bs8 | 2.47 | 2.29 | 1.21× | +3.2 % |
   | bs32 | 1.94 | 1.79 | 1.18× | +2.8 % |

   Product = 1.358 = exactly `to_first` 1.3573. So the whole gap to first is +35.8 %, not +46.6 %, and the list's
   per-shape "worth" numbers are each ~1.2–1.5 points high. The *ordering* (bs256 > bs1 > bs128 ≫ bs16/8/32) is
   unchanged — that is the list's most useful contribution and it survives.

3. Minor, but it makes three cells wrong: the **K1/K2 TB/s columns are not on a consistent byte base.** bs8…bs128 use
   ⅔ and ⅓ of the *true* 28.31 MB/expert bytes (checked: 3.16 → 159.1 MB, 3.34 → 223.7, 3.85 → 301.4 ✓). bs1 uses ⅔ of
   the **floor** bytes, so its 1.66/1.42 are 25 % low (true K1 2.21, K2 1.89 TB/s). bs256's 1.83 is the *cold half*
   only, so it is not comparable with the others. And every one of these rates divides an *expected* distinct-expert
   count by a *single routed sample*, so they carry ±10–15 %; at bs32 the derived 3.85 exceeds the `ncu`-measured
   3.15–3.42 (`NOTES.md:65`) and should not be quoted as a measurement.

Also: the 4 µs fixed-cost assumption is doing a lot of work and is not hardware-derived. `TASK.md:70` says the judge
*subtracts* ~4 µs from **both** sides, so the 4 µs in the model is an added ramp/tail assumption, not the graph tax.
Sensitivity: at 4.05 TB/s, overhead 4 → 2.62, overhead 2 → 2.67, overhead 0 → 2.80. The conclusion is robust
(2.62 needs ≥3.94 TB/s even at 2 µs), but state it as an assumption.

### (b) 21.6 instr/code word, 5.7 TB/s ceiling, "55 % of it" — **arithmetic right, interpretation wrong**

- The formula is right: 4 warp-inst/cycle/SM × 1.83 GHz (`RENTAL` finding 1 reads 1830 MHz) × 132 SM × 32 lanes ×
  4 B/instr = 1.2368e14 B/s ÷ I. At I=21.6 → **5.726 TB/s** ✓; at 14 → 8.83 ✓. Two slips: the printed intermediate
  "7.32e9 / instr code words/s" is the per-SM *warp*-instruction rate and is missing the ×32 lanes (the final number is
  correct), and **16.5 gives 7.50, not 7.7**.
- `21.6` is not an ncu number: it is a SASS count of the **bs16** K1 hot loop, 554 instr per k256 super-step = 17.3/qw,
  plus a 67-instr ring block and a ~70-instr x block (`DESIGN_r9_prior-art.md:105-108`). bs128 has never been counted,
  so the list's "measure 21.6 first" is half-done already.
- **The "55 % of the ceiling" framing is the error.** `NOTES.md:467` says it outright: *"at 21.6 instr per 32-lane
  q-word the stream needs IPC ~0.52 per SMSP, measured 0.55-0.6"* (same figure in `DESIGN_r9.md:49`). IPC 0.55–0.60 is
  the *measured* issue rate of this instruction mix. Put the measured IPC into the same model: 21.6 instr/word at IPC
  0.575 → **3.29 TB/s**, which is exactly the 3.15–3.42 that ncu sees. So the kernel
  is at **~90–100 % of its own issue-limited ceiling**, not 55 % of an achievable one. The 5.7 TB/s number is the
  IPC-1.0 bound; there is no "stall headroom" of 1.8× sitting there, and "the rest is stalls" mislabels the gap:
  the model with measured IPC predicts the measurement with no residual.
- Consequence for the ideas that quote the ceiling: the only lever is **fewer instructions per code word** (which is
  exactly r20/I7) or a cheaper instruction mix (wgmma). That is confirmed by the co-bound probes (`NOTES.md:465-467`):
  bs32 K1 full 96.3 / comp-only **84.4** / weights-only 80.4 → **bs32 K1 is compute-bound**; bs16 K1 69.2 / 62.0 / 61.8
  → co-bound at 1.11×, so perfect decoupling is worth ~10 % at bs16 and ~12 % at bs32, not the 25 % an instruction-diet
  projection assumes unless the diet actually lands.

### (c) bs1 wave quantization (165 tasks / 132 SMs) — **WRONG** (verified in source)

The task decomposition is `RBG = NW/KS` (`cand_r19_fc.py:1281`), rows per task `= RBG·RB·16`
(`:706 rb0 = (ti.rbg*RBG + r)*RB`), and `NRBG = nrb/(RBG·RB)` with `nrb=512` for w13 and `256` for w2
(`:1325`, `:1858`, `:1884`); `T = Σ_e ceil(cnt_e/(8·NT8)) · NRBG` (`:2860-2870`, `:319`). The shipped bucket table is
`DEFAULTS` (`:2061`), and the profile's template arguments confirm which variant ran.

| shape | variant (profile) | RBG·RB | rows/task | tasks/expert | T | grid G | waves |
|---|---|---|---|---|---|---|---|
| bs1 K1 | `<8,8,2,1,…>` | 1·2 | **32** | **256** | **~660** | 264 (`c1=2`) | **2.5** |
| bs1 K2 | `<8,4,1,1,…>` | 2·1 | **32** | **128** | **~330** | 396 (`c2=3`) | <1 |
| bs8 K1 | `<8,2,2,1,…>` | 4·2 | 128 | 64 | 540 | 264 | 2.0 |
| bs16 K1 | `<8,4,2,1,…>` | 2·2 | **64** | **128** | **1545** ✓ | 264 | 5.9 |
| bs32/128/256 K1 | `<8,2,2,2/4,…>` | 4·2 | 128 | 64 (×chunks) | 1022 / 4379 / 1563 | 264/264/132 | — |

bs16's 1,545 reproduces `NOTES.md:465` ("K1 tasks 1545 → 5.85") exactly, which is the proof that the formula is right.
So the list's arithmetic only holds at **bs8**. At bs1 the kernel already runs 32-row tiles — the very thing I4
proposes as the fix — and `_grid = 132·min(cps, occupancy)` (`:2268`) puts 2 CTAs/SM there, so the tail factor is
2.5/3 = 1.2, not 1.25/2 = 0.62. **I4's diagnosis and its +2.7–4.8 % are unsupported**; the 2.21 TB/s at bs1 has to be
something else (per-CTA prologue on 264 CTAs for a 22 µs kernel, and per-task in-flight bytes: a 32-row × k-slice tile
is a small ring).

The *real*, already-quantified tail is elsewhere: **K2 at bs16** — 386 tasks, 1.46 per CTA, factor **1.394**
(`NOTES.md:465-467`), with the fix already written down ("K2 split finer at bs16 (quantization 1.39 → 1.16)", worth
~7 µs = +1.1 % geomean). The list says "bs8 … do not touch it" and aims at bs1; it is aimed at the wrong end.

Where a bs1 tail *could* still be: **K2**, not K1. `DEFAULTS[1]` gives K2 `c2=3`, `minb=3`, 18.9 KB smem — if the real
occupancy is 3, its 330 tasks fit one wave over 396 CTA slots (no tail, 83 % of the machine busy for one task-time);
if it is 2, 330 tasks over 264 slots is 1.25 waves → factor 1.6 → ~4.8 µs → **+2.6 % geomean**. That is the same order
as the list's I4 claim, in the right kernel, and it is settled by one host query plus one K2-alone timing — which is
the experiment I4's "first experiment" should have been.

### (d) Overlap with r20, and "r20a/r20b refuted the TMA producer" — **claim is FALSE**

`DESIGN_r20.md:207-217` + `NOTES.md:97-133`:
- **r20a**: v1 lost on the judge; the *streaming-only probes* reached 1.3–2.8 TB/s. Cause: v1 issued ~4 TMA
  warp-instructions per 18 KB stage (codes, scales, x-row loops), and each TMA warp-instruction costs the issuing warp
  **110–130 ns**.
- **r20b**: *"TMA is not capped: 1D bulk copies of ≥8 KB, or several issuing lanes, run at the DRAM roof (4.4 TB/s) even
  with 64 KB in flight and 1 CTA/SM"* (`NOTES.md:126`). That is the **opposite** of a refutation.

So r20a refuted *one issuing pattern designed around 2 KB ops*, and r20b established the cost model that fixed it.
v3 (built 13:15–13:50, local-green, **never timed on the H200**) is one TMA instruction per stage, and its consumer is
already at **~81 instructions per k64 step ≈ 20 per code word** (`DESIGN_r20.md:230`, `NOTES.md:37`). The handoff at
`NOTES.md:1-10` is explicit: v1 lost, v3 untimed; the next check is r20c/r20d after the 00:00 UTC rollover.

What that does to the three engine ideas:
- **I7 is not a new idea; it is a patch to v3, and half of it is already in.** Its premise number (98–117 instr/k64) is
  v1's consumer, superseded by ~81. Its target ≤64/k64 = 16/code word *is* r20's own 16.5 target
  (`DESIGN_r20.md:48`). (c) LDS.128 for 4 code words is already there ("LDS.128 codes + LDS.64 scales", §7); (a)
  descriptors in uniform registers with 4 back-to-back HGMMA is already there (role dispatch, §11). What is genuinely
  left is (b) unroll-by-S address hoisting and (d) LDS.32 for scales. Verdict: fold into r20, don't run it as its own
  line.
- **I6 is r20 stage 3**, and its first experiment ("add the K2 entry to the r20c lab, `("ws",(k1,df,k2))`") is already
  the r20d lab's third column (`NOTES.md:144-149`; `DESIGN_r20.md:199`). Its *premise* is also wrong: it claims K2 is
  14–21 % worse per byte than K1 on the strength of the §0 table, but the K-alone measurements are **K1 3.24 / K2 2.92
  at bs16 and K1 3.10 / K2 2.92 at bs32** (`NOTES.md:464`) — K2 is 90–94 % of K1. The
  §0 K1/K2 columns are the inconsistent-byte-base artefact from (a). K2 still deserves the engine (it is the cheaper
  GEMM to port, K=4096, no SwiGLU), but not for the stated reason: its +9.4 % is the same "engine hits 4.2 TB/s"
  conditional as I7, so the two are not additive and I6 should be read as "add the K2 column to the r20d lab", not as a
  separate +9.4 %.
- **I8** (register ring + wgmma) is a real, untried combination, but its instruction saving is overstated: per
  `DESIGN_r20.md:46` the whole weight-load line is `LDG 0.25 + ring` for the board vs `LDS 0.25 + 0.125` for the smem
  path — the round trip costs ~0.4 instr/code word, not 4. Its 21.6 → 17.5 should be ~21.6 → 19.3 (≈0.9 for the
  MMA-tile widening + ~0.4 loads + ~1 barrier), i.e. a 6.3 TB/s ceiling, and the doubled A-buffer register pressure on
  a 221-reg kernel is the real risk. Park it behind v3's H200 number.
- **"bs1 and bs256 have no in-flight work at all" is wrong.** r20 stage 4 is *"bs1 … and bs256 cold side on the
  engine"* (`DESIGN_r20.md:170`, §9: "2.5 needs bs1 and bs256 on the engine too (stage 4)"). Nobody is *coding* it yet,
  but the design already owns it, and the list's conclusion ("a plan that spends the remaining budget only on r20
  reaches ~2.25–2.35") restates r20's own §9 number — so the two documents agree on the arithmetic and disagree only on
  who is allowed to claim stage 4.

### (e) L1, "probe the image for a production NVFP4 MoE kernel" — **RULE-OK, but ALREADY DONE and value is inverted**

- **Already explored, by two independent source-verified surveys.** `NOTES.md:910`: *"nothing in the image is a
  drop-in (flashinfer `mm_bf16_fp4` = SM100/120 only; flashinfer SM90 W4A16 MoE = **MXFP4**, lossy for NVFP4; DeepGEMM
  FP4/`mega_moe` = SM100; hpc = FP8) → own kernel."* (The list cites `NOTES.md:889`; it is line 910.) The only unprobed
  name left is `humming-kernels 0.1.12`.
- **The premise inverts.** The production NVFP4 SM90 W4A16 MoE kernel *in the judge image is the baseline*
  (`baseline.py`: SGLang `MoeSpark1xFp4Experts._forward_marlin` → `moe_wna16_marlin_gemm`), and it is **1.93× slower**
  than our kernel. "If something exists at 4 TB/s it beats every idea here" cannot be true for the whole computation;
  it could only be true for a *helper*.
- **The one genuinely useful in-image production kernel is a K3, not a GEMM**, and the list misses it: SGLang's SM90
  `FusedPostExpertNormWeightedSumTRTLLM` (clusters, PDL, vectorised), flagged at `NOTES.md:910` item 4 as "a cheap K3
  replacement to A/B". That is the same target as I2 and it is a real S-effort, low-risk A/B. It belongs in the list and
  L1 does not mention it.
- **Rules.** `TASK.md:78` bans patching timing, reading harness frames, touching harness I/O or secrets, **editing
  loaded modules**, **importing the reference**, spawning processes, using the network. Importing a library kernel is
  not on that list, and the baseline itself imports SGLang kernels — so it is *legal*. It is also in the upstreaming
  spirit *for a helper* (SGLang switching its K3 is a genuine upstream win); a whole-kernel swap would be legal but not
  an original kernel, and the post-challenge rerun would show it as such.
- **Prepare cost.** Zero extra if the library is prebuilt; the hazard is JIT. `RENTAL_2026-10-27.md` finding 7 is the
  precedent: a cold-container Marlin JIT is ~217 s and pushed one prepare to ~407 s against the 300 s cap. Any library
  that ninja/Triton-compiles on first use must be warmed inside prepare, and "no SGLang JIT in prepare" is a standing
  rule. Budget one prepare self-test to time it before trusting it.
- **Venue.** Not an `okc check`: `NOTES.md:907` says the judge queue is ~12 min/job and to launch only (a) final
  verification or (b) one decisive experiment. `import humming` is neither. It is an H200 lab-slot probe (tomorrow's
  session), and the K3 A/B is an ordinary lab entry.

### (f) "FP8 weights are 3.6 % error" and "scales are already E4M3" — **first VERIFIED (3.43 %), second VERIFIED, but the 6.25 % share is WRONG**

I rebuilt the exact bank CPU-side from `nvfp4.random_weights`' distributions (uniform 16-code patterns, log-normal
E4M3 block scales, `gs = 1/√(8.6·mean_sq·k)`) at N=2048, K=4096:

- **e4m3 rounding of the dequantised bank: rel-L2 = 0.0343 (3.43 %), max per-element rel 5.6 %.** Output rel-L2 of
  `x @ W.T` at m=256 with the rounded bank: **0.0343** — the weight error passes straight through to the judge's
  metric, 2.3× the 1.5 % budget. The list's 3.6 % is the right ballpark. (Rounding *before* folding `gs` gives 2.18 %,
  because `gs` is not a power of two; 3.43 % is the number for the bank as the kernel sees it.) **VERIFIED.**
- **The decisive argument the list omits is bytes, not error:** e4m3 is 1 B/param = **50.33 MB/expert vs 28.31 MB**,
  i.e. **+78 % stream** for any variant of the idea. L3 should be killed on that line first; the 3.43 % error (which is
  only 2.3× over budget, and would still pass the per-row 5× check) is the second reason, and the rule ("don't store
  them at a different precision", `TASK.md:76`) the third.
- **"Scales are already E4M3" VERIFIED**: `reference.py:36-37` (`float8_e4m3fn`), `nvfp4.py` docstring and
  `BLOCK = 16`. **But "6.25 % of it" is wrong: 11.11 %** (3.1457 / 28.3116 MB), and at bs256 the scales are
  **76.9 MB of 691.7 MB**, not "43 MB". Arithmetic checks: `0.0625/(0.5+0.0625) = 0.1111`. Consequences:
  I11's "(a) pre-expand to bf16 doubles them 6.25 → 12.5 %" is really **11.1 → 20.0 %** (bank grows 28.31 → 31.46 MB,
  +11.1 %), which makes its "net negative on bytes, so only viable at bs ≤ 32" *more* true, not less; and §0's "scales
  … are 6.25 % of it" should read 11.1 %.
- Bonus that changes I11's verdict *reason* (not its verdict): the scale alphabet is only **30 distinct E4M3 bytes**
  (log-normal 2^N(7,0.4) clamped to [8,448]) with **3.71 bits of entropy** — so ≈54 % of the scale share, **≈5.9 % of
  the whole stream**, is losslessly recoverable in principle, at ~1–2 extra instructions per code word (a BFE + the
  existing 256-entry LUT). That is not "−0.5 to +0.5 %, noise" by size; it is killed by the decode cost in a
  co-bound/issue-bound kernel, not by the byte count. Same conclusion, different and stronger reason.
- Related, and it kills L2 outright: **no block scale is ever zero on the judge's data.** `nvfp4.random_weights` builds
  `sf = exp2(N(7,0.4)).clamp(8,448).to(e4m3)` — the minimum is 8.0. The zero-scale evidence in `_mkw_repack_one`
  (`cand_r19_fc.py:3382`) applies to *real* quantised weights; `generate_weights` never produces one, so a zero-scale
  skip index has exactly zero payoff on the scored shapes.

---

## Per-idea verdicts

`Δgeomean` recomputed against the leader's 2.62 (see (a)), not against 2.83. `P` = my probability it lands.

| # | verdict | corrected gain | P | priority | venue |
|---|---|---|---|---|---|
| I1 | **PARTLY** — mechanism right, model wrong | +1.5–2.0 % | 0.45 | **P1** | H200 lab → C |
| I2 | **PARTLY** — not a bandwidth kernel | +0.9–1.5 % (FUSE only) | 0.6 | P2 | L → C (queued) |
| I3 | **VERIFIED** in direction, arithmetic loose | +2.5–4.0 % | 0.45 | **P1** (measure) | H200 ncu → L → C |
| I4 | **WRONG** (source-verified) | ~0 at bs1; real target is bs16-K2, +1.1 % | 0.15 | P3 | host arithmetic (free) |
| I5 | **PARTLY** — mechanism true, size overstated | +0.5–1.5 % at bs1, +0.1–0.3 % elsewhere | 0.35 | P2 | H (null kernel) |
| I6 | **ALREADY-TRIED** (r20 stage 3, premise wrong) | same "engine at 4.2" bet as I7, not additive | 0.4 | P1 *inside r20* | r20d lab (scheduled) |
| I7 | **ALREADY-TRIED / ALREADY-BUILT** (v3 ≈ 20/word) | diet alone ~0–9 % on K1; +21 % needs r20's 4.2 stream too | 0.45 | P1 *inside r20* | L (SASS) → H |
| I8 | **PARTLY** — untried, but 17.5 is really ~19.3 | +6–10 % | 0.3 | P2 | park behind v3 |
| I9 | **PARTLY** — y is 6.3 MB, not 10–15 | +0.1 % | 0.9 | P3 | ride along with I2 |
| I10 | **VERIFIED** (1.9 µs ✓) | +0.07 % | 0.9 | P3 | ride along with I1 |
| I11 | **PARTLY** — 11.1 %, alphabet 30 values | ±0 | 0.1 | drop | — |
| L1 | **ALREADY-TRIED** (surveys done) | K3 A/B only, +0.3–1 % | 0.3 | P2 | H lab, not a check |
| L2 | **WRONG on judge data** (no zero scales) | 0 | — | drop | — |
| L3 | **VERIFIED** (3.43 %) but for the wrong reason | negative (+78 % bytes) | — | drop | — |
| L4 | **ALREADY-TRIED** twice; config was built | ~0 | 0.1 | drop | — |
| L5 | **ALREADY-TRIED**, citation wrong | ~0 | 0.1 | drop | — |
| L6 | **VERIFIED** (no duplicate reads until ~bs512) | 0 | — | drop | — |

Detail on the ones with content the table cannot carry:

- **I1.** The model is wrong: at bs256 K1 the probes are **full 222 / comp-only 204 / weights-only 139.7 µs**
  (`NOTES.md:871`) — it is *compute*-bound, so "46 % → 60 % of DRAM" is not the lever. But the two measured controls
  compose into the right estimate: occupancy is worth **+20.0 µs** at bs256 (+21.2 at bs128, `NOTES.md:868`) and
  dequant-once at equal occupancy is worth **−30.7 µs** (`NOTES.md:869`), so a tile that keeps 2 CTAs/SM *and*
  dequantises once has a ~50 µs ceiling on K1; the list's 188 → 145 (−43) is inside it. What has no support is
  "K2 121 → 100": K2 was never measured with a dequant-once tile, and K2's rate (2.92 TB/s) is already at K1's. Keep
  the K1 half, drop the K2 half. Still the best-supported large-shape item.
- **I2.** `moe_combine` loads **only live slots** (`cand_r19_fc.py:1603 if (lid[s]) … ld_dep_f4`), so at bs256 it reads
  ~385 pairs × 16 KB ≈ **6.3 MB, not 10–15 MB** (and `OVERHEAD_SWEEP` item 1's "2×33 MB" is wrong for the same reason).
  36 µs for 6.3 MB is 0.17 TB/s — the kernel is latency/CTA-structure bound, so "36 → 12 µs at 1 TB/s with 4× the CTAs
  and cp.async" has nothing to bite on, and split-H has no byte justification. The win is the one already built:
  `FEATURES['FUSE']=0` (`:1987`) makes `state["fz_ok"]` false (`:2549`) and skips the prepare self-test (`:2548-2568`);
  flipping it and setting `fz=1` on bucket 256 is the queued retest, worth the `OVERHEAD_SWEEP`'s 20–25 µs
  (+1.5 %). ⚠ that 36 µs is not provably the combine's own time — its row includes the PDL wait for the mkw K2 which
  finishes last in that chain (sum 480.2 vs busy 357.7 vs wall 300.06 does not decompose cleanly), so treat +1.5 % as
  the ceiling until the FUSE self-test prints the paired A/B.
- **I3.** Direction is verified and it is the only idea whose supporting measurement is a *recorded, unstarted* lever
  ("x via a shared-memory tile per CTA at bs128/256 — x L2→SM traffic **~1.5× the weight bytes** at NT8=2 RBG=4",
  `NOTES.md:1125-1126`). Its own arithmetic does not reproduce (230 pairs × 8 KB = 1.9 MB is 4.3× a 128-row task's
  0.44 MB of weights and 0.07× the expert's 28.31 MB), so use the notes' 1.5× and make the ncu `lts__t_sectors`
  split the first step, as the list says.
- **I5.** Mechanism verified in source: `build_routing` runs in every CTA of every GEMM (`:1327`, `:1522`, `:3131`).
  But `NOTES.md:465` puts the **entire K1 ramp** — ids DRAM read + routing + first weight bytes — at **~2.5 µs**, so
  "1–2 µs per rebuild × 3" is at or above the whole budget; at bs1 there are only 2 routing kernels, not 3–5.
  Corrected: ≤2 µs at bs1 (+0.5–1.5 %), ≤0.3 % elsewhere. Keep the null-kernel measurement as the gate. (Its citation
  `NOTES.md:156-166` is wrong — that is the r20d lab text.)
- **I9.** `y` is fp32 `[bs·8, 4096]` (`:2351`) ✓, but only live rows are written, so at bs256 the write is ~6.3 MB and
  the combine's read ~6.3 MB → ≤3 µs, **+0.1 %**, not +1.3 %. Correct as a prerequisite for a FUSE-style combine,
  not as a lever. (Precision is fine: 2^-9 of a pre-norm fp32 row, and the norm is formed from the stored value either
  way.)
- **I8.** See (d). Also: "mkw's K1 is slower than the board's at every scored shape" ✓ — the r19a FULL deltas are
  +67…+222 µs at bs32/64/128 (`NOTES.md:271-280`; the list cites `:250-254`, the module description), and
  `NOTES.md:309` has W128 K-alone +59.5 µs at bs256. The premise is sound; only the instruction arithmetic and the
  register-pressure story need fixing.
- **I7 restated, using the probes.** At bs16 the compute side is 62.0 µs and the weight stream 61.8, so the diet alone
  buys ~nothing until the stream moves; at bs32 comp 84.4 > wonly 80.4, so a 24 % diet takes K1 from 96.3 to ~88
  (−8.6 %). The list's "K1 at 4.2 TB/s" (67.0 → 53.2 at bs16) needs the diet **and** the 4.2–4.4 stream, i.e. r20
  end-to-end. That is a legitimate target; it just is not an independent +9.2 %.

---

## Ranked shortlist (what I would actually spend on)

1. **r20 v3 H200 A/B — the only line that can reach 2.6** (I6 + I7 + I1-bs256 are all inside it). One lab run
   (r20d), already scheduled; the go/no-go is in `NOTES.md:144-148` (H8/H9/H10). Everything else in this list is
   ≤+2 %. Do not run I6 or I7 as separate tracks — they are stage 3 and a v3 patch.
2. **I1 (bs256 K1 dequant-once at 2 CTAs/SM)** — the best-supported *independent* item, +1.5–2.0 %, with a measured
   −30.7 µs at equal occupancy to aim at. H200 lab: K1-alone a2/a3/a4 × 1/2 CTA/SM at bs256/128. P1.
3. **I3 (x staged once per task at bs128/256)** — +2.5–4 % if the notes' 1.5× holds, and it is a pure measurement
   first (ncu `lts__t_sectors` split by source). P1 for the measurement, P2 for the code.
4. **I2 as FUSE only** — the code exists, the self-test exists, the bucket is one flag. +1.5 % ceiling. Run the queued
   retest, not a split-H rewrite. Add the **SGLang `FusedPostExpertNormWeightedSumTRTLLM` K3 A/B** from `NOTES.md:910`
   as the alternative arm of the same experiment (that is L1's only real content).
5. **bs16-K2 tail** (replaces I4) — 1.394 → 1.16 quantization, ~7 µs, +1.1 %, already diagnosed in `NOTES.md:467`.
6. **I5** — cheap to falsify with a null kernel at bs1/8; keep only if the rebuild is >1 µs.
7. **I9 / I10** — ride along; +0.1 % and +0.07 %.

## Dropped (and why)

- **I4** — source-verified wrong: bs1 already runs 32-row tiles (RBG = NW/KS = 1) and ~660 tasks at 2 CTAs/SM, so
  there is no 1.25-wave/62 % K1 tail to recover. The bs1 tail question belongs to K2 and hinges on its occupancy (see
  the end of (c)); the one *measured* tail is bs16-K2, item 5 above.
- **L2** (skip zero-scale k-groups) — provably zero payoff: `random_weights` clamps `sf` to ≥ 8.0, so no judge weight
  has a zero scale. Do not spend prepare code or a check on it.
- **L3** (FP8 bank) — +78 % bytes (1 B/param vs 0.5625) *and* 3.43 % output rel-L2 vs a 1.5 % budget *and* against the
  storage rule. Killed three ways; the list gives only the weakest one.
- **I11** — right conclusion (decode cost kills it), wrong numbers (11.1 % of the stream, 30-value alphabet, ~5.9 %
  theoretically recoverable). Nothing to run.
- **L4** (4 CTAs/SM, ≤56 KB, register ring) — the specific configuration was built and measured as `W4c` (4 warpgroups,
  256 rows/task, 96–128 regs) and `r1a4` (2 CTAs/SM, ≤32 tokens); `NOTES.md:568` (24 warps/SM loses everywhere) and
  `:1408` (16-warp CTAs +2…+21) close it. Note the useful asymmetry the list *should* keep: the 4.31–4.37 ldg roof
  **requires** 4 CTAs/SM (`NOTES.md:120`), so the ldg path cannot reach it at 1–3 CTAs/SM — the roof is only
  reachable through cp.async/TMA, which is r20's premise, not a bs≤32 idea.
- **L5** (persistent mega-kernel) — the citation is wrong: `C3 304f643c` is the **frozen board file at 1.574× with the
  mega path removed** (`NOTES.md:915`), not a mega-kernel experiment; the mega path is dead code (`NOTES.md:1242`,
  `moe_mega` at `cand_r19_fc.py:1504`). More importantly every shape already runs 3 kernels (6 at bs256, including
  the 1.9 µs split), and the last-arriver family is refuted (`NOTES.md:985-991`). Drop until the chain is
  launch-bound, which it is not at bs8–128.
- **L6** (cluster/DSMEM weight sharing) — correct: no duplicate tile reads below ~bs512. Agreed, drop.

## What I could not verify (so: not claimed either way)

- Any occupancy number: `_occ` is a runtime `max_blocks_per_sm` query (`:2264`). I used the table's `c=1/2/3` and
  `MINB`, and cross-checked bs16's 1,545 tasks / 5.85 per CTA against `NOTES.md:465`. If bs1 K1's real occupancy is 1
  rather than 2, its grid is 132 and 660 tasks = exactly 5.0 waves (no quantization at all) — which makes I4 *more*
  wrong, not less.
- The true split of the bs256 profile rows (the combine's 36 µs and the cold K1's 188.2 µs are both PDL-inflated; the
  profile's own sum/busy/wall triple does not close). Only a paired FUSE A/B settles it.
- Whether `humming-kernels` is in the judge image (`NOTES.md:910` says "may be installed"). `.venv-judge/` is a bare
  torch 2.11 + CUDA 13 env with no sglang/flashinfer, so it cannot answer it either.

## Housekeeping

- **Citation drift.** The list's NOTES line numbers are stale by ~20 lines for the Oct-24/25 entries (`:889` → 910,
  `:1102-1105` → 1123-1126, `:847-848` → 868-871) and correct for the Oct-27 ones (`:63-66`, `:132-133`, `:292`). NOTES
  is newest-first and has grown at the top since the list was written. Anyone re-using these citations must re-grep;
  three of the list's history claims (I5's, L5's, and I7's) fail on content, not just on line number.
- **§0's "bs1 and bs256 have no in-flight work at all"** should read "no *started* work": r20 stage 4 is exactly bs1 +
  bs256 cold side (`DESIGN_r20.md:170`).
- Everything else I spot-checked in the list is accurate and I could not break it: the profile table, the 2.326/1.774/
  1.520/1.889/2.093/2.084 ratios, the geomean, the 1.36× gap, `to_first`, `ROUTING_SHARE`, the mkw/hot-cold chain order
  (`:3469`, `:3690`), `KW_TABLE`, `mkw_split` 1.9 µs, `init_lut` (`:1265`), `rdy` reset (`:1607`), the SSQ epilogue
  (`:900-926`), the FUSE gate, and `_mkw_repack_one`'s zero-scale code zeroing (`:3382`).
