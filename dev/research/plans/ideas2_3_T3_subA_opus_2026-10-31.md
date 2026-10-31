# Ideas 2 and 3: blind plan, sub-agent A (Opus 5.5), 2026-10-31 07:55 UTC

Brief: `dev/research/plans/ideas2_3_T3_brief_2026-10-31.md`. Blindness: I did not open any other file in `dev/research/plans/`, nothing under `dev/research/mailbox/`, and no `GROKBOT_answer_2026-10-31*`. Disclosure: one recursive filename-only grep (pattern `moe_align`) ran over `dev/research/`. Its output was filtered to drop `plans/`, `mailbox/` and `GROKBOT_answer_2026-10-31*` before I saw it, so no blinded name or content reached me.

Labels:
- **M** = MEASURED: a file:line, a job id, or a run of mine described below.
- **C** = CLAIMED: an estimate, with its basis.
- **D** = DERIVED: computed from the source or from M numbers. Treat it as C until it is measured.

No git, okc, H200 or GPU job was used. One CPU-only check ran (§2.3).

## 0. Bottom line
1. **Idea 2, decode: the target exists, but it is small.**
   - All 132 MoE CTAs run the same `route()` table build. M: `route()` has md5 c35c9c39 in stack10, np2b and hard5, which are the bases of jobs 0252 and 0285.
   - It costs 1.8–2.8 µs in the layer (0252) and 2.3–3.8 µs standalone (0285).
   - Only the count, plan and positions sub-phases can be removed: 0.8–1.8 µs, M upper bound. The dependent L2 load stays in every design.
   - C: +0.26–0.47 % decode for the recommended variant, with a ceiling of +0.45–0.72 %. That is below the 1 % judge band, so only a lab A/B can see it.
2. **Recommended first design: join-free token bitmasks.**
   - The producer adds one fire-and-forget `red.global.or` per local route. The MoE derives counts, offsets, jobs, `ent` and `pos` from 32 masks.
   - M: in a CPU replica the tables are identical to `route()`'s on 3440 random routings (0 mismatches).
   - It avoids both failure modes measured on this layer:
     - a join on the router's tail (np2rr v1/v2a, `dev/kb/decode_layer.md:336-337`);
     - extra work in the MoE prologue (NP2G `:330`, route1 `problems/moe_w4a16/constant/HANDOFF.md:56`).
3. **The cheapest decisive test is a MoE-only oracle on matched routing** (§3). If a precomputed table saves less than 0.5 µs at every T, idea 2 closes for decode and no producer is built.
4. **Prefill and serving.**
   - Prefill: nothing left to do. The prefill board file (hard2b) already publishes counts and positions from its route kernel and the plan from `gather<PLAN>`.
   - Serving: our MoE port already removed stock's `moe_align`, which costs 5.0–5.6 µs/layer (M, rehearsal). Idea 2's serving value is the same per-layer MoE saving as in decode, × 62 layers.
5. **Idea 3.**
   - The decode tables are mostly range rules.
   - Exact-T singletons exist only at scored T: pooler cuBLASLt plans at {128, 256}, v18 qkv/unpooler at {128, 256}, and the attention `_TUNED7` entry for b32 q8 sliding.
   - The worst non-smooth point for serving buckets is the T 32→33 regime switch. M: +16.4 % span at q_len 1.
   - Effect on the decode score ≈ 0 by design. The value is review robustness and the serving buckets.

## 1. Idea 2 today: where routing is built and what it costs

### 1.1 Decode (stack10 = `problems/decode_layer/stack/stack10/cand_stack10.py`; MoE grid = 132 CTAs, `moegap/HANDOFF.md:12`)
| T (shape) | producer today (writes ids, lids, wts and x′) | MoE build | what every MoE CTA rebuilds after `griddepcontrol.wait` (:8596) | M cost of the rebuild |
|---|---|---|---|---|
| 1 (d1) | fused pooler + router `sk2<1,16,…>`: routing warps (A2 spread `np_s9_route` :10659-10688 → `np_rr_route_warp`, stores at :10645-10651); O1 + rw8 | TINY (≤ 4) | FAST1 warp: lids → touched mask → pre-issues 2 units (:8607-8700); per-token rstd from 128 pooler partials (:8763-8789); `route()` (:5885-6003): load eids, per-warp `match_any` counts, warp-0 scan, jobs, LPT order, `ent`/`pos` scatter, 4 `CTA_SYNC`s | 0252 (in layer): 2.1. 0285 (hard5, M=1): 2.56 = load 1.28 + count/plan 0.77 + positions 0.26; entry → first weight issue 0.77; first-weight wait 0.13 |
| 8 (v1) | same | TINY2 (5–8) | same | 0252: 2.3. 0285 M=8: 2.56 (1.28 / 0.77 / 0.26); issue 0.77; wait 0.00 |
| 16 (d16) | fused `sk2`, RR (no O1) | MID (9–16, SPLIT) | + FAST1 per-expert counts (`match_any` + shared-memory atomics, :8612-8626) | 0252: 2.8. 0285 M=16: 3.07 (1.79 / 0.77 / 0.26); issue 1.54; wait 0 |
| 32 (d32) | pooler `sk2` + router `sk2` (FP32 logits) → `_route_split` (Triton, grid T, :14120-14160); 3.86 / 3.95 µs exclusive (M, FT-1 `kernels_n.csv`) | WGS (M < 64) | `route()` + `jrow` scan + `wgs_gather` (xA) + `wgs_ranges` (:8822-8845); no early weight issue | 0252: 1.8, plus gather + ranges 2.3 / 2.1. 0285 M=32: 2.30 (1.28 / 0.51 / 0.26); issue 4.61; wait 2.30 |
| 128 (v16) | cuBLAS(Lt) pooler / router → `_route` (Triton; 5.15 µs, job 0646, `decode_layer.md:399`) | WGS BIG | same as T=32 | 0252: 2.2, plus 3.3 / 3.5. 0285 M=128: 2.56 (1.28 / 0.77 / 0.51); issue 6.14; wait 2.05 |
| 256 (v32) | same (`_route` 6.38 µs, 0646) | WGS BIG | same | 0252: 2.8, plus 4.6 / 4.5. 0285 M=256: 3.84 (1.79 / 1.02 / 0.77); issue 8.70; wait 1.79 |

Sources:
- 0252: `problems/decode_layer/rebase/ROOFLINE_np2b.md:128-141`.
- 0285: `problems/moe_w4a16/constant/HANDOFF.md:22-31`. Its stamps add their own overhead (`:18`), so its sub-phases are upper bounds.

For context, the MoE node itself (M):
- stack10 (FT-1): T1 22.1, T8 56.0, T16 78.3, T32 90.7 (sliding) / 88.1 (full) µs.
- np2c at T128 / T256 (job 0406, `moegap/HANDOFF.md:46-55`): 148.4 / 146.1 and 192.5 / 183.2 µs (sliding / full).
- The MoE's own PDL wait is 2.27 µs at d1s and 2.37 µs at v1s (M, `windowB_results_2026-10-31/final/decode_stack10_agent.md`, "PDL wait" rows).

### 1.2 Roofline of the routing build (per MoE CTA)
| quantity | value | label |
|---|---|---|
| bytes read | E = 8T lids: 32 B at T1, 8 KB at T256; × 132 CTAs ≤ 1.1 MB of L2 reads, ≪ 0.1 µs of L2 bandwidth | D (source :5885-5920) |
| floor | one dependent L2 round trip after the wait, plus one barrier. Every design has to read some table. The 0285 "eid/load" sub-phase (1.28–1.79 µs, including stamp overhead) bounds it from above | M bound |
| achieved | 2.30–3.84 µs (0285); 1.8–2.8 µs (0252) | M |
| removable | count + plan + positions: 1.02 / 1.02 / 1.02 / 0.77 / 1.28 / 1.79 µs at T 1/8/16/32/128/256 | M (0285; upper bound) |
| on the critical path? | T ≤ 16: FAST1 pre-issues only 2 units; first-weight wait ≈ 0, so the consumers wait on `route()`, and the WS helper issues unit 3 onward only after `WS_JOIN` (:8101). T ≥ 32 (WGS): nothing issues early; entry → first weight 4.6–8.7 µs is fully exposed | M (0285) + source |

### 1.3 Prefill
- **Board file:** `problems/prefill_layer/rebase/cand_vj_hard2b.py`. The window-B final tables name its candidate "hard2b (board)". The brief names r10_f5, which is not the board.
  - `moe_route_kernel` (:3069) writes ids, weights, lids, per-route `pos` (atomics) and per-expert `cnt`.
  - `moe_gather_kernel<PLAN>` (:2907, launched at :729-736) scans the 32 counts, writes the tile plan for the expert kernel, and scatters the normalized x rows into tile layout.
  - `moe_fused_persistent` reads `tiles` / `ntiles` (`k_moe_fused` :572, `make_args` :742, `FusedArgs` :2206). **Idea 2 is already the prefill design.**
  - M (window-B `prefill_numeric.csv`):
    - route kernel: 5.4–5.5 µs at T=753 b1 (0.66–1.10 % of the shape); 15.0–19.5 µs at T=16384 (0.10–0.21 %); 0 exclusive at T=3012;
    - gather: 8.3–8.5 µs (753), 24.9–25.0 µs (3012), 118–132 µs (16384).
  - Nothing structural is left to move, and the prefill judge band is 3 %. **Verdict: no prefill work.**
- **r10_f5:**
  - `_routing_kernel` already publishes the per-expert histogram `cnt` (:449-486, atomic_add at :486).
  - Then `_hsplit`, `_hcnt`, `_qalign` / `_qscatter` and the cold K1/K2 `build_routing` per CTA follow (:993-1026, :4085-4140, :2172, :2300).
  - That per-CTA rebuild only covers cold experts on at most 32·thr compacted rows, against shapes of hundreds of µs. C: noise.

### 1.4 Serving (SGLang)
- **Stock.** `fused_marlin_moe.py:273-279` calls `moe_align_single_token` at M = 1, otherwise `moe_align_block_size` (+ `count_and_sort` above the small-batch path).
  - M (rehearsal `h200/results/serving_rehearsal/shard62/summary_shard62.json`, D6 stock profiles, µs per step / 62 layers): c1 5.33 µs/layer; c16 3.17 + 1.79 = 4.96; c32 3.57 + 2.00 = 5.57.
  - Caveat: the rehearsal routes top-8 of 32 local experts, about 8× EP8's local routes (`dev/kb/serving.md:153-154`). So these numbers overstate EP8.
- **Ours.** `layers/moe/muse_spark_fast_moe.py` (vjeux c1b) has no align kernel and the same in-CTA `route()`.
  - Idea 2's value there = the per-layer MoE saving of §3 × 62 layers.
  - The producer would be SGLang's routing op on the side stream (`models/muse_spark.py:861-873`). It is 100 % overlapped at c1 and exposed at c ≥ 16 (`dev/kb/serving.md:162, :166`).

## 2. Idea 2 design options

### 2.1 Who publishes, what, and who consumes
| option | publisher | published | consumer change | join | node / edge | precedent and risk | verdict |
|---|---|---|---|---|---|---|---|
| **A, masks** | the existing producer lanes: routing warps (T ≤ 16, next to the stores at :10645-10651); `_route_split` / `_route` programs (T ≥ 17) | `tmask[32][⌈T/32⌉]` u32 (128 B at T ≤ 32, 1 KB at T 256) via `red.global.or`, fire-and-forget; ids / lids / wts unchanged | `route()` → load masks → popc / scan / jobs / LPT; `ent` per job and `pos` per token decoded lazily from the masks plus the token's 8 lids; FAST1 takes touched experts and counts from the masks | none | none | mask zeroing has to happen in the same call, before the producer (§2.2) | **build first** |
| B, last router CTA | the CTA that takes the last atomic ticket | full plan: cnt, off, jobs, forder, ent, pos (+ WGS jrow / ranges) | `route()` → one coalesced copy | yes, on the router's tail | none | np2rr v1: every finalizer waited ~1 µs for the atomic's return; tail work is critical path (`decode_layer.md:336-337`) | only if the oracle minus A ≥ 1 µs |
| C, 1-CTA plan kernel (prefill's `moe_plan_kernel`) | new node | full plan | as B | own node | +1 node | no-op graph node 0.476 µs (M `tt_noop`) + router → MoE gap 0.43–0.45 µs (M, 0646) | only if the oracle minus A ≥ 1.5 µs |
| D, MoE CTA 0 builds, the rest wait | MoE CTA 0 | full plan | others poll a flag | in the MoE | none | one cross-CTA handoff ≈ 0.77 µs (M budget, `decode_layer.md:402`) ≈ the work it saves | no |
| E, WGS T ≥ 32: router writes plan + permuted x (xA) | cooperative CUDA `_route` with one grid barrier | plan + xA rows | skips `route()` + `wgs_gather` + ranges (2.1–4.6 µs, M 0252) | grid barrier ~1–1.5 µs (C, `decode_layer.md:316` note) | none | wgspre (WGS weights pre-issued during the gather) was a REAL LOSS, 1.0064 / 1.0033 (`constant/HANDOFF.md:57, :92`), mechanism unknown | only after oracle-x (M3) ≥ 2 µs and an explanation of wgspre's loss |

**What is new against closed rows:**
- NP2G (`:330`) and the L2 fold (`:399`) moved top-8 *into* the MoE prologue. A moves table work *out of* it.
- np2rr v1/v2a joined on the router's tail. A has no join.
- route1 restructured the same per-CTA build (REAL LOSS 1.0056, later a hang). A deletes the counting and positions passes.

### 2.2 PDL and ordering
- **Today:** the MoE waits at entry (:8596), and all its reads come after. The MoE is PDL-launched only at T ≤ 32 (`PDL_MAX_T` :303, `_pdl` :306) and is stream-ordered at T 128 / 256.
- **Option A adds no wait and no node.** The reds are writes of the router grid, so they are visible once the MoE's wait returns.
  - C: router +x ≤ 0.2 µs (1–8 reds per token, issued together with the lids / wts stores); MoE wait change z ≈ 0.
  - Risk: the reds lengthen the router grid's drain. The ledger in §3.3 measures x.
- **Zeroing:** in the same call, by a kernel that precedes the producer in the PDL chain, after that kernel's own wait:
  - `_boundary1` when O1 is off, on the FA3-fallback path, or at T ≥ 9;
  - the o-projection `sk2` epilogue when O1 is on (T ≤ 8).
  - Never "the MoE zeroes for the next call": a path that writes masks without consuming them (Marlin fallback, cold-prepare `no RR`, D-WINDOWC-S10) would corrupt the next call.
- **The consumer mode is a host-side flag per call,** taken from the path decision (shape and prepare state). It is never a branch on device data. T > 256 (the 384-token chunk loop) keeps `route()`.
- **Gate additions:**
  - a stale-mask sequence: alternate T values and fallback paths, compare against the reference;
  - the cold-prepare path (RR off → `_route_split` must produce the masks, or that call uses `route()`).

### 2.3 Determinism
- **`route()`'s order is canonical.** Within each expert, entries come in ascending i = 8t + s: warp chunks in order, then lane rank; count pass :5923-5928, per-warp offsets :5943, scatter :5987-5998. Each (t, e) pair appears at most once (top-8 ids are distinct), so ascending i is the same as ascending t, which is the masks' bit order.
- **M (my CPU replica, run inline, no file written, CPU only under `ulimit`):**
  - 3440 cases: T 1–32 and 40–256, NW 8 / 16, routings uniform / skewed / none-local / all-local;
  - 0 mismatches in (counts, offsets, `ent`, `pos`) between `route()`'s algorithm and the mask build.
  - Setup note: a first attempt under `dev/gpurun OKC_NOLOCK=1 OKC_MEM=2G` was SIGKILLed (exit 137, cause unknown). I reran directly with `ulimit -v 1.5 GB`.
- **So A leaves the jobs and the reduction orders unchanged, and ids and weights too.** C: outputs bitwise equal to the base on matched inputs; §3 tests it.
- Today's run-to-run variation is untouched: float atomics, `decode_layer.md:406`.
- B, C and E must use the same bitmask-rank order. Atomic-arrival order (prefill's `pos`) would end the bit-identity argument.

## 3. Causal falsifier for idea 2

### 3.1 Harness and arms
New lab folder `problems/decode_layer/rtab/`, forked from `moegap/matched_lab.py`. That script captures the exact xm / lids / wts at the MoE call and was validated by 0401 / 0406, where outputs were bitwise equal.
- Retarget it from np2c to the decode base file (Q1).
- Add T 1 / 8 / 16 and the serving T 24 / 40 / 64.
- Use ≥ 3 routing seeds of our own per T.

| arm | build | what changes |
|---|---|---|
| M0 / M0′ | base / renamed copy | A/A |
| M1, oracle | `-DOKC_RTAB=2` | `route()` → a coalesced load of the full precomputed table. A 1-CTA copy kernel writes the table in the graph just before the MoE (L2-resident, like a producer's output; excluded from the MoE time). This is the upper bound for every producer design |
| M2, masks | `-DOKC_RTAB=1` | `route()` derives the tables from the masks (written the same way) |
| M3, oracle-x (WGS only) | M1 + precomputed xA | the gather is skipped too: the ceiling of option E |

Metrics:
- the MoE node median over ≥ 7 cold-L2 profiles per arm (the 0406 protocol);
- per-CTA `%globaltimer` stamps at 4 points (after the wait, after `route`, first weight issue, last exit) in a `-DOKC_DEBUG=1` twin, counted only if the stamp A/A is ≤ 1 % of the node (FT-1 rule 8);
- a bitwise output compare against M0.

Derived quantities: y_max = M0 − M1, y_A = M0 − M2, y_x = M0 − M3.

### 3.2 In-layer stage (only if K1 passes)
- **Arms:** L0 = base file; L1 = L0 + the producer reds + zeroing + the `RTAB=1` consumer; A/A = a renamed copy of L0.
- **Statistics:** abstat v2.1, 6 blocks × 12 scored shapes, plus T 24 / 40 / 64 as non-gating rows.
- **Gate:** the existing decode gate, both soaks, the stale-mask sequence, and synccheck + memcheck on `sk2` + `moe_fused` (`decode_layer.md:339` precedent).

### 3.3 Time-moved ledger (one row per T; nsys rule A exclusive times + the stamped twin)
| router kernel Δ (+x) | gap router → MoE Δ | MoE PDL wait Δ (+z) | MoE `route` phase Δ | MoE entry → first weight issue Δ | MoE node Δ (−y) | span Δ | where the time went |
|---|---|---|---|---|---|---|---|

### 3.4 Expected result and kill rules
**Expected, per T** (C; basis: 0285 sub-phases minus a residual popc / scan / lazy decode of 0.2–0.4 µs; x ≤ 0.2 µs; z ≈ 0):

| T | 1 | 8 | 16 | 32 | 128 | 256 |
|---|---|---|---|---|---|---|
| y_max, µs | 0.6–1.0 | 0.6–1.0 | 0.6–1.0 | 0.5–0.8 | 0.9–1.3 | 1.3–1.8 |
| net for A, µs | 0.3–0.6 | 0.3–0.6 | 0.3–0.6 | 0.4–0.6 | 0.6–1.0 | 0.8–1.4 |

**Kill rules:**
- **K1:** y_max < 0.5 µs at every T. → Idea 2 is closed for decode, MEASURED (an upper bound for every design).
- **K2:** y_A < 0.3 µs wherever y_max ≥ 0.5. → Only B or C remain. They need y_max − 0.9 µs ≥ 0.5 µs.
- **K3:** in layer, any REAL LOSS, or no REAL WIN at any shape, or the ledger shows x + z ≥ 0.8 · y (the time only moved). → Stop and report where it went.
- **K4:** any bitwise mismatch of M1 / M2 against M0 on matched inputs. → Stop and debug, no timing.

### 3.5 Local (RTX 5070 Ti, sm_120) vs H200 (sm_90a)
- **Local, via `dev/gpurun`, one job at a time, ≤ 3 compiles:**
  - sm_90a builds of M1 / M2 / M3 with `dev/tools/nvcc13`, plus `dev/tools/preflight.py`: registers, spills, instruction counts, fence counts, WAR analyzer 0 unprotected;
  - bitwise M1 / M2 against M0 for TINY / TINY2 / MID on sm_120, ≥ 1000 random routings per T in 1..16. These builds use `mma.sync`, and `_ma_ext` builds sm_120.
- **Does not transfer:** every timing (different SM count, memory system and clocks), PDL and cooperative behavior at 132 SMs, and the whole WGS build. WGS uses wgmma (HGMMA), which is sm_90a only, so locally it is compile-only.
- **H200, later (not bookable now):**
  - H1: the §3.1 arms, ~25 min;
  - H2: the §3.2 A/B + nsys + stamped twin + gate / soaks / sanitizers, ~45 min.

## 4. Idea 3 today: the tables and what each serving bucket hits

### 4.1 Tables in stack10 (keys, exact or range)
| mechanism | key | file:line | kind |
|---|---|---|---|
| `TUNED_T` + `_bucket` | T → next tuned T in {1, 2, 4, 8, 16, 32, 64, 128, 256} | :13541-13549 | range |
| `NP_MM_PICK` (frozen vjeux judge tuner, check 51158996) incl. `PIN_PICK` | (bucket T, layer) | :317-333 | range via bucket |
| `NP_BFP_CHOICE` + `bfp__nearby_choice` | (layer, m ∈ {1, 8, 16, 32}); nearby: 1 / 2–8 / 9–16 / 17–32 / 33–128 / 129–256 | :338, :13290-13303 | range |
| `BFP_MAX_T` 32, `PDL_MAX_T` 32, RR T ≤ 16, O1 T ≤ 8 | T | :13552, :303, :15325-15340, :15190 | range |
| MoE builds: TINY ≤ 4, TINY2 ≤ 8, MID ≤ 16, WGS ≥ 17; BIG ≥ 64 | M | :9212-9221, :9292-9311, :5526 | range |
| v18 glue | qkv: m = 128 (qb_kernel), 256 (pinned cuBLASLt); unpooler: m ∈ {128, 256} (pinned); o: olayer for 65–224 (per-8 table, :15803-15805) and rl_early at m = 256; anything else → SGLang GEMM | :16758-16775 | **exact** at 128 / 256 |
| `GLD_LT_PR` pinned FP32-out pooler plans | T ∈ {128, 256} | :16692, :13629 | **exact** |
| `_plan7` attention plan | formula in (B, pairs, L, window, page-table width) | :5322-5400 | formula |
| `_TUNED7` | (32, 8, sliding, 1): n_splits 4; (1, 1, full, 1) | :5301-5310 | **exact** |
| prepare tuners | `NP_TUNE = False`; prepare runs self-checks only (`_np_moe_check` T list, :14984+) | :322 | — |

### 4.2 Serving buckets T = 8·bs in stack10 (D from the code above; attention with sms = 132)
| bs | T | dense projections | router / routing | MoE | PDL | attention q8 sliding: splits → CTAs (full: B1 252, B ≥ 2 flat 264) | status |
|---|---|---|---|---|---|---|---|
| 1 | 8 | bfp `sk2` | fused + RR + O1 | TINY2 | on | 33 → 33 | hit (scored v1) |
| 2 | 16 | bfp | fused + RR | MID | on | 33 → 66 | hit at T (tuned T16) |
| 3, 4 | 24, 32 | bfp (bucket 32) | separate pooler / router + `_route_split` | WGS | on | 33 → 99 / 132 | range / hit (T32) |
| 5–7 | 40–56 | cuBLAS (bucket 64) | `_route` | WGS | **off** | 33 → 165–231 | **regime step**: PDL off, bfp off. M (np2w, q_len 1): T32 → 33 sliding 153.97 → 179.15 µs (+16.4 %), full +9.7 %, launch / PDL residual +17.1 / +17.7 µs; still ≥ 1.519× SGLang (`nearby/HANDOFF.md:20-35, :41-50`) |
| 8 | 64 | cuBLAS | `_route` | WGS BIG | off | 33 → 264 | hit (vjeux-tuned T64) |
| 10–14 | 80–112 | qkv / unpooler SGLang GEMM, o olayer, pooler `torch.mm` | `_route` | WGS BIG | off | 26 / 22 / 18 → 260 / 264 / 252 | range; no pinned plans |
| 16 | 128 | qkv qb_kernel, unpooler + pooler pinned, o olayer | `_route` | WGS BIG | off | **8 → 128** (reqs ≥ 16 branch) | hit (scored v16) |
| 18–22 | 144–176 | as 10–14 | `_route` | WGS BIG | off | 7 / 6 / 6 → 126 / 120 / 132 | range |
| 24–28 | 192–224 | as 10–14 | `_route` | WGS BIG | off | **11 / 10 / 9 → 264 / 260 / 252** (reqs ≥ 24: 2 per SM) | range; the plan swings between 1 and 2 CTAs per SM |
| 30 | 240 | o also falls back to SGLang GEMM (olayer stops at 224) | `_route` | WGS BIG | off | 8 → 240 | range; C: an o step |
| 32 | 256 | pinned qkv / unpooler / pooler, o rl_early | `_route` | WGS BIG | off | **4 → 128 (`_TUNED7`)** | hit (scored v32); singleton |

Gains that exist only at the pinned T (M):
- pooler in chain: 26.9 → 24.5 µs at T128 and 33.5 → 29.9 µs at T256 (G-6, `decode_layer.md` gemm_largeT rows);
- v18 component ratios: qkv@128 0.82, o 0.88–0.92, unpooler 0.94 (D-VJ-V18).
- The T values in between run without them (C: 1–4 µs per layer slower than an extended plan would be).

Other code bases:
- **Attention board** (`cand_r12_frozen_c.py:3348-3369`): exact `_TABLE` for b ∈ {1, 16, 32} × q ∈ {1, 8}, guarded to 0.8–1.25 × the tuned span (:3405-3417). Outside it, range rules (:3443-3487): sliding verify at 16 ≤ B ≤ 40 → WV9 with 128 // B splits; full verify → WV9 by batch range; otherwise SL / FA3.
  - D: full layers with context > 103,750 lose the table entry.
- **MoE board r19_fc:** `_bucket` = nearest in log space over (1, 4, 8, 16, 32, 128, 256, …) (:2061-2072, :3510-3511). D: T 24–64 → 32 (64 is a tie and goes to 32), 72–181 → 128, 182–256 → 256.
- **Serving MoE port:** TINY2 ≤ 8, MID ≤ 16, BIG ≥ 64 (`muse_spark_fast_moe.py:4056-4065`, :396). It records an overfit: MID_MAX_M 15 won on one fixed seed (0514 0.9878) and lost on the judge seeds (0549, bs16 1.065, 8 of 8 blocks) (:4065).

## 5. Idea 3 robustness criteria ("spirit-safe")
- **R1. Keys:** only capture-time ints: T, B, L, window > 0, page-table width.
  - Never seeds or input values.
  - Never `router_load` / `router_distinct`.
  - Never the routing that `dev/research/timing_table` implies.
- **R2. Generation:**
  - Sweep synthetic routings from our own generator: the published Student-t popularity (`problems/moe_w4a16/reference.py:28`), plus uniform and heavy single-expert variants.
  - Do not use the reference's router-seed target search. Never read the seeds in the profile JSONs.
  - Use ≥ 8 routings per T and pick the config with the lowest median time, subject to max regret ≤ 3 % on every routing.
  - The MID_MAX_M overfit above is why one seed is never enough.
- **R3. Rule first, scored T last:**
  - Choose the rule for all T on the grid; the scored T get whatever the rule gives.
  - No singleton entry. Ranges are piecewise constant over ≥ 16 T, except at hardware or build boundaries (MMA tiles, build caps).
  - The current singletons (`GLD_LT_PR`, v18 m ∈ {128, 256}, `_TUNED7` (32, 8, s)) must either be extended to a validated range or dropped.
- **R4. Nearby gate, on the T-sweep of §6 H3** (sliding and full, ≥ 5 routings per T). Pass if all of the following hold:
  - (a) ≥ 1.3× SGLang at every T (the gate already agreed in `decode_layer.md:389`);
  - (b) no step in our time between adjacent T larger than max(3 %, SGLang's own step + 1.5 pt);
  - (c) each entry keeps ≥ 50 % of its scored-T gain at T ± 8 and T ± 16.
- **R5. No cliff, shown by measurement:**
  - the sweep plus an nsys span split at every regime boundary (8 → 9, 16 → 17, 32 → 33 / 40, 64 → 72, 128 ± 8, 224 → 240, 248 → 256);
  - every step attributed per kernel.
- **R6.** Every entry records its sweep job and the number of routings in a code comment.

## 6. Steps, files, effort, order (cheapest decisive first)
| # | what | files | where | effort (C) | gate to the next step |
|---|---|---|---|---|---|
| 1 | CPU replica: mask tables equal `route()`'s | inline, no file | CPU | done | M: 0 / 3440 mismatches |
| 2 | `RTAB=1/2` + M3 in a lab copy of `MOE_CUDA_SRC`; generator + variants | new `problems/decode_layer/rtab/{make_rtab.py, v_rtab_m{1,2,3}.py, v_aa.py, matched_rtab.py, PREREG.md, HANDOFF.md}` | local sm_90a compile + preflight (≤ 3 compiles) | 0.5–1 day | preflight PASS, 0 spills, fences unchanged |
| 3 | bitwise M1 / M2 vs M0, TINY / TINY2 / MID | `rtab/local_bitid.py` | local GPU via `dev/gpurun` (1 job) | 2–3 h | K4 clean |
| 4 | **H1** MoE oracle arms | `rtab/matched_rtab.py`, `rtab/h1_jobs.sh` | H200 ~25 min | — | K1 / K2 |
| 5 | producer: reds in routing warps / `_route_split` / `_route`, zeroing in `_boundary1` / o-`sk2`, consumer flag | `rtab/make_rtab_layer.py` → `rtab/cand_rtab_l1.py` (+ A/A copy) | local compile + preflight vs base | 0.5 day | only kernels touched: router, zeroing site, MoE prologue |
| 6 | **H2** in-layer A/B + ledger + gate | `rtab/h2_jobs.sh` | H200 ~45 min | — | K3; a REAL WIN goes to Yannic |
| 7 | idea 3 path map: T 1..256 through the selection functions; list exact-T entries and regime switches | `idea3/pathmap.py` (imports the base file, no GPU) | CPU | 1–2 h | the table in §4.2, automated |
| 8 | **H3** T-sweep vs SGLang: T = 8..256 step 8, q8 (B = T/8) and q1 (B = T, T ≤ 64), sliding + full, 5 routings each; nsys at the R5 boundaries | `idea3/sweep.py`, `idea3/h3_jobs.sh` | H200 ~60 min | 0.5 day prep | R4 / R5 decide what changes, if anything |
| 9 | range entries E1–E3 (below), all by rule (R3) | `idea3/make_ranges.py` | local preflight + gate | 0.5 day | — |
| 10 | **H4**: 12 scored shapes must be NOISE or WIN, and the sweep subset must lose its steps | `idea3/h4_jobs.sh` | H200 ~40 min | — | Yannic |

Candidate range entries for step 9 (each only if H3 shows the step):
- **E1:** extend PDL and the small-T paths (bfp kernels, `_route_split`) from T ≤ 32 to T ≤ 64, i.e. serving bs 5–8.
- **E2:** turn the `GLD_LT_PR` and v18 m ∈ {128, 256} plans into ranges. The cuBLASLt plans are re-validated per T at prepare (shape only), and o's `rl_early` is extended down to T 225–256.
- **E3:** replace `_TUNED7` (32, 8, s) by one smooth rule for q8 sliding at reqs ≥ 16 (1 or 2 CTAs per SM, whichever H3 favours over all T ≥ 16), or drop it.

## 7. Legality (quotes; `problems/decode_layer/TASK.md`; the same lines are in `problems/prefill_layer/TASK.md:86-87` and root `TASK.md:97-101`)
| rule (verbatim) | idea 2 | idea 3 |
|---|---|---|
| "no host syncs (…), and no allocating or branching on input values. Branching on shapes and `config` is fine." (:100) | masks are written and read on the device; buffer size fixed by T at capture; the consumer mode is a host flag per call taken from shape and prepare state. OK | keys are shape / config ints only. OK |
| "Every call gets new inputs; don't cache anything derived from `data`." (:101) | masks are zeroed and rebuilt in every call, in the same call (§2.2); nothing carries over. OK. Risk: zeroing for the next call (rejected) | entries are picked offline from synthetic sweeps, not from `data`. OK |
| "Weights. … don't store them at a different precision" (:102); "Activations. BF16 wherever SGLang's kernel keeps BF16" (:103) | integer tables only; x′ stays BF16. OK | unchanged precision. OK |
| routing slack (:83-88) | ids and weights bit-identical (§2.3). OK | n/a |
| "Final review reruns … nearby ones … much slower on the nearby shapes gets a closer look" (`AGENTS.md:34`) | T > 256 / fallback paths keep `route()` | the reason for R3–R5 |
| "game the judge or workload … cache or replay outputs" (`AGENTS.md:28`) | none | singleton entries tuned on scored T are legal but the weakest spot under review; R3 removes them |

## 8. Expected gain (CLAIMED) and stop rules
Score sensitivity:
- D from the judge profile `stack10/profiles/cand_stack10.b51f1ab584ea41e1.json`: our time = SGLang median / speedup; %/µs = 100·w / (6·L_load), with L_load from `problems/decode_layer/TASK.md:37-52`.
- Per T (both layers of a load): T1 0.232, T8 0.154, T16 0.109, T32 0.085, T128 0.061, T256 0.045. 1 µs on all 12 shapes = +0.686 %.

| item | µs per shape (C) | decode score (C) | basis |
|---|---|---|---|
| idea 2, option A | 0.3–0.6 at T ≤ 16; 0.4–1.4 at T ≥ 32 | **+0.26–0.47 %** | 0285 sub-phases, §3.4 |
| idea 2, ceiling (free producer) | y_max of §3.4 | +0.45–0.72 % | the same |
| idea 2, serving (ours) | the same per layer × 62 | c1 ≈ 19–37 µs per step; c16 / c32 ≈ 37–87 µs per step (≈ 0.15–0.3 % of a step, step size from `dev/kb/serving.md:166`) | C |
| idea 3, kernel boards | ≈ 0 at scored shapes (−0.6 µs at most at v32s if `_TUNED7` goes = −0.02 %) | 0 to −0.05 % | `_TUNED7` comment 16.10 → 15.50 µs |
| idea 3, serving bs 5–8 regime (E1) | unknown | n/a (serving) | M step +17 µs residual at T33, q1 |

Stop rules:
- **Idea 2:**
  - K1–K4 (§3.4).
  - Effort stop: if `RTAB` changes fence counts or adds spills in WGS, keep it to the small builds (T ≤ 16).
  - Under the "architecture over sub-% squeezing" rule, idea 2 should not get a dedicated window: H1 rides along in another one.
- **Idea 3:** if H3 shows every T ≥ 1.3× SGLang and no step beyond R4(b), close it for the boards as "already robust" and keep only the serving-port items.

## 9. Open questions (Yannic / KernelLab)
1. **Base file.** stack10 (not submitted; d32 sliding REAL LOSS +0.354 %, `decode_layer.md:408`) or v2bw4 (board)? The working agreement wants A/Bs against the board file.
2. **H200 time.** Is idea 2 worth an H1 rider (~25 min) at a CLAIMED +0.26–0.47 %? I recommend yes for H1 only, with H2 only if K1 passes.
3. **Idea 3 target.** Is it the boards' nearby robustness (stack10 tables) or the serving-port code (c1b MoE thresholds, WV9 attention `_TABLE`)? They are different files.
4. **The T 33–64 regime (serving bs 5–8).** Is extending PDL / bfp an idea-3 "entry" or a separate idea? It is the only MEASURED step.
5. **KernelLab:** what caused wgspre's REAL LOSS? Option E depends on it.
6. **Prefill:** agree that idea 2 is closed there because the board file hard2b already publishes counts and the plan? The brief's r10_f5 is not the board.
7. **Scope:** should the per-token pre-expert rstd (every MoE CTA sums 128 pooler partials per token, :8763-8789) also be published? It is the same "rebuild in every CTA" pattern, but it needs a join.
