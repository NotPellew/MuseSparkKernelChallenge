# Efficiency review: `cand_vj_np2b.py` (md5 `37a338910e963c3c0c5640f288f0051c`)

Reviewer: DeepSeek V4.1 Flash, efficiency only. Read-only: no `okc`, no dev-box job, no file touched.

Evidence read: `cand_vj_np2b.py` (dispatch 12701–12790, `_after_attention` 14292–14395, v18 section 14397–15584),
`rebase/NOTES_np1b_np2.md`, `rebase/lab/AB_RESULTS.md`, `rebase/NOTES.md` "Extras" / "Hardening audit",
`rebase/lab/results/verdict_np2b.json`, judge profiles `cand_vj_np2b.11b90b2da50a42df.txt` (12 shapes + 12 kernel
profiles) and the np1/np1b/np2 profiles it is compared against, `dev/kb/decode_layer.md`,
`dev/kb/infra.md` §"A/B protocol" + §1 noise thresholds, `dev/research/REVIEW_decode_np1_efficiency_grok_2026-10-28.md`.

Labels: **[m]** measured (job id given), **[d]** derived by arithmetic from measured numbers, **[e]** estimate.

---

## 0. Bottom line

1. **Q1: no measured v18 gain is left on the table at the scored shapes.** All six scored (layer, m) at T = 128 / 256
   already take a v18 route (qb_kernel, ol_projection, rl_early_projection, two pinned cuBLASLt tiles). The trim is
   faithful (trace 0187, bitwise 0213, SASS 0214/0230), so np2b runs exactly what v18 ran. The `m` in 65..256 that still
   fall back to SGLang's GEMM (qkv 65–127 / 129–255, unpooler 65–127 / 129–255, o 225–255) are **unscored** and, being
   SGLang's own call, cannot make a nearby shape *worse* than the baseline — which is exactly what the nearby-shape
   review looks for.
2. The one v18-side candidate that is genuinely unmeasured is **qb_kernel config 2 (TM = 256) at m = 256** instead of the
   pinned cuBLASLt tile. It is free to try (already compiled, packed weights already exist) but the prior is *against*
   it: v18's author had the kernel, the config and the route table and did not route 256. Ceiling +0.19% geomean.
3. **Q2: two of the earlier review's six items are already banked by np2b** (the T128 unpooler transpose, rank 1
   there, is now v18's pinned NN plan; v18 itself, rank 3, is in the file). The three that remain are worth ≤ 0.1%
   in total, and one of them — the K2 fence tail-skip — **cannot be adopted at all** under the A/A rule (its ceiling is
   below the noise band), so it should be dropped rather than scheduled.
4. **Q3: yes, 97.3 s is robust** — 3.1× headroom on that node, and v18 now costs 17.3 s instead of np2's 65.4 s, so the
   150 s admission gate has 70 s of slack. Two caveats, both fixable in a few lines: the gate is not scaled by how slow
   the node already is (so a 2× node silently loses the +1.3% v18 win), and np2b still inherits np1b's one real
   >300 s hazard (abandoned `join` leaves nvcc running into the timed region).
5. The score is not in the v18 section any more. At T = 128 / 256 the MoE is 40–64% of the shape and the four
   projections 18–28%; at decode the MoE is 26–51% and the three-to-five sk2 launches 18–49% (attention is 39–51% of
   the two decode-*full* shapes). A 1 µs cut is worth 0.11% at decode-1 and 0.017% at verify-32 full, so **the highest-value
   next work is MoE and the decode chain, not projections** (out of scope for this review).

---

## 1. Q1 — does np2b leave measured v18 gains on the table?

### 1.1 Coverage at the scored token counts (T = q_len × batch; scored T are 1, 8, 16, 32, 128, 256)

v18 is called for every T in 65..256 (`NP2_V18_T`, line 12706). What that resolves to at the two scored m, from the code
(`_np2b_v18_kernel_fn`, 15563–15581) and the profile:

| layer | m = 128 | µs | m = 256 | µs | alt at 128 / 256 |
|---|---|---|---|---|---|
| qkv | `qb_kernel<64,36,128,3,8,539,5>` | 13.6 | pinned cuBLASLt TN (`(256,'qkv_gate')`) | 20.4 | qb config 2 unmeasured |
| o | `ol_projection<128,128,4,3,1,1,1>` | 7.1 | `rl_early_projection<256,64,5,7,1,1,1>` | 8.8 | — |
| unpooler | pinned cuBLASLt NN (`(128,'unpooler')`) | 20.9 | pinned cuBLASLt NN (`(256,'unpooler')`) | 26.5 | — |

All six are custom or pinned tiles, none is SGLang's fallback. The trace (job 0187) and the bitwise equivalence
(0213, 576/576) say the trim did not change one kernel choice, so **there is no v18 route that v18 used and np2b skips**.

### 1.2 The three specific hypotheses in the brief

**(a) "the v18 qkv kernel at T 256".** v18 has no qkv route at 256 — `tt_v14_qkv_ENABLED_ROUTES = {128: 0}` (line
15508) is v18's own table, and 256 goes to the pinned cuBLASLt tile, which job 0035 measured as *better* than
`torch.mm` / `F.linear` / SGLang's dispatch ("plus a different tile for qkv@256", NOTES.md:357). What *is* unmeasured is
qb's third config, `(64,36,256,3,4,219,5)` = NR 64, G 36, **TM 256**, S 3, ST 4, PIPE 219, RED 5: a 256-row M tile whose
smem works out to 208,976 B (under the 227 KB limit) [d], i.e. exactly the shape you want at m = 256 (one y-block, so
the weight matrix is read once; config 0 at m = 256 would be two y-blocks = 2× weight traffic [d]).
Cheap to test: `tt_v14_qkv_prepare_qbig_candidates` already builds all three configs and packs for both `(G, kt)` pairs,
so the route costs **0 s of prepare and 0 extra bytes**; the glue can set `s18['v14_qkv']['routes'][256] = 2` without
editing v18's kept text, and the prepare self-check (m 65, 100, 128, 129, 200, 256) then covers its numerics at 256 for
free.
Expected: qb@128 is 13.6 µs for 37.7 MB and 4.9 GFLOP; at 256 the bytes are the same and the FLOPs double, so ~15–20 µs
is the plausible band vs 20.4 today → **−0…4.5 µs on both verify-32 shapes = +0…0.19% geomean [e]**. Prior: against
(Nathen had the kernel and the config and did not route it). Needs memcheck + synccheck at m = 256 before adoption —
the sanitizer driver (0120–0122) only ran qb at m = 128.

**(b) "o at T 128".** Already `ol_projection` (7.1 µs), and it is the right kernel for its m: `rl_early_projection` is
compiled with an M tile of 256 and hard-declines any m ≠ 256 (`run_v10_tune`, 15190), and at m = 128 its half-empty tile
would cost ~8.8 µs for half the tokens, i.e. worse than ol [d]. The reverse swap is also worse (ol at 256 extrapolates to
~12 µs vs rl's 8.8 [e]). So the pair is correctly assigned and there is nothing here. Note `run_olayer` caps at
`65 <= m <= 224` (line 14659) although `OLAYER_NEARBY_CONFIGS` builds BN up to 248: m 225–255 therefore take SGLang's
GEMM. That is **unscored and safe** (see 0.1) — do not widen it.

**(c) "v18 at T 33–64".** Zero score: no scored or timed load is in that band. The only shapes there are two *correctness*
tests, T = 33 (`batch 33, ctx 20000, full, spread mixed`) and T = 40 (`batch 5, ctx 5000, sliding q_len 8, spread
mixed`), both `spread mixed` — the precise case where v18's BF16-rounded projections move near-tie routing. And the
trimmed v18 has no route below 65 anyway (its T ≤ 32 modules were removed). So extending the band would buy nothing and
put two passing tests at risk. **Do not.**

### 1.3 What the port already banked

The earlier review put v18's in-layer value at +0.4% geomean [e]; the measured block A/B is **0.9924 [0.9913, 0.9934],
A/A ±0.22%** (jobs 0164–0175) with the four verify shapes at −1.7…−3.1% after the per-shape A/A. So the port delivered
~2× the earlier estimate, and the judge samples agree in direction (np1b 2.0721 → np2b 2.0987 [+1.3%, one sample]).
There is no "predicted but missing" piece.

### 1.4 What is actually left at T ≥ 128, and what it is worth

Profile 11b90b2d, sliding T = 128 (255.0 µs scored): moe 171.0 (64%), pr **26.3**, un **20.9**, qkv **13.6**, attn 12.0,
o 7.1, boundary1 5.6, boundary2 5.6, route 4.7. Sliding T = 256 (321.4): moe 192.1 (60%), pr **33.3**, un **26.5**,
qkv **20.4**, attn 15.0, boundary1 9.4, o 8.8, boundary2 7.7, route 6.0. Full T = 256 (491.4): moe 195.8, attn 186.6,
pr 33.2, un 25.4, qkv 19.9, boundary1 9.3, o 9.1, boundary2 7.8, route 5.5. [m]

Effective read rate on the weight stream (bytes / kernel time) [d]:

| call | bytes | 128 | 256 |
|---|---|---|---|
| qkv | 37.7 MB | 2.77 TB/s | **1.85 TB/s** |
| o | 16.8 MB | 2.36 TB/s | 1.91 TB/s |
| unpooler | 67.1 MB | 3.21 TB/s | 2.53 TB/s |
| pooler+router (fp32 out) | 75.5 MB | 2.87 TB/s | **2.27 TB/s** |

The best in-class rate anywhere in this set is 3.21 TB/s (un@128), against the KB's 3.9–4.2 TB/s marginal streaming rate
for isolated projection kernels. At T = 256 the same four calls run 24–50% slower per byte than at T = 128 (qkv 50%,
pr 27%, un 27%, o 24%) — a 21.1 µs shortfall on the 321 µs shape, +0.90% geomean if it were recovered [d]. **But every one of these calls is already the winner of the
alternatives that have been measured** (NN transposes: nn_probe 0045, 1.05 / 0.99 / 1.12 at 256 → all rejected; v18's
pooler kernel: 22.6 vs 26.3 but needs a separate router, net ≈ 0; bf16_proj routes above T = 32: −10 µs at 256, per
`BFP_MAX_T`'s comment; v18's own cuBLASLt configs are the output of *its* search on this GPU), so the remaining gap needs
a **new** GEMM tile, not a call-site swap. That is the only ≥ +0.3% item left at these shapes and it is a kernel project.

---

## 2. Q2 — the earlier efficiency review's open items, status

| # there | item | status in np2b | my verdict |
|---|---|---|---|
| 1 | T128 unpooler via a transposed BF16 copy (cuBLAS NN) | **DONE** — v18's `(128,'unpooler')` is a pinned cuBLASLt NN plan on a prepare-time transposed pack (`tt_lt__lt_plan`, layout ≥ 2) | banked |
| 2 | prepare: kill nvcc on a timed-out join, admit from observed build time, one 290 s failsafe | **open** (`th.join(timeout=...)` 13801, non-daemon threads, nothing kills the children; `_np_warm` 14159 still has no deadline) | do it with any prepare edit — see §3 |
| 3 | v18 qkv/o at 128/256 | **DONE** (np2/np2b), +0.69% lab | banked |
| 4 | one H200 A/B: frozen vs K1 reverted | open | **skip.** Expected 0: coop 0037 = 1.0008, live tuner 0038 = 1.0004, and 0060's 0.35% unablated residual is not attributable to K1 [m] |
| 5 | K2 fence tail-skip (fence only when that slot will be refilled) | open: sites now at 6208, 6555, 7227, 7271, 7342, 7373 (MoE), 8508 (WGS), 10434, 10515, 10552, 10586 (sk2), 1167 (attention paging) | **drop, do not schedule** — see below |
| 6 | PDL on the Triton glue only, at T > 32 | open (`PDL_MAX_T = 32`, line 294; `_pdl()` gates `_boundary1`, `_boundary2`, `_route`) | only with a free slot; ceiling ~+0.1%, can lose |

**Why the K2 tail-skip should be dropped rather than scheduled.** Its ceiling is +0.03–0.06% geomean [m 0036: the *whole*
fence bill is 0.26%]. Under `dev/kb/infra.md` §A/B a change is adopted only as a REAL WIN whose 95% CI is below 1 *and*
larger than the A/A band, and np2b's A/A band is ±0.19% (verdict_np2b.json) — so the effect is **unadoptable on
evidence by construction**: it can only ship as an untested rider on some other change. Its failure mode is exactly the
one this round exists to close (a wrong refill predicate re-opens the consumer-WAR bug, which shows up only under graph
replay; guild t/42 in `infra.md` §6). Negative expected value.

**Why PDL at T > 32 is small.** The Triton kernels already do the right thing — `_boundary1` computes `_gate_ab`, loads
`STREAM` and `G` (~40 KB) *before* `gdc_wait()` and calls `gdc_launch_dependents()` first (13174–13184) — but their
producers are cuBLAS (pr, o) and v18's LT kernels (un), none of which trigger, so the only overlap is the tail-flush of
the launch (~0.5–1 µs per kernel, 3 kernels per shape). Ceiling ≈ +0.1% geomean on the four T ≥ 128 shapes; vjeux
measured −1% for all-on PDL at T = 256. One lab A/B if a slot is otherwise idle, nothing more.

---

## 3. Q3 — is prepare at 97.3 s robust?

Budget on the scored judge run `11b90b2d` [m]: `[np1b] prepare 79.6 s` + attention self-test and guards ≈ 0.5 s +
`[np2] v18 prepare 17.3 s` (includes v18's own FP64 checks and a second `_np_warm`) = 97.2 s. Headroom to 300 s = 202.7 s
= **3.1×** that node. The same file's np1b part ran 93.9 s on the `d0f244ec` node, so node-to-node spread is ~15%.

Scenarios:

| node | np1b part | v18 gate (150 s) | total | outcome |
|---|---|---|---|---|
| observed | 80 s | admitted, 17.3 s | 97 s | full score [m] |
| 1.5× | 120 s | admitted, ~26 s | ~147 s | full score |
| 2× | 160 s | **skipped** | ~161 s | correct, −1.3% (np1b behaviour) |
| 3.3× (dev-box cold) | 264 s | skipped; bf16_proj also skipped (t > NP_BFP_S = 200) | ~270 s | correct, fallback score |

So the gate fails **safe**: whenever the node is slow the expensive optional part drops out, and the total stays inside
300 s. Two things I would still change, both small and score-neutral on a healthy node:

1. **Scale the gate instead of a flat 150 s.** v18 now costs 17 s, not the 66 s the comment (12707) was written for, so
   150 s throws the win away on a 1.9–2.5× node for no safety gain. Replace with
   `est = 17 * max(1.0, elapsed / 95); if elapsed + 1.35 * est > 290: skip`. That admits v18 up to ~234 s elapsed
   (~2.9× the observed node) and skips it by itself beyond that.
2. **The inherited >300 s / timed-region hazard is still open** (see §2 item 2). If the np1b build `join` times out at
   `NP_BUILD_S = 190`, the five non-daemon nvcc threads keep running; `_bfp_prepare` is then skipped (t > 200) and
   prepare returns at ~200 s, so the *timed replays* run with up to five nvcc processes stealing CPU — a silent score
   loss, not just a wall-clock one. `_np_warm` (14159) also has no deadline. Killing the children on a timed-out join is
   ~10 lines and fixes both.

Two properties worth recording, both correct-by-construction rather than risky:

- **cuBLASLt version pin.** `tt_lt__LT_H200_VERSION = 130101` (14952) means the three pinned tiles are used only on
  that library version; on another image the plans are not restored, `tt_lt_run_cublaslt` returns `None` and those three
  (layer, m) fall back to **SGLang's own GEMM** — the layer stays correct and the self-check still passes. Graceful, but
  it does mean 3 of the 6 v18 route uses are version-locked.
- **Any v18 failure is contained**: load / build / per-layer check exceptions all end in `st["v18"] = None` or a layer
  missing from `v18_ok`, i.e. np1b behaviour (14497–14530). The SGLang import is inside the try and is only needed on the
  unscored m and in the self-check.

Prepare is *untimed*, so prepare-time reductions are worth 0 score — do not spend effort making it faster (e.g. running
v18's build concurrently with np1b's), only safer.

---

## 4. Score arithmetic (what a µs is worth)

The judge's score is the geomean over 12 equally weighted loads; my arithmetic on the profile reproduces 2.1017 against
the reported 2.0987 (0.1% apart), so these marginal values are good to ~1% [d]:

| shape | yours (µs) | 1 µs = | | shape | yours (µs) | 1 µs = |
|---|---|---|---|---|---|---|
| decode 1 sliding | 76.0 | 0.110% | | verify 1 sliding | 112.1 | 0.074% |
| decode 1 full | 82.0 | 0.102% | | verify 1 full | 119.7 | 0.070% |
| decode 16 sliding | 132.4 | 0.063% | | verify 16 sliding | 255.0 | 0.033% |
| decode 16 full | 215.7 | 0.039% | | verify 16 full | 336.9 | 0.025% |
| decode 32 sliding | 155.6 | 0.054% | | verify 32 sliding | 321.4 | 0.026% |
| decode 32 full | 297.4 | 0.028% | | verify 32 full | 491.4 | 0.017% |

Consequences: the whole qb@256 experiment is worth at most +0.19%; +0.5% geomean needs ~5 µs on *each* of the four
T ≥ 128 shapes or ~0.8 µs on all twelve; and a 1 µs cut at decode-1 sliding is worth six times a 1 µs cut at verify-32
full. With a ±1.5% CI and a ~2.10 top-50 line, **a 0.1% improvement is not a position** — the only entries that change
the outcome are ≥ +0.5%, i.e. MoE (40–64% of the T ≥ 128 shapes, 26–51% of decode) or a new projection tile.

---

## 5. Ranked table

| # | proposal | expected gain | risk | effort |
|---|---|---|---|---|
| 1 | **qb config 2 at qkv m = 256** — glue-only route override (`routes[256] = 2`, no edit to v18's kept text, no extra prepare/bytes); probe config 0 / 1 / 2 at m = 256 with `query=2` (regs/spills) first; memcheck + synccheck at 256; adopt on a REAL WIN | **+0…0.19%** (−0…4.5 µs on the two verify-32 shapes); prior against | **Low**: same sanitized kernel, self-check covers m = 256, applies at exactly m = 256 so no nearby shape moves | Tiny (1 line + one dev-box probe + one shared-lane sanitizer job) |
| 2 | **Prepare hardening**: kill nvcc children on a timed-out join; scale the v18 gate by observed build time (`elapsed + 1.35·est ≤ 290`); one 290 s failsafe; deadline on `_np_warm` | **0 score**; removes the only path that benchmarks with nvcc alive (silent score loss) and preserves +1.3% on a 2× node | **Low**; forced-fallback path already gates 47/47 (job 0068) | Small (~10–15 lines) |
| 3 | **New/retuned projection tile for T = 256** (qkv 1.85 TB/s, pooler+router 2.27 TB/s vs 3.21 TB/s reached at T = 128) — re-run v18's cuBLASLt search for `(256,'qkv_gate')` / `(128|256,'unpooler')` with the ext's own search first (cheap), then a custom kernel only if the search is flat | **+0.1…0.4%** if a tile exists; up to **+0.9%** if all four reach the T = 128 rate (21 µs) [d] | **Medium**: cuBLAS accumulation order changes (self-check + gate cover it); a custom kernel is a real project | Medium (search driver) → large (kernel) |
| 4 | **PDL on the three Triton glue kernels for 32 < T ≤ 256** (`_boundary1`, `_boundary2`, `_route`); MoE, attention, sk2 stay off | **+0…0.1%**, can lose | **Medium** (vjeux: all-on PDL −1% at T = 256) | Small + one lab A/B (6 blocks + A/A) |
| 5 | **K2 fence tail-skip** | +0.03…0.06%, **below the A/A band → not adoptable** | **Medium-high** (wrong predicate = the exact replay race this round closed) | Medium, ten sites |
| 6 | **v18 extended to T 33–64** | **0** (no timed shape there; only tests T = 33 / 40, both `spread mixed`) | **Medium** (BF16 rounding perturbs near-tie routing in two passing tests) | Large (re-add the removed small-m modules) |
| 7 | **MoE / T = 256-full attention** (out of this review's scope) | **+0.9%** for a 5% MoE cut on all four verify shapes, +0.13% at decode-1 | High | Large, other lanes |

Ranking rule: expected geomean ÷ (risk × effort), with adoption gated by the A/B protocol. Nothing here is a
"must ship" on its own; #1 and #2 are the only ones I would spend a slot on today, and #2 is insurance rather than score.

---

## 6. Do not do

- Do not widen `run_olayer` to m 225–255, and do not route unscored m to v18 at all: zero score, nonzero risk.
- Do not use NN transposes for qkv / o / pooler at the scored sizes (nn_probe 0045: 1.05, 1.00, 1.12 at 256).
- Do not split the fused pooler+router to reuse v18's pooler kernel (22.6 + router ≈ 26.8 vs 26.3 at T = 128).
- Do not put qb config 0 at m = 256 (two y-blocks = 2× weight traffic) — only config 2 is a candidate.
- Do not re-compress the v18 section, and do not re-enable v18 below T = 65.
- Do not remove the steady-state K2 fences, drop the cooperative attribute, or touch the frozen picks; 0.26% / 0 / 0.
- Do not raise the failsafe above 290 s, and do not optimise prepare for speed — it is untimed.

## 7. Evidence quality

Measured on the H200/judge: every kernel time and shape time quoted (profile `11b90b2d`), the A/B verdicts
(0164–0175, 0218–0229), the sanitizer and soak results, the route trace (0187), the equivalence work (0213/0214/0230).
Derived: effective TB/s, per-µs score values, the "config 0 at 256 reads the weights twice" and ol/rl swap arguments,
the 12-load geomean check. Estimated (marked [e]): qb@256's time band, the projection headroom, PDL's ceiling.
Not verified here: any new measurement — this review ran nothing on the dev box.
