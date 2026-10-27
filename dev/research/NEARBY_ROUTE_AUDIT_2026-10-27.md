NEARBY-ROUTE AUDIT — five dispatch boundaries, 2026-10-27

Read-only audit of the five candidate files that sit on (or next to) the board.
No GPU, no `okc`, no ssh was used: every claim below is either a line reference in
the candidate file, a line in a saved judge profile (`problems/*/profiles/*.txt|.log`),
or a line in a saved replica/lab log (`h200/results/...`).

Question asked of every file: **which branch will the judge take for a shape that is
near a scored shape but not on it, and has that branch ever been run?**

---

## 0. What "nearby" can even mean

`reference.py`'s `generate_input` in each problem is the judge's own generator, so its
signature bounds what a re-run can produce.

| problem | `generate_input` knobs | what the scored run fixes |
|---|---|---|
| bf16 (`TASK.md` + `reference.py`) | `m`, `layer`, `dist` (`normal`/`outliers`) | m ∈ {1,8,16,32,128,256} × 5 layers; tests add m 7/33/130/5/9/512/1000 |
| attention | `batch`, `ctx`, `heads` (`tp8`/`dp`), `layer`, `q_len` (default 1; 8 = verify), `spread`, `dist`, `page`, `kv_scale` | 12 shapes: batch {1,16,32} × q_len {1,8} × layer {sliding,full}, ctx 80000, page 1 |
| moe | `bs`, `sharding`, `dist` | bs {1,8,16,32,128,256}; tests add 4,33,257,128-skewed,1 |
| decode | `batch`, `ctx`, `layer`, `q_len`, `spread`, `dist`, `page`, `kv_scale` | T = batch·q_len ∈ {1,8,16,32,128,256} |
| prefill | `batch`, `ctx`, `layer`, `q_len` (1..16384), `spread`, `dist`, `page`, `kv_scale` | T = batch·q_len ∈ {753, 3012, 16384}; tests add T=300,600,1506,4096 |

Two consequences that matter for the ranking:

* `q_len` is a free knob for attention/decode/prefill, so a "nearby" re-run can
  trivially produce q_len ∈ {2,3,4,5,6,7} (verify blocks of a different draft length)
  and, for prefill, q_len ≤ 8 — the region where reference.py has a *different spec*
  (`SLICED_MAX_TOKENS = 8`, `reference.py:58,468,684`).
* `dist` is a free knob for all five, and it is the one axis a shape-only guard
  cannot see (rule: "no branching on input values").

---

## 1. bf16 — `dev/r12/cand_r12_a.py`  (verdict: no holes)

Effective `kernel_fn` is the last rebind (`cand_r12_a.py:4585`):

```
router and m==0                -> F.linear(x.float(), router)      # baseline call
layer=="router" or _r11_ours(layer,m) -> _kernel_fn_r10 (bucket tables 230-287/4202-4230/4545-4604)
otherwise                      -> F.linear(x, state[layer][:cfg["n"]])   # bit-identical to baseline.py
```

`_r11_ours` (`:4576`) = `m in SCORED_M` plus `R11_OURS` (`:4565`):

| layer | ours (in addition to every scored m) | falls through to `F.linear` |
|---|---|---|
| o | 48–64 | 33–47, 65–127, >256 |
| pooler | 1–64 | 65–127 |
| qkv_gate | 1–16 | 17–31, 33–127 |
| router | 1–256 (always) | — |
| unpooler | 1–32, 64 | 33–63, 65–255 |

| route | self-test | timed | just outside |
|---|---|---|---|
| bucket table (r10) | r11 lab A/B-timed **every** m 1..64 and every 4th m 68..256 per layer | scored m × 5 layers | — |
| r12 delta `R12_LT` pooler m=128/256 (`:4601`) | `_lt_err` gate + `_lt_apply` landing check (`:4617`) | lab paired 10.6% / 14.7% | exact-m only (`_lt_gemm` requires `x.shape[0]==M`), else previous frozen algo |
| everything else | n/a — it is `F.linear`, i.e. SGLang's exact call | — | — |

`R12_LIB` and `R12_QK` are empty, so there is no second new route to audit.
Judge evidence: `dev/research/deepseek_presubmit_bf16_r12a.md` (CLEAN, check
`a2299f3c4d3b4a3f`, 1.39417×). Judge tests m 512 (qkv_gate) and m 1000 (unpooler)
both land on the baseline `F.linear`, so they cannot regress.

**Only note:** the gap bands are a *missed gain*, not a risk — m 40 for `o`, m 100
for `pooler`, m 24 for `qkv_gate` etc. run at SGLang speed. Router is the one layer
with no fall-through, so a router shape at m > 256 runs the bucket-256 config; that
config is A/B-timed only up to m=256.

---

## 2. Attention — `problems/attention_decode/cand_r12_frozen_c.py`  (row: `cand_r12_frozen_b.py`)

Dispatch: `kernel_fn` (`:3490`) → `_choice` (`:3419`) → `_choice0` (`:3443`) with
fallback chain `_choice` (sl-usable → wv9-usable → wv8-usable → wv-usable).

**Boundary 1 — the frozen table** (`_TABLE`, final state after all `_TABLE.update`
calls at `:3354-3373`; key = `(window>0, batch, q_len, hq, hkv, page)`), gated by
`_table_choice` (`:3409`) on `span/_TUNED_SPAN ∈ [0.8, 1.25]`,
`_TUNED_SPAN = {sliding: 2048, full: 83000}`:

| key | route | notes |
|---|---|---|
| full 1/1 | sl n2 c132 push+pipe+sw (`[table] fB1L1:sl/n2/c132/p/q/w`) | r12 |
| full 1/8 | wv9 s132 bn64 st6 ovl | |
| full 16/1, 32/1 | c1 c5120 st3 g32 | |
| full 16/8, 32/8 | wv9 s132 bn128 st4 ovl + merge_t / merge_tu | |
| sliding 1/1 | sl n16 push+unr | r12 |
| sliding 1/8 | **wv** (`_run_wv`) s33 d/f — not wv9 | oldest route in the table |
| sliding 16/1 | sl n6 push+sw | |
| sliding 16/8 | wv9 s8 bn64 ovl + merge_t | |
| sliding 32/1 | sl n7 push+sw | |
| sliding 32/8 | wv9 s4 bn64 ovl + merge_t | |

Because `span = min(max_tok, window)` for sliding layers, the span test is
`2048/2048 = 1.0` for **every ctx ≥ 2048**. The sliding entries are therefore *not*
context-bound: b1/b16/b32 sliding routes apply at ctx 2 k…∞. For full layers the guard
is a hard window `ctx ∈ [66 400, 103 750]` (`0.8·83 000`, `1.25·83 000`).

**Boundary 2 — heuristics outside the table** (`_choice0:3443`), in evaluation order:

| condition | route |
|---|---|
| sliding, q_len>1, 16 ≤ batch ≤ 40 | wv9 `(128//batch,(64,6,2,1,0),'t')` |
| sliding, `_sl_ok`, batch ≤ `_SL_MAXB` (decode ∞, verify 40) | sl `_heuristic_sl` |
| full, q_len>1 | b==1 wv9 `(132,(64,6,2,1,0))`; 2–4 wv9 static; 5–32 wv9 TU; 33–64 wv9 `132//b` + merge_t; else None |
| q_len>1 and FA3 | h128 (full, batch≥8) else hyb |
| `_C1_TRUST`, `_c1_ok` | c1 `_heuristic_c1` |
| fallback | k1 `_heuristic` |

**Self-test coverage: none.** `_init` (`:7700`) only *builds* modules; there is no
`_rel`/reference check anywhere in the file (grep for "self-test" → 0 hits), and
`TUNE = False`, `TUNE_SL = False` (`:57-58`) so `_SL_TRUST` / `_C1_TRUST` can never be
cleared. Every route is trusted by construction plus lab A/B. The only runtime gates
are geometry predicates: `_sl_ok`, `_sl_usable` (smem/cluster schedulable),
`_wv9_ok` (bounds + `_cid9` in the built config set), `_wv8`/`_wv_ok`, `_c1_ok`,
`_h128_ok`.

**Timed.** Scored: 12 shapes, ctx 80000, page 1, 2.157× overall
(`profiles/cand_r12_frozen_c.bd62bb2dc1af4b97.txt`); weakest scored 1.825× (full b1
decode). Nearby (`h200/.../rental_mirror/20261027_083818/logs/attention.nx.nearby.board.log`,
12+8 shapes): ctx 100 k/120 k/200 k, batch 2/3/4/8/24/40/48, q_len 4/8, page 16/64,
`heads dp`, kv_scale 1/64. geomean 2.169×, **min 1.144×**.

**Behavior just outside / flagged**

* **ctx > ~103 750 on a full layer drops off the frozen route.** b1 full decode:
  ctx 100 k → 2.072× (span 1.205, inside), ctx 120 k → **1.509×** (span 1.446,
  outside → heuristic wv9 `(132,(64,6,2,1,0))` = 27.4 µs vs 18.4 µs at 100 k). A 26%
  absolute regression on the shape, on a boundary only 24 k past the scored 80 k.
* **sliding verify batch 41+ is the weakest route in the whole repo.** b48 ctx50000
  q_len 8 → **1.144×** (43.2 µs vs SGLang 49.6 µs). At b>40 the WV9 16–40 branch and
  `_SL_MAXB[verify]=40` both fail, so the shape lands on c1/hyb/h128. b40 → 2.262×,
  b48 → 1.144×: a cliff at exactly 40/41.
* q_len 2–7 for sliding is untimed (only 4 and 8 appear in logs); the WV9 `(64,6,2,1,0)`
  family is used for both.
* page ≠ 1 has no table entry (key includes page_size), so page 16/64 always goes
  through the heuristics — measured 1.648–3.709×, no cliff.
* `heads dp` (hq=128,hkv=16) excludes sl/wv9/wv8/c1 by their own predicates and lands
  on k1/hyb: 1.768× / 2.114×.

---

## 3. MoE — `problems/moe_w4a16/r20/cand_r20_fa.py`  (row: `cand_r19_fc.py`)

Dispatch is two nested layers.

**Bucket selector** `_bucket` (`:3511`) = nearest in log space over
`BUCKETS = (1,4,8,16,32,128,256,512,1024)` with tie → smaller. Exact bands
(computed, tie at 64 → 32 and at 181 → 128):

| band | bucket | route |
|---|---|---|
| 1–4 | 1 | board `_fused(_pick)` |
| 5–11 | 4 | board |
| 12–22 | 8 | board |
| 23–45 | 16 | board |
| 46–64 | 32 | board |
| **65–181** | **128** | **`WS_TABLE[128]` = one fused `wsk` K1+K2 (`("F",(4,1,4,4,32,1,0,2))`)** |
| 182–362 | 256 | `WS_TABLE[256]` = fused wsk |
| 363–724 | 512 | r19 `kw` |
| 725–1024 | 1024 | r19 `kw` |
| 1025–`kw_mx` | KW_BIG(2048) | r19 one-pass `mkw` |
| > `kw_mx` | chunks of 1024 | r19 |

Note 64 → bucket 32 (log tie), so the 128 bucket starts at **65**, not 64 and not 91.

**Dispatch guard** (`:5055-5060`):

```
if ent is not None and x.shape[0] <= state["ws_mx"].get(b, 0):   # shape-only guards
    return _ws_fused(...)
return _run_chunk_r19(...)
```

One-sided. `_wsk_prepare` self-tests `sizes = {lo, b, hi}` with
`lo = max(1, int(b/1.42)+1)` → **bucket 128 tests 91, 128, 180**; bucket 256 tests
181, 256, 361 (`:4988-4993`). Timed in the r20 FA lab (`:5068-5074`): bucket 128 at
**96, 128, 181**; bucket 256 at **192, 256, 300, 361**.

⇒ **bs 65–90 dispatch to the wsk kernel with no self-test and no timing.** That is
hole H1 below. r19 does not have it (`cand_r19_fc.py` has no `wsk` at all: grep
"wsk" → 0) — the band is new in r20.

**Status: already caught inside the repo.** `NOTES.md:3-4` states the same thing
("WS_MINBS = {128: 91}. Bucket 128 owns bs 65-181 … so bs 65-90 keep r19_fc's path")
and `r20/cand_r20_fb.py` carries the fix: `WS_MINBS = {128: 91}` (`:5121`), the
self-test floor `lo = max(…, WS_MINBS.get(b,1))` (`:5017`), and a two-sided dispatch
`WS_MINBS.get(b,0) <= x.shape[0] <= ws_mx[b]` (`:5088`), with
`r20/rev/t_fb.py` proving "bs 65-90 skip wsk, 91+ use it". So for this file the audit
question is only: *is the row / frozen file fb and not fa?* FA is the one with the hole.

fb also adds a cooperative fused launch whose refusal path is **eager-only** (a refusal
inside a capture invalidates the capture, `NOTES.md:14-18`); safety under capture rests
on `_wsk_grid = num_sms * ws_occ[vi][bs]` (`:4853`) never exceeding the cooperative
limit at any bs. That holds by construction because the grid *is* the occupancy table,
and the fallback `.get(bs, 1)` shrinks it. Residual risk: a bs that was never
self-tested now depends on the occupancy table alone.

**Why r19's own one-sided guard is safe:** r19's kw buckets are 256/512/1024/KW_BIG
(`cand_r19_fc.py:3690`) whose real band starts are 182/363/725/1025; `lo = b/1.42`
gives 181/361/722/1025, which is *below* each band start. The formula is only wrong
when a bucket's neighbour below is 4× smaller — which is exactly bucket 128.

**Other routes / evidence**

| route | self-test | timed |
|---|---|---|
| board `_fused` (bs ≤ 64) | bs 1,5,8,16,40,128(skew),257,489,1001 | scored 1/8/16/32, nearby 2/3/12/24/40/64 — 1.54–2.62× |
| r19 `kw` 256..2048 | per-bucket `lo/mid/hi` + graph replay | nearby 192/300/362/384/489/512/700/724/1024/1100 |
| r20 `wsk` | 91/128/180 and 181/256/361 | 96/128/181, 192/256/300/361 |

Worst observed nearby: **bs 1100 = 1.004×** (the r18_fb chunked fallback; r20's KW_BIG
one-pass was measured −32%/−40% in the lab at 1100/1536 but is not what the replica log
above ran). Second worst: **bs 256 `dist=skewed` = 1.019×** vs 2.344× at bs 256 default
— a *routing-distribution* cliff that no shape guard can see (H8).

Judge: `r20/profiles/cand_r20_fa.e197b55008564161.txt` = 2.0025×, 5/5, buckets
`[128, 256]` prepared (`[wsk] prepare 44.5s ... worst rel err 5.09e-04`).

---

## 4. Decode — `problems/decode_layer/cand_o11a_cz_frozen.py`

`kernel_fn` → `_plan_for(state, T)` (`:12272`):

```
_bucket(T) = first b in (1,8,16,32,64,128,256) with T <= b, else None
plans.get(b) or plans[256]
```

So T=33–64 → plan 64, T=65–128 → plan 128, T=129–256 → plan 256, **T>256 → plan 256**.

| route | guard | self-test | timed |
|---|---|---|---|
| per-bucket GEMM plans (`qkv/o/pooler/unpooler/router`) | `_skinny_ok` (divisibility + ws/counter budget), `_lt_gemm` (**exact M**, `:12147`), `_cz_shape_ok` (row cap + n/k divisibility + prepared exc entry, `:14108`) | none per-plan; the guards are exact or bounds | T=1,8,16,32,64,128,256 scored; nearby T=2,7,24,33,40,64,96,160 |
| a9 attention (`a9_s`/`a9_f`) | **exact** `(batch,q_len) == SWEEP_SHAPES[bucket]` + page 1 + span ∈ [0.8,1.25] (`_a9_choice:9877`) | lab | scored shapes only |
| `mkw` hybrid (`_ms_moe_dispatch:4465`) | `state["kw_min"].get(b,0) <= bs <= kw_mx[b]`, `_MKW_MINBS={256:182,128:65}`, `_MKW_MAXBS={256:256,128:128}` (`:4417`) | bs = lo, mid, hi **and** runnability at every bs 1..256 via occupancy (`:4540`) | per-bucket lab A/B |
| ms fused experts | `_ms_ms_bucket` (log-nearest, tie→smaller) | `_ms_df_check`: bs = {b, 3b/4} for b ∈ {4,8,32,128,256}, eager + replay ([ms] dfl check line) | all scored |

Notes:
* This file already does what MoE r20 needs: `kw_min` is a **two-sided** guard and the
  self-test floor equals the guard floor (65 for bucket 128). Cite it as the precedent
  for H1's fix.
* `MOM_MAX_T = 32` and `ALIGN_MAX_T = 8` are shape switches (moments / fused
  routing+align) — T=33/64 nearby covers the 32/33 edge.
* T > 256 → plan 256 is untimed above 256 (H7).

Judge: 1.83292×, 13/13 (`dev/research/deepseek_presubmit_decode_o11a.md`); nearby
geomean 1.804×, min **1.383×** at batch 33 (T=33, sliding) and 1.445× at b40.

---

## 5. Prefill — `problems/prefill_layer/r10/cand_r10_f5.py`

`kernel_fn` (`:5413`) → `_plan_for` (`:4432`) with
`T_BUCKETS = (753, 3012, 16384)`, `_t_bucket` = log-nearest, tie → earlier:

| T range | bucket | route |
|---|---|---|
| **1–1506** | 753 | `("moe",753) = hf/128/(128,256,2,0,1)/(128,192,2,0)/b256/512/132`, `("ck",753)=('w',2,3,1048576)` = all local routes via ckw |
| 1507–7025 | 3012 | `hf` + cold experts ≤ 512 routes via ckw, else dequant+quack |
| 7026+ | 16384 | `hf/128/(128,256,2,0)/(128,256,1,0)/b1024` |

Plus one non-bucket shape branch in `_layer` (`:4395`):

```
if T <= SLICED_MAX_TOKENS (=8):  f[:, :1024] = F.linear(moe, unpooler[:1024]); rest 0
else:                            f = F.linear(moe, unpooler)
```

which matches the spec exactly (`reference.py:58,468,684`).

| route | validation | timed |
|---|---|---|
| `moe` hf (+ckw cold) | `[validate] moe T753 / T3012 / T16384` — 3 buckets only, 7 routings each + graph replay vs eager + `ids_equal` | T=753, 3012, 16384 scored |
| `ck` ckw cold path | `[ck] self-test` / `[ckw] self-test`; `ckw_good` gate, `_ck_choice` falls back to `ck_nw` then `fx` | same |
| `attn` (`fa3`/`fa3c`) | `_tune_attn` over `ATTN_CASES` (8 cases, ctx 0/32768/65536/80000) — **skipped when prepare budget runs out; no fallback check** | matched to scored ctx |
| `router` two/cat | misc tune | bucket Ts |
| unpooler slice (T ≤ 8) | **never run by the judge** (min test T=200, min timed T=753); verified locally at T=1/8 (NOTES:307, it was a real bug before r4) | none |

**Behavior just outside / flagged**

* The T-bucket is very coarse at the bottom: bucket 753 owns T=1…1506. Every tuned
  config is validated *at 753 only*, yet the judge's own tests run T=300, 600 and
  1506 through it, and the nearby log shows the cost: T=257 → **1.218×**, T=1506 (b2
  × 753) → **1.259×**, versus 1.46×/1.55× at T=753. That is a ~15–20% relative
  regression band that sits *inside the tested set*.
* `_attn_key` derives ctx from `page_table.shape[1]*page_size − q_len`, so for page 64
  it over-reads ctx by 63 (harmless: nearest-bucket of 32 k/64 k/80 k).
* Fallbacks are safe: missing `tuned` entry → `_default_moe`; `marlin` available →
  SGLang's own kernel; `attn[0]=="torch"` if FA3 is missing.
* Judge: `profiles/cand_r10_f5.b3a3a19af0664650.txt` = 1.4946×, 5/5; per-shape min
  1.295× (turn-1 full).

---

## 6. Ranked holes

Severity = (chance the judge/reviewer hits it) × (how bad it is if hit).
"Reviewer" = the post-challenge nearby-shape rerun.

| # | file | hole | evidence | severity |
|---|---|---|---|---|
| **H1** | MoE r20 **FA** | **bs 65–90 run the `wsk` fast path unvalidated and untimed.** `_bucket` sends 65–90 to bucket 128; `_wsk_prepare` self-tests only 91/128/180; dispatch is `bs <= ws_mx` with no floor; timed only ≥ 96. **Known and fixed in `cand_r20_fb.py`** (`WS_MINBS={128:91}`, `:5017/5088/5121`); the open question is only whether the frozen/board file is fb. | `r20/cand_r20_fa.py:3511, 4988-4993, 5059`; `NOTES.md:3-4`; `r20/cand_r20_fb.py:5017,5088,5121`; `r20/rev/t_fb.py` | **medium for fa, closed in fb** — do not re-freeze fa |
| **H2** | attention | **No correctness self-test on any of the 8 routes.** `_init` only builds; `TUNE`/`TUNE_SL` False, so `_SL_TRUST`/`_C1_TRUST` can never be cleared. The r12 additions (SL PIPE/SW/UNR flags in `_sl_geom`, `_R12_PW = {14848:(8,'full')}` at `:7660` applied in `_run_wv9` `:7224`) are gated only by schedulability predicates. | `:57-58, 3050-3064, 3443-3485, 7224, 7660, 7700`; grep "self-test" = 0 | **medium-high** — widest blast radius (12 scored shapes/run, 8 routes) but backed by lab A/B and 16/16 tests |
| **H3** | attention | **Full-layer ctx window 66 400–103 750.** Past 103 750 the frozen route is dropped for the heuristic: b1 full decode 18.4 µs → 27.4 µs, 2.07× → **1.509×** at ctx 120 k. Only 24 k past the scored 80 k. | `_table_choice` + `_TUNED_SPAN` (`:3406-3417`); `attention.nx.nearby.board.log:12-14` | **medium** — near a scored boundary; reviewer will plausibly try 100 k/128 k |
| **H4** | attention | **Sliding verify batch 41+ is the weakest route found: 1.144×.** The WV9 16–40 branch and `_SL_MAXB[verify]=40` both stop at 40, so 41+ falls to c1/hyb/h128. b40 = 2.262×, b48 = 1.144×. | `_SL_MAXB:3047`, `_choice0:3443-3475`; `attention.nx.nearby.board.log:17` | **medium** — one-sided cliff, no guard, untimed past 48 |
| **H5** | prefill | **Bucket 753 owns T=1–1506 but is validated/timed at 753 only.** T=257 → 1.218×, T=1506 → 1.259× vs 1.46–1.55× at 753. T=300/600/1506 are *judge tests*, so score is unaffected — but the reviewer's nearby run re-measures this band. | `T_BUCKETS:165`, `_t_bucket:190`, `[validate]` lines in `profiles/cand_r10_f5.*.log`; `prefill.nx.r9.nearby.r10f4.log:26-31` | **medium** — no correctness risk; the dip is visible on any nearby sweep |
| **H6** | prefill | **T ≤ 8 unpooler slice: reference-sanctioned but never exercised by the judge.** `generate_input(q_len=1..8)` can produce it; the branch is a spec special case, locally verified at T=1/8 only. | `cand_r10_f5.py:180,4395`; `reference.py:58,468,684`; NOTES:307 | **low** — matches the spec; a reviewer shape q_len 8 is the only exposure |
| **H7** | decode | **T > 256 → `plans[256]`**, and the ms bucket clamps to 256 whose DF self-test covers 192/256 only. Timed max T = 256 scored / 160 nearby. b40×q8 (T=320) or b48×q8 (T=384) run an untimed plan. | `_bucket/_plan_for:12272`, `_ms_df_check:3499`; `decode.nx.nearby.board.log` | **low** — configs are grid-computed from T, so correctness holds; perf unknown |
| **H8** | MoE r20 | **Routing-distribution cliff: bs 256 `dist=skewed` = 1.019× vs 2.344× at bs 256 default.** If the reviewer/judge skews harder than the frozen lab routings, verify-32 regresses to parity. A shape-only guard cannot see it (rules forbid value branching), so this must be made robust or accepted. | `moe.nx.nearby.board.log:30`; `WS_TABLE:5080` | **low-medium, watch** — not triggered by the scored run |
| **H9** | bf16 r12a | No hole. Gaps (o 33–47/65+, pooler 65+, qkv 17–31/33+, unpooler 33–63/65+) are baseline `F.linear`, i.e. SGLang exact. Router is the only layer with no fall-through (any m → bucket table; A/B-timed to m=256 only). | `cand_r12_a.py:4565,4576,4585` | **info** — gain left on the table, not risk |

### Suggested fixes, cheapest first

1. **H1 (MoE r20) — already done in `cand_r20_fb.py`; the action is bookkeeping.**
   Confirm the file on the board / in the freeze is fb, and that fb's `WS_MINBS = {128: 91}`
   (`:5121`) plus the two-sided guard (`:5088`) is what ships. Only if the team wants the
   65–90 band back: raise the self-test floor to the real band start (`{128: 65}`,
   mirroring `cand_o11a_cz_frozen.py:4417` `_MKW_MINBS = {128: 65}`) and time bs
   **72, 80, 90** vs r19 first — at bs 64 r19 measured 1.861× and wsk at 96 measured
   1.847×, so the expected gain from reclaiming that band is ≈0 and skipping it is the
   safer default (which is what fb does).
2. **H2 (attention)** — add a `prepare`-time check that is cheap and shape-only: for
   each `_TABLE` entry, synthesise one input at that entry's own shape (prefill's
   `_synth_case`, `cand_r10_f5.py:4906`, is a ready template), run the routed kernel and
   the plain `hyb`/`k1` reference, require `_rel < 1e-2`, and on failure drop that key
   (that is exactly the pattern `_C1_TRUST`/`_SL_TRUST` was built for but never wired
   to). The kernels are 7–200 µs, so 12 entries is well inside the 300 s budget.
3. **H3 (attention)** — either widen the accepted span to 1.6 (and accept the geometry
   is unchanged — it is: `_sl_geom`/`_wv9` derive from span, not from the tuned value),
   or freeze a second entry for ctx 110 k–130 k. Needs one H200 timing pass at
   ctx 110 k/120 k for b1 full L1/L8.
4. **H4 (attention)** — try the WV9 `(132//b,(128,4,2,0,0),'t')` static-split route for
   sliding verify b 41–64 (it already exists for full layers) and/or extend the
   16–40 branch to 48; time b48/b64 ctx40 k/50 k. One H200 run.
5. **H5 (prefill)** — add a sub-bucket for T < 512 (e.g. `T_BUCKETS = (256,753,3012,16384)`
   with its own `moe`/`nprog` entry) and `_validate` at 300/600; time T=257/300/600/1506
   on H200. Also worth checking whether `nprog`/`b256` at T=257 is the reason for 1.218×.
6. **H6 (prefill)** — add `T=8` to `_validate_frozen`'s replay set (shape-only, no GPU
   cost) so the unpooler-slice branch is at least replayed once per prepare.
7. **H7 (decode)** — time T=320/384 once; if plan 256 holds, nothing to change. Add
   `320` to the `_ms_df_check` size list if the plan ever differs.
8. **H8 (MoE)** — measure bs 256 with 2–3 skew levels; if the wsk work distribution is
   the cause, fix the persistent K1 tile ordering (a value-independent change), not the
   dispatch.

### What I would *not* change

* bf16 r12a (H9): its fall-through is the safest dispatch in the repo.
* decode's a9 exact-shape guard and its two-sided `kw_min`/`kw_max` guard — both are the
  patterns the other files should copy.
* MoE r20's `_run_chunk` failure path (`except: rdy.zero_(); raise`) — it is what keeps
  a broken launch from poisoning the next replay.
