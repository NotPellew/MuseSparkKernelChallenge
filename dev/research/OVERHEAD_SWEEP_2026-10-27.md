# Overhead sweep of the five board files — 2026-10-27

Read-only analysis. Inputs: the judge profile `.txt`/`.json`/`.log` beside each of the five rows, and the
five source files. No GPU, no `okc`. Per-shape data: `dev/research/overhead_sweep_2026-10-27.csv`.

Rows analysed (leaderboard "best" files):

| problem | source | profile | speedup |
|---|---|---|---|
| attention_decode | `problems/attention_decode/cand_r11_frozen_b.py` | `cand_r11_frozen_b.6a40ca411b9549c4` | 2.128x |
| moe_w4a16 | `problems/moe_w4a16/cand_r19_fc.py` | `cand_r19_fc.9578a411f18646a5` | 1.930x |
| decode_layer | `problems/decode_layer/cand_o10k_cz_frozen.py` | `cand_o10k_cz_frozen.50a62b8b7d9f427b` | 1.794x |
| muse_bf16_proj | `dev/r11/cand_r11_b.py` | `cand_r11_b.22ea3f25cceb483b` | 1.366x |
| prefill_layer (off board) | `problems/prefill_layer/r10/cand_r10_f4.py` | `cand_r10_f4.d60fc443fc794011` | 1.465x |

## How far to trust the profiles

* **The kernel rows are not the timed replay.** In decode_layer and prefill_layer the kernel sum is *larger*
  than the reported `yours` (decode 110.7 vs 82.07 at B1/sliding; 698.4 vs 646.5 at B32/full; prefill 11474.7 vs
  11231.5). The profiler books per-kernel wall time including inter-kernel gaps and a cold L2 per kernel; a graph
  replay does not pay those. So absolute µs are indicative, and **shares** are the only thing I use for ranking.
* **An overlapping kernel's own time is hidden in its row.** The profile says so explicitly. `moe::moe_combine` is
  the clearest case: at bs=16 its row says 20.4 µs but `sum − GPU busy = 129.5 − 111.8 = 17.7`, i.e. 17.7 µs of
  that row is the PDL wait for K2 and only ~2.7 µs is its own work. At bs=256 the same arithmetic leaves the
  whole 36 µs exposed (the cold mkw pair is what is hidden there). Every estimate below accounts for this.
* `yours − (busy or sum)` is in the CSV as `gap_us`. For bf16 it is ±1–2 µs and changes sign (11 positive, 7
  negative of 30 rows) → no gap finding there, it is measurement noise plus the replay's fixed cost, which the
  judge subtracts from both sides. For attention it is +1.2…+2.3 µs on the six small shapes and one clear
  outlier (below). For decode/prefill it is negative, see above.

## Ranked findings

`Δ per shape` = µs I think are recoverable inside the timed call, and `%` = that as a fraction of that shape's
score. `geomean %` = what the item alone would add to that problem's own geomean over its N scored shapes
(`(old/new)^(1/N)` per shape, multiplied). Effort S/M/L. Conf = confidence in the number (H/M/L).

| # | problem | shape(s) | what | file:line | proposed fix | Δ per shape | geomean % | effort | risk | conf |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 | moe + decode | moe bs=256 (36.0 µs), bs=128 (20.3); decode T256 (28.1/29.3), T128 (20.6/29.6), T32 (21.6/20.0) | `moe::moe_combine` is a separate kernel that re-reads the fp32 expert output `y` [bs·8, 4096] (33 MB at bs=256) after K2 wrote it; 7.5–19 % of the kernel sum | moe: kernel 1568, launch `_EXT.combine` 3502, `FEATURES['FUSE']=0` 1987, fused tail 1177; decode: `_ms_fused2` 3608 (fz ignored), fz path 3446, `fz_ok` 3434 | fold the combine into K2's epilogue — the fused tail already exists (`combine_token`, arrival counters). moe: `_fused` 2330 already has the `fz` branch 2349-2355 (only `state["fz_ok"]` and the table's fz knob gate it) → flip `FEATURES['FUSE']` (1987) to 1 so the prepare-time self-test runs, put `fz=1` in the buckets that win, and add the same branch to `_kw_fused` (3469, bs ≥ 256). decode: `_ms_fused` 3422 has it, `_ms_fused2` 3608 does not → call `_ms_gemm1/2(..., fz=1, cnt, topw, out)` and set `fz_ok`. Kills the kernel *and* the 2×33 MB fp32 round trip | moe 20–25 (bs=256), 2.5 (bs=128); decode 8–15 at T≥128, 3–8 at T≤32 | moe 1.5; decode 1.9 | M (moe) / S (decode) | M — arrival-counter bug, self-test exists in both files | H |
| 2 | attention | sB16L8 (3.0 µs = 19.8 %), sB32L8 (3.0 = 16.5 %), sB1L8 (1.2 = 12 %), fB1L8 (1.2), fB16L8 (1.9), fB32L8 (1.8) | `_pre_kernel_r` (q RMSNorm + RoPE + E4M3, new K/V rows) is a plain Triton launch, **no PDL**, before the WV9 main kernel, which is also launched plain → full serialization; it is one CTA per token, so 128 CTAs moving ~590 KB cost 3.0 µs (≈0.2 TB/s — it should be well under 1 µs) | launch 7356 (`_pre_r` 7346), call site `_run_wv9` 6980; `wv9_launch` 6825 has no launch attributes | WV9 already has the fusion: `q8 = qkv if c[4] & 16 else _pre_r(data)` (6980) — add a FUSE (bit 16) variant of `(64,6,2,1,0)` and `(128,4,2,1,32)` to `WV9_CFGS` 6806 and route the six shapes to it. Fallback if the fused variant loses: launch `_pre_kernel_r` with `launch_pdl=True` + `griddepcontrol.wait` in wv9 before the first q8/cache load | 2.5 (sB16L8), 2.5 (sB32L8), 1.0 (sB1L8, fB1L8), 1.8 (f-shapes) | 4.4 | M | M — the fused path must write the new K/V rows before any CTA reads them; validate on the m/ctx tests | H |
| 3 | attention | fB1L1 (sl_merge 2.5 = 14 %), sB1L8 (wv_merge 2.6 = 26 %), fB1L8 (wv_merge 5.2 = 29 %), sB16L8/sB32L8 (merge_t 2.3/2.4), fB16L8/fB32L8 (merge_tu 10.5/11.7 = 9.9/6.0 %) | split-KV merge kernels; all four are PDL-launched (launch_dependents in the main kernel, `griddepcontrol.wait` in the merge) but a merge depends on the *whole* main kernel, so only its prologue hides → 2.3–11.7 µs exposed | `sl_merge` 2774-2779, `wv_merge` 4484-4489 + 6881-6886, `merge_t/merge_tu` 7220-7232; waits 2566/4321/6693/7068 | three angles, in order of (gain/effort): (a) at B1 the 132-split `wv_merge` is one 256-thread CTA per row and reads 4.3 MB of fp32 partials — route B1 through the warp-per-row `merge_t` (needs `MT_MAXP` > 16 or a 2-level merge) or store partials for the *sum* in a form the merge reads once; (b) drop `nsplit` one notch on the two B1 shapes (132→66 halves the merge, main kernel ~+1–2 µs); (c) long term the SL in-kernel cluster merge (ncl==1 path, no second launch) for ns ≤ 8 | 1.2 (fB1L1), 1.3 (sB1L8), 2.5 (fB1L8), 1.0 (sB16L8), 1.0 (sB32L8), 4 (fB16L8), 5 (fB32L8) | 4.0 | M (a,b) / L (c) | M — a wrong split/merge is a silent numerical error; all shapes are covered by `okc check` | M |
| 4 | decode | every shape: attn/ffn boundary 2.6–9.7 µs each (plus `_qkv_post_kernel` 6.9 at T256 sliding) | the two layer-boundary kernels (residual + post-norm + pre-norm + moments + quantize for the next GEMM) are separate launches, PDL-chained but never fused; 2.8–9.7 µs each, 2 of them per call | `_attn_boundary_kernel` 6714 (Triton) / `bnd::attn_bnd` 3983 + launcher 4110 (CUDA); `_ffn_boundary_kernel` 6838 / `bnd::ffn_bnd` 4021 + 4117; `_qkv_post_kernel` 471, launch 10243 | the `fuse_boundary` machinery already folds the post-attention boundary into the o-GEMM epilogue + pooler prologue (`mom`, 6657-6659, 6710) and is **0 in every bucket**; turn it on per bucket (needs o/pooler to be `skinny` and T ≤ MOM_MAX_T, both already true for T ≤ 64) and extend the same trick to the ffn boundary. Also try the `_cb` stage fusion (`cb=1011` already in the plan) for the T ≥ 128 buckets where the Triton variants run | 2–6 | 2.7 | M | M — the moments path changes the residual/normalisation plumbing | M |
| 5 | decode | T1 full (sl_merge 6.0 = 6.4 %), T8 full (wv_merge 5.2 = 4 %), T128/T256 full (merge_tu 10.0/9.4) | same merge family as #3, vendored copy | `sl_merge` 7838-7842, `wv_merge` 10159-10163, `merge_t/merge_tu` 10481-10490 | same fix as #3, shared source | 2.4 (T1f), 2.0 (T8f), 4 (T128f), 3.8 (T256f) | 0.5 | M | M | M |
| 6 | decode | T128 sliding (6.3 µs), T128 full (6.3) | `cublasLt::splitKreduce_kernel` = 2 calls, i.e. two cuBLAS split-K GEMMs in the T=128 bucket (`pool=cublasT`, `unp=cublasT`) each paying a reduce kernel on top of a `nvjet …splitK…` main GEMM (21–22 µs) | plan table, `[plans_cz]` line in the log; no source line — it is cuBLAS's algorithm choice | pick a non-split-K algorithm for those two GEMMs, or use the alternatives that are already built for T=128 (`lt` `LTt:66/21/…`, `lskc C138`); `_gemm` 4361 already falls back through `lskc → lt → lsk → cublasT` on a per-bucket basis | 4 | 0.2 | S | M — a non-splitK main GEMM may be >4 µs slower | M |
| 7 | bf16 — **assigned** | router m=32 (0.7), m=128 (0.8), m=256 (0.8) | `rk::rk_zero` (split-K zeroing before atomics), PDL-launched (`launch_dependents` first instruction) so its 0.7–0.8 µs is nearly all exposed | kernel 1867, launch 2105, `rk_zero_launch` 2189 | zero inside the first CTA wave / use a `red.zero`-free accumulation (the lsk `S>1` path already does a DSMEM cluster reduce with no zeroing), or fold zeroing into the previous kernel | 0.7 / 0.8 / 0.8 | 1.2 | M | L | H |
| 8 | bf16 — **assigned** | qkv_gate m=128 (2.8 µs = 17.3 %) | `cublasLt::splitKreduce_kernel` after `nvjet …splitK…_NNN` (13.0) | cuBLAS algorithm choice for `qkv128:addmm` (`[table+cz]` in the log) | use a non-split-K algorithm for that GEMM (the `lt` route `LTt:66/28/k4r2…` is already built for qkv 128) | 2.8 | 0.6 | S | M | H |
| 9 | bf16 — **not assigned** | pooler m=128 (3.3 µs = 13.9 %) | second `cublasLt::splitKreduce_kernel`, this one after `nvjet 256x64_64x5_splitK_NNT` (22.6) — the same pattern as #8 but a different layer, so #8's fix does not cover it | `[table+lt]` shows `poo128:LTt:66/21/…` built and unused | route pooler m=128 to the `lt` variant (it is already compiled and its precision was checked: `[lt] poo128 … err 1.1e-04`) | 3.3 | 0.5 | S | M | H |
| 10 | prefill (off board) | turn 4 sliding (331.9 = 14.7 %), turn 4 full (441.8 = 11.8 %), first turn (372–407 = 2.3–3.6 %) | `_dequant_p_kernel` dequantizes the **whole touched-expert NVFP4 weight set to BF16 scratch every call**, then the GEMM reads the scratch: a 2× weight-sized write+read inside the timed call | kernel 855, launcher 895–905, called 4338-4340 | dequantize on the fly in the GEMM's weight tiles (Marlin/AWQ pattern, `ckw`/`ck` already read packed weights) so the scratch round trip disappears; or dequantize only the K-tiles the GEMM will read | 230–300 | ~6 (prefill only) | L | M | M |
| 11 | prefill (off board) | first-turn shapes (824.9/838.9/846/838.7 = 4.8–8.4 %), turn shapes (160/156, 40) | `_boundary_kernel` (residual + post-norm + pre-norm + moments), 2 launches, bandwidth-bound at only ~1.3 TB/s (536 MB/call, of which 268 MB is the fp32 `s1` write) | 572, launches 4301 and 4347 | fuse into the o/unpooler GEMM epilogues (same idea as #4); if not, at least vectorise the strided `s1` write / keep it bf16 where the next boundary tolerates it | 400 (first turn), 80 (turn) | ~3 (prefill only) | M | M | M |
| 12 | prefill (off board) | all | `_wsum_hc_kernel` 128–140 + `_rownorm_kernel` 113–116 + `_routing_kernel` 11–65 + `_kv_gather_kernel` 42.3; also `state["cnt"].zero_()` (a memset launch) at 4315 | 3488/4070, 588/4327, 445/4317, 597/692, 4315 | the two norms are pure bandwidth (2.3–4.2 TB/s already); the real item is the extra launch for `cnt.zero_()`, which the routing kernel could do (`_routing_kernel` already owns `cnt`) | 5–20 | ~1 (prefill only) | S | L | M |
| 13 | moe | bs=256 only (1.9 µs = 0.4 %) | `mkw::mkw_split` — one CTA, 1024 threads, classifies ids into hot/cold before the hybrid pair | kernel 3162, launcher 3282-3285, call 3483 | fold into the cold K1's prologue (it is the first consumer) or into the previous kernel; 1.9 µs for one CTA is pure latency | 1.5 | 0.07 | M | L | H |
| 14 | prefill (off board) | all | `FlashAttnFwdCombine` 6.8–7.0 and `cublasLt::splitKreduce_kernel` 3.5–3.8 (0.5–0.9 %), plus the `nvjet …splitK` main GEMMs 12.4/73.4 | FA3 / cuBLAS choices, `plan['attn']` in the log | `num_splits=0` heuristic instead of the forced split; the `splitKreduce` is the same story as #6/#8 | 3–8 | 0.3 | S | M | M |
| 15 | attention | fB1L1 decode | `yours` 17.83 vs kernel sum 13.2 → **4.63 µs unaccounted** (every other attention shape shows 0.5–2.3). Largest single gap in the sweep | `_run_sl` 2886-2907, `sl_launch` 2725-2779 | diagnostic first: capture the graph with `nomerge`-style toggles / `--profile` to see whether it is the sl_merge launch gap (grid is only 16 CTAs) or an allocation in the capture. Do not patch blind | 2–4.6 | 2.4 | M | L | L |

Not listed because they are already overlapped or not helpers: `_routing_kernel` in decode (side stream, hidden
under the pooler GEMM), `_row_norm_kernel`/`_post_expert_kernel` (PDL-chained, 1.8–2 µs), `moe::moe_gemm` /
`lsk_kernel` / `ckw_gemm` / `nvjet` main GEMMs (real work), `_pf_*` L2-prefetch kernels (side stream).

## Per-problem summary

**attention_decode — 13.3 % mean helper share; recoverable ~6–10 % geomean (items 2+3+15).**
The soft/sliding decode shapes are already one kernel each (nothing to win: 6.1/7.6/11.4 µs of pure `sl_kernel`).
All the overhead is in the verify shapes and the one full-decode shape: `_pre_kernel_r` (non-PDL, 3.0 µs at
B16/B32 sliding — 20 %/17 % of those two shapes) and the split-KV merges (2.3–11.7 µs). The pre-kernel is not
missing work, it is badly shaped: one CTA per token, 128 CTAs, 590 KB, 3 µs; and the WV9 fuse bit that removes it
entirely is already written. The merge cost is real reduction work over 132 splits; the cheapest wins are the B1
shapes (one CTA per row, 4.3 MB of fp32 partials) and a lower `nsplit`.

**moe_w4a16 — 12.9 % mean helper share; recoverable ~1.5 % geomean (items 1+13).**
One helper dominates: `moe_combine`. Its row is inflated by the PDL wait on every small shape (17.7 of 20.4 µs at
bs=16 is the wait), so the win is concentrated at bs=256, where the fp32 `y` round trip is 2×33 MB and the whole
36 µs is exposed — 12 % of that shape. Both runtime paths already contain the folded-combine code (`_fused` 2349,
and `_kw_fused` would need the same 3 lines); it is off only because `FEATURES['FUSE']=0` at 1987 makes
`state["fz_ok"]` false, and the prepare-time self-test that would prove it is skipped for the same reason. Flip the
constant, put `fz=1` in the buckets where it wins (256 first), and the existing self-test at 2548-2568 decides
whether it is safe. Everything else in the chain is PDL'd (K1→K2→combine) and the GPU-busy numbers confirm it.

**decode_layer — 14.7 % mean helper share; recoverable ~5 % geomean (items 1+4+5+6).**
The 14-launch chain is PDL-wired almost everywhere (`pdl=1` in every bucket, `launch_pdl=` on every Triton kernel,
`griddepcontrol.wait` in the consumers), so there is little pure launch overhead left. The waste is (a) the same
`moe_combine` + fp32 `y` round trip as moe (28–30 µs at T=256), (b) two boundary kernels per call that the file
already knows how to fold into the neighbouring GEMM epilogues (`fuse_boundary`, off in all buckets, and the `_cb`
stage fusion, also off), and (c) the attention merges at T1/T8. The gaps are negative (profile > score) so I did
not chase them.

**muse_bf16_proj — 2.1 % mean helper share; 1.2 % from the assigned `rk_zero`, 1.1 % from the two split-Kreduces.**
All 30 shapes are a single kernel except the router (zero + tmap) and the two m=128 cuBLAS split-K pairs. There is
**one more splitKreduce than the brief lists**: pooler m=128 (3.3 µs, 13.9 %) in addition to qkv m=128 (2.8 µs) —
item 9. Beyond that, the `yours − kernel` gap is ±1–2 µs and sign-flipping, i.e. no avoidable helper work; the
m=256 shapes use plain cuBLAS/nvjet with no reduce.

**prefill_layer (not on the overall board) — 13.1 % mean helper share; recoverable ~10 % (items 10–12).**
Different shape of problem: the helpers are not launches but *bulk data movement*. `_dequant_p_kernel` rewrites the
touched experts' weights to BF16 scratch every call (331–442 µs) and `_boundary_kernel` moves 536 MB per call at
1.3 TB/s (825–846 µs on the first-turn shapes). Both are ~2–3× what the traffic should cost, and both are avoidable
by moving the work into a neighbour's prologue/epilogue. `_wsum_hc_kernel` and `_rownorm_kernel` (128 + 114 µs)
are already at 2.3–4.2 TB/s and only fall to a fusion pass.

## Top 10 (ranked by estimated problem-geomean gain ÷ effort)

1. **moe + decode: fold `moe_combine` into K2** — 36 µs at moe bs=256, 28–30 µs at decode T=256, plus the 2×fp32
   `y` round trip. Code exists in both files and is switched off by a constant / not wired. moe +1.5 %, decode
   +1.9 %; M (moe) / S (decode). *Best gain per unit of effort in the sweep.*
2. **attention: remove `_pre_kernel_r` from the timed path** (WV9 fuse bit 16, already written) — 3.0 µs on the two
   B16/B32 sliding verify shapes (20 %/17 %), 1.0–1.8 µs on four more. attention +4.4 %; M.
3. **attention: split-KV merge cost** — 2.3–11.7 µs; B1 first (one CTA per row over 132 splits). attention +4.0 %; M.
4. **decode: turn on `fuse_boundary` / `_cb` and fold the two boundary kernels into the GEMM epilogues** — 2–6 µs
   per shape; decode +2.7 %; M.
5. **decode: same merge work as #3** (`sl_merge`, `wv_merge`, `merge_tu`) — 2.4–4 µs on the four full shapes;
   decode +0.5 %; M.
6. **bf16 (assigned): `rk::rk_zero`** — 0.7–0.8 µs, 9–13 % of the three router shapes; bf16 +1.2 %; M.
7. **bf16 (assigned): qkv m=128 `splitKreduce`** — 2.8 µs, 17.3 % of that shape; bf16 +0.6 %; S.
8. **bf16 (new): pooler m=128 `splitKreduce`** — 3.3 µs, 13.9 % of that shape; bf16 +0.5 %; S. The `lt` variant is
   already compiled and precision-checked in the log.
9. **prefill: per-call NVFP4 dequant** — 230–300 µs recoverable; L.
10. **prefill: `_boundary_kernel`** — 400 µs on the first-turn shapes; M.

Honourable mentions: decode's T128 cuBLAS split-K pair (#6 in the table, S, +0.2 %), prefill's `cnt.zero_()`
memset (S), moe's `mkw_split` (1.9 µs, 0.4 % of one shape).

## What I could find per problem (total, if every item landed)

| problem | mean helper share of the score | realistic total geomean | largest single item |
|---|---|---|---|
| attention_decode | 13.3 % | ~6–10 % (+4.4 pre-kernel, +4.0 merges, +2.4 gap TBD) | sB16L8 `_pre_kernel_r` 20 % |
| moe_w4a16 | 12.9 % | ~1.5 % | bs=256 `moe_combine` 12 % |
| decode_layer | 14.7 % | ~5 % | T256 `moe_combine` 5–6 % |
| muse_bf16_proj | 2.1 % | ~2.3 % (1.2 assigned + 0.6 assigned + 0.5 new) | qkv m=128 reduce 17 % |
| prefill_layer | 13.1 % | ~10–12 % | `_dequant_p_kernel` 12–15 % |

Two candidate-comparison notes, so nobody re-litigates them: the attention/bf16 `rk_zero`-style zeroing and the
moe split-K reduce are already assigned; and nothing in any file moved work outside the timed call or wrote a
lower-precision output — every item above stays inside `kernel_fn`/`state`, which the rules require.

## CSV columns

`problem, shape, yours_us, kernel_sum_us, gpu_busy_us, n_kernels, splitK_main_us, n_rows_shown, hidden_rows,
gap_us, gap_basis, helper_us, helper_pct_of_sum, helper_pct_of_yours, helpers`

* `n_kernels` = sum of the profile's `calls` column (launches, not distinct kernels); `hidden_rows` = the
  `... N more` rows the profile truncates (decode 3–5, prefill 12–15 — those are not enumerated by the tool, so
  `helper_us` is a lower bound on decode/prefill).
* `splitK_main_us` = main GEMMs that are *split-K* (`nvjet … splitK …`); listed separately because their reduce is
  the helper, not them.
* `gap_us` = `yours_us − (gpu_busy_us or kernel_sum_us)`, `gap_basis` says which.
