# decode_layer: H200 rental plan (h200 track agent, 2026-10-24 ~00:00 UTC)

Manifest: `h200/experiments/decode_layer.py` (entries `decode.sat.*` / `decode.sun.*`, tagged `plans=("saturday",)` /
`("sunday",)`). `experiments/decode.py` is now an empty stub; its old untagged entries are in
`experiments/_decode_old.py`, which run_all ignores. Run a day with `bash h200/go.sh 45 -- --plan-name saturday`
(run_all keeps the last `--plan-name`). Under plan 60/120 no decode entry runs.

## Blocker found: FP32 post_expert_norm in every round-2 file

r2a, r2s, r2m, r2c, r2d, r2e, f1a and f1b all keep `(weights["post_expert_norm"].float() + 1.0)` as FP32 for the
embedded MS `moe_combine` (`cand_f1a.py:2457`, combine reads `const float* nw`). This is the issue the orchestrator
flagged at 19:10 UTC ("BF16 weights stay BF16"). Only cand_final_v2 was fixed; r2a branched before that note.

None of the pending frozen files (f1a, f1b, r2s) can be submitted as they are. The `*_nw` files in
`h200/candidates/decode_layer/` carry exactly the cand_final_v2 fix: BF16 weight as given, `1.f + w` formed in FP32
inside `moe_combine`, plus a `TORCH_CHECK` on the dtype. `_make_variants.py` builds them. Evidence:
- the combine of f1b vs f1b_nw and of f2 vs f2_nw on identical inputs is bit-identical at bs 1, 8, 33, 256, with
  and without PDL;
- whole-layer outputs at T=1 are bit-identical;
- at T≥8, A vs B differs exactly as much as A vs A. The router's FP32 atomics make the layer nondeterministic;
- local tests, scored and nearby shapes pass with graph replay;
- `nvcc -arch=sm_90a -c` of the patched 14-variant MS source compiles in 36 s. combine: 93 regs, 0 stack, 0 local.

The unused `moe_mega` SSQ epilogue still declares an fp32 `nw`, but this layer never builds a mega variant.

**Rule:** submit only a `*_nw` file, after its own okc check. The unfixed files' checks still serve as calibration
and as their perf proxy, since the fix is perf-neutral (an 8 KB bf16 load instead of a 16 KB fp32 load per CTA).

## Overnight state (23:57 UTC)

| file | job | judge |
|---|---|---|
| cand_final_v2 (submitted) | 5e3dd5e4 | 1.416× |
| cand_r2a | 537aa759 | 1.461× |
| cand_r2m | 3038c0ad | 1.450× |
| cand_r2c | 9bde46fb | 1.470× |
| cand_r2d (TUNE) | 6b206a17 | **1.499×** [1.476, 1.521], new tonight; profile saved by `okc status` |

Still queued: r2s ce4d73fe, r2e 379b4fd6, f1a a5d215bd, f1b 8e003102 (created 19:49–20:38, queue lag ~3.7 h).

What r2d gains over r2c comes from h128 on the verify-full path:
- v16 full 1.298 → 1.338;
- v32 full 1.257 → 1.377;
- v1 also improves: 1.641/1.595 → 1.733/1.679.

The weakest shapes are d32 sliding (1.232, weight 46), v16 (1.36/1.34) and v32 sliding (1.39).

## Candidates (`SOURCES.json` has paths, sha256 and jobs)

Pinned unchanged:
- `20_cand_f1b`, `30_cand_f1a`, `40_cand_r2s`;
- `_tune_cand_r2d`, `_tune_cand_r2e` (TUNE=True; the leading `_` keeps them out of tournaments).

Every source's mtime is earlier than its job's creation time, so these are the checked bytes.

Derived:
- **`10_cand_f2r2d` / `11_cand_f2r2d_nw`**: f1a plus the plans the judge's own r2d sweep ran with (`[plans_diff]` of
  6b206a17):
  - k1pdl at T1, T8, T16 and T32;
  - pfu 1.0 + mk2 at T1;
  - mk1 at T16;
  - pfu 0.75 + mkn (W2 32 MB@2) + mk1 at T256.

  The r2d sweep re-time shows T16s 173.8 → 163.5 µs and T1s 99.2 → 95.8 µs for these picks.
- `21_cand_f1b_nw`, `31_cand_f1a_nw`: BF16-norm twins.

**LEAD** is chosen at manifest load. It is the frozen file whose check returned passed with the best speedup, read
from `problems/decode_layer/profiles/*.<job>.json`, which `okc status <job>` writes. If none has returned, the LEAD
is f1b. LEAD_NW is its `_nw` twin. Run `okc status` on the 4 pending jobs before the rsync.

## Saturday (dry-run: 8.8 min, including the 2-min calibration)

| entry | est | decides | rule |
|---|---|---|---|
| `decode.sat.calib_lead` (P1, calibration block) | 120 s | rental vs judge bias, d1 s + d32 s, LEAD vs SGLang vs its okc profile (falls back to final_v2's frozen copy if no check returned). Also builds C1 | within ±3% → read duel ratios as judge ratios; else trust only paired ratios |
| `decode.sat.duel_f2r2d_nw_vs_lead` (P2) | 180 s | submit lead: f2_nw `--vs` LEAD_NW, 6 sliding shapes (weight 46/62 of every load), `--reps 60`, check ends. Expected effect is only ~0.5–1.5%, and the local 6-shape duel CI at judge reps was ±1.5%; a rep costs ~50 ms vs ~60–90 s of builds, so 60 reps is cheap | ≥1.010 and CI low >1.000 → okc check f2_nw next, submit if ≥ the lead's check; 0.995–1.010 → keep the lead, Sunday's 12-shape duel decides; <0.995 → keep the lead and drop r2d's extra knobs |
| `decode.sat.nsys_lead_nw_d1s` (P3) | 75 s | d1 sliding timeline: kernel count, PDL / side-stream overlap, replay span S, uncovered time U = S minus the union of kernel intervals in `*_cuda_gpu_trace.csv` | chain share C = 1 − Σ(ncu isolated main-stream kernel times)/S. C ≥ 0.25 or U > 5 µs → Sunday T1 code = fusions (N1); C ≤ 0.10 → per-kernel speed (N2); in between → both, pooler first |
| `decode.sat.ncu_lead_nw_d1s` (P3) | 150 s | fast metrics on all kernels of one replay, full set on the first 6 `_skinny`/`moe_gemm` launches (qkv, o, router, pooler, K1, K2), graph DRAM total | pooler/qkv <3.0 TB/s → port the bf16 track's m1 kernel; MoE <2.5 TB/s → hand to the MoE track; all ≥3.5 → follow the nsys rule |
| `decode.sat.duel_f3r2e_nw_vs_lead` | 180 s | only if `16_cand_f3r2e_nw.py` was built Saturday morning from r2e's log (commands in the manifest docstring) | same as f2 |

If f3 exists the block grows to about 11 min; drop `sat.calib_lead` first, since the duels don't need it.

## Sunday (dry-run: 40 min alone; priority order)

1. `sun.duel_all12_f2r2d_nw_vs_lead`: 12 shapes, check all → final pick between f2_nw and LEAD_NW.
   `sun.duel_all12_f3r2e_nw_vs_lead` runs too if f3 exists.
2. `sun.tests_coldcompile_lead_nw` and `sun.tests_coldcompile_f2r2d_nw`: 13 tests with the real FA3/C1/h128 paths
   plus a cold compile. A FAIL means no submit.
3. `sun.tune_r2e_on_h200`: a third in-prepare sweep. Plan keys picked by ≥2 of the 3 sweeps go into the next freeze.
4. `sun.calib_all12_lead`: full calibration plus the SGLang cache.
5. `sun.ncu_lead_nw_d32s` (MoE K1/K2/combine at the weakest shape), `sun.nsys_lead_nw_v32f`,
   `sun.nsys_lead_nw_d32s`, `sun.ncu_sglang_d1s`.
6. Extras: `sun.nearby_lead_nw` (any nearby shape <1.00× → gate the plan), `sun.duel_all12_k1pdl` (only if the
   f1a/f1b checks don't separate them).

Needs new code (not in the manifest), most value first:
- **N1 T1 fusions** (if the nsys gaps rule fires): row_norm into the pooler, the attention boundary into o's last
  arriver at T≤8, PDL on the non-PDL edges. Expect -3..5 µs at d1/v1 (≈ +2–4% on 2 of 6 loads).
- **N2 pooler/qkv at T≤32** (if ncu shows <3.0 TB/s): port the bf16 track's m1/m16/m32 kernel or config. bf16
  pooler m1 is 19.5 µs standalone vs ~25 µs in-layer.
- **N3 d32 sliding** (weakest, 1.23×): pin the MoE track's newest T16/T32 table/kernels into the in-layer MS build
  (a make_r2b-style snapshot, with the BF16 norm).
- **N4 verify sliding attention** v16s/v32s: the attention track's verify kernel once it has a passing check (h128_s
  lost in the sweep).
- **N5 tinygemm unpooler** m1/m8 (-1.2 µs); W5-lite cuBLAS addmm pooler at T128 (-3 µs).

## Local verification (RTX 5070 Ti; timings meaningless, tooling only)

- f2, f2_nw, f1b_nw: `local_check.py` tests 13/13, scored 12/12 and nearby 7/7 with `--graph`.
- f1b vs f1b_nw and f2 vs f2_nw: combine bit-identical (see above).
- `judge_replica.py` on 20_cand_f1b, shape 0, stand-in SGLang from the final_v2 profile: ok.
  - fields cache: run 1 had 1 hit / 3 misses (seed 0 had been cached by `profile_one --list`); run 2 had 4 hits
    / 0 misses.
- `--vs` duel of f2 vs f1b on shapes 0 and 4: ok. Two candidates in one process; their MS extensions get distinct
  hashed names.
- `profile_one.py --list` d1 sliding launch order: `_skinny`(qkv), `_ad_k1`, `_skinny`(o), `_attn_boundary`,
  `_skinny`, fill, `_skinny`, `_routing`, `_row_norm`, moe_gemm K1, K2, moe_combine, `_skinny`(unpooler),
  `_ffn_boundary`. That is 14 kernels, and the ncu regex/`full_count=6` were set from it.
- `run_all.py --validate`: 0 errors. Dry-runs: saturday 8.8 min, sunday 40.2 min; plan 60 selects nothing.
- f1a_nw: tests 13/13 and scored 12/12 (graph).
- Real local `run_all.py --plan-name saturday` runs of the 4 Saturday entries, all through their manifest
  command lines:
  - `calib_lead`: ok in 4.5 s. The SGLang import fails locally (`sgl_kernel`), so it used the stand-in path.
  - `duel_f2r2d_nw_vs_lead`: ok in 19 s at judge reps. The fields cache gave 80 hits / 80 misses, and the paired
    CI is ±1.5%.
  - `nsys_lead_nw_d1s`: ok in 5.5 s, 14 kernels per replay on 2 streams. The combine signature shows the bf16
    `nw`.
  - `ncu_lead_nw_d1s`: skipped with rc 3, because local counters are blocked (ERR_NVGPUCTRPERM). The command and
    paths reached ncu.

## Toolkit notes for Integrate / Fix

- `lab.coldcompile.decode` (lab.py) has no `plans`, so it runs under every plan, including saturday, on
  cand_final_v2. Retarget it to LEAD_NW or tag it.
- ncu()/nsys() helpers name entries `<track>.ncu.<name>`. This manifest renames them to `decode.<day>.ncu_<name>`
  so `--only 'decode.sat.*'` works.
- nsys summary `idle` = span − Σ kernel time is negative under PDL (locally −174 µs). The union-based
  uncovered time works from `*_cuda_gpu_trace.csv` (locally 0.5 µs). analyze.py could print it.
- `okc status <job>` saves profiles into the track's profiles/ dir. The LEAD pick depends on that having run before
  the rsync.

## Integrate stage, 2026-10-24 00:30 UTC
- r2s ce4d73fe returned first (passed 1.462x) while f1b / f1a are still queued. The old `pick_lead()` would have made
  r2s the LEAD (and its own unfixed file the "LEAD_NW"). Changed in experiments/decode_layer.py: LEAD = best passed of
  f1b / f1a; while neither has passed, the first of them not failed (f1b); r2s only if both failed. New
  `pick_calib()`: sat.calib_lead / sun.calib_all12_lead run the LEAD if its check returned, else any returned passed
  frozen file against its own profile (now 40_cand_r2s vs cand_r2s.ce4d73fe), else cand_final_v2's frozen copy.
- Saturday run order: h200/order_saturday.txt (decode calib = last calibration item, first to drop; duel at test
  position 8; nsys + ncu at 13, just inside the 30-min cut). Decision rules unchanged (PLAN_SATURDAY.md section 3).

## Fix stage, 2026-10-24 01:15 UTC
- Duel rules read the unfloored CI (`ci_raw_lo`); the judge-style CI's +-1.5% floor made "CI low > 1.000" need a
  >= ~1.5% gain.
- `decode.sat.calib_lead` moved below the 40-min cut (the duel is paired; Sunday has calib_all12). Duel est 180 ->
  210 s (cold C1 + MoE builds now that the calibration no longer warms them), calib 120 -> 150 s.
- `decode.ncu.sat.lead_nw_d1s`: fast set on EVERY kernel (`--fast-kernel '.*'`, new ncu.sh option), `--set full`
  still on the first 6 `_skinny_kernel|moe_gemm` launches; est 170 s. Rule 13's sum of isolated kernel times is no
  longer inflated by the filter. `env.nsys_smoke` now runs right before the nsys item (waits for a background nsys
  install; host nsys is mounted and exported as OKC_NSYS).
- r2e 379b4fd6 returned passed 1.476x (00:57 UTC): f3 can be built before the rsync (docstring recipe).

## Plan refresh, 2026-10-24 ~05:00 UTC (every queued check returned)
f1b 8e003102 1.493x is LEAD; the checked file stores post_expert_norm as FP32 (pre-submit review B1), so the submit file
is 21_cand_f1b_nw.py (needs its own okc check). New Saturday entry `decode.sat.nearby_lead_nw` (6 nearby shapes, 10
reps, before the 30-minute cut). The f2 duel moved behind the 40-minute cut (r2d's own check 1.499x is +0.4% over f1b,
below the 1.010 rule); f3 not built (r2e 1.476x < f1b). Rules: PLAN_SATURDAY.md section 3 items 5, 13-15, 22.
