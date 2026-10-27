CLEAN

# Delta pre-submit review — `muse_decode_layer` cand_o11a (frozen)

**Files.** `problems/decode_layer/cand_o11a_cz_frozen.py` (judge file, md5 `464c8be1375ed23ce2ec7e7c95d58aae`) and its plain twin `cand_o11a_frozen.py` (md5 `b12880964d982cf806fdb9e8faf1ed5a`). Baseline: `cand_o10k_cz_frozen.py` / `cand_o10k_frozen.py`.

**Recorded judge numbers** (read, not re-run; this review issued no `okc` command):

| run | job | speedup | 95% CI | tests |
|---|---|---|---|---|
| exact file | `9112c3e65e874d36` | **1.83292×** | [1.80542, 1.86041] | 13/13 |
| lab A/B twin | `c22652a75c024a24` | 1.84757× | [1.81986, 1.87528] | 13/13 |
| o10k board row | `50a62b8b7d9f427b` | 1.79440× | [1.76748, 1.82131] | 13/13 |

Prepare on the exact-file run: 195.0 s on the file's own clock against the 300 s cap; mkw admitted at 137.2 s with a 229.6 s projection (deadline 250). All GPU work below ran through `dev/gpurun` (lock `/tmp/okc_gpu.lock`); no source file was edited; scratch files live under `/tmp/opencode/o11a_rev`.

**Verdict: CLEAN.** No blocking or medium issue. The literal and AST deltas are exactly the two ports described, both adopted routes appear in the judged run, and the hybrid's hot/cold numerics and counter discipline hold under direct checks. Five notes follow, none of which should block this submission.

## Issues

### Blocking
None.

### Medium
None.

### Low

1. **Inherited exception gap in the board path (`_ms_fused2`, cz 3609–3638).** The board K1 → `after_k1` → K2/combine sequence has no `try`, and `_run_checked` (cz 12441) catches an exception from `_snapshot` without zeroing `state["rdy"]`; only a completed DFL call's combine zeroes the 32 counters (cz 2750). A failure after K1 can therefore leave the counters dirty for the next in-process attempt (prepare's warm chain is the only place that retries after a launch exception). This is pre-existing — `_ms_fused2` is byte-identical to o10k (1,888 B) — and cannot turn a failed call into a pass: the call that raised already fails validation, and a wrong retry result is caught by `_agree`/the next fallback (SAFE_PLAN contains no MS/DF). The new hybrid path (`_ms_kw_fused`, cz 4421) zeroes `rdy` and re-raises, so the delta strictly improves the path it adds. Suggest, if the file is kept for another round, a `st["rdy"].zero_()` in `_run_checked`'s generic `except` or the same wrapper around `_ms_fused2`. Not a risk for this submission; the judged run had no exception.

2. **Undefined `_o11_lab` behind `O11_LAB = False` (cz 3652, 13566–13571).** The only reference to `_o11_lab` is inside `if O11_LAB:` in `prepare`, wrapped in `try/except Exception`, so flipping the flag would print `[o11] lab failed: NameError` and continue rather than crash. Housekeeping only: define the hook or delete the dead block before reusing this file as a lab base. The frozen file keeps `O11_LAB = False`, and `O11_LAB` also gates the bucket-128 table entry and the bucket-128 self-test time guard, so nothing in the shipped behaviour depends on it.

3. **Bucket-256 `k1pdl = 0` must stay 0 for the hybrid.** The plans print `k1p=0` for buckets 128/256, and every T256 hybrid call in the local run saw `k1pdl=False`. The pre-wait `ids` read in `build_routing` is therefore not exercised; even if cold K1 were PDL, the `mkw_split` kernel (cz 4118) never calls `griddepcontrol.launch_dependents`, so the dependent grid starts only after the split completes and `ids_cold` is complete. The remaining pre-wait loads in the audited SASS are weights (constant) plus x only after a wait. Assessment: not a risk; if a future round enables `k1pdl` for bucket 256, revisit the `ids` read explicitly.

### Informational

4. **Local sm_120 is not the judged path.** The plain twin compiles S=4 (`mkw_gemm<2,1,128,4,…>`) and at bucket 256 its board reference falls back to `state["fallback3"]` (the a4 K1 does not fit 99 KB smem), so the local self-test reports `worst rel 3.39e-04` where the judge's sm_90a run reports `0.00e+00`. Local plumbing is still fully exercised (dispatch, rdy, graphs, WV9 ids, skewed routings), but only the judge run validates the exact S=8/sm_90a arithmetic. No action.

5. **Gain attribution.** The judged mean moved 1.79440 → 1.83292 (+2.1%). The two verify-32 shapes account for essentially all of it: `you` 428.32 → 399.36 µs (−6.8%, sliding) and 622.75 → 566.34 µs (−9.1%, full), per-shape paired ratios 1.566 → 1.740 and 1.659 → 1.866. The other ten shapes' ratios moved inside the cross-run drift of the SGLang baseline (which itself varied 1–10% on identical shapes between the two jobs), and the board WV9 configs' kernel times are unchanged (var-32 T128f 113.0 → 113.2 µs; merge_tu 10.0 → 10.0 µs). The exact-file CI overlaps the o10k CI slightly, but the independent lab run scored 1.84757×, so the expected gain is a real but modest ~+2%, concentrated in verify-32. No regression is attributable to the delta.

## Evidence

### (a) The delta is exact and regenerable

Literal diff of `cand_o11a_cz_frozen.py` vs `cand_o10k_cz_frozen.py` has exactly these regions:

- docstring: the "Round o11a" paragraph (7 added lines);
- `3639a3647,4639`: the 993-line mkw block, inserted between `_ms_moe` and the WV9 section;
- the `_layer` MoE call (cz 7808): `_ms_moe(...)` → `_ms_moe_dispatch(xm, lids, tw, state["ms"], after_k1, mch, k1pdl, plan)`;
- the `_WV9_CU` literal (cz 10025): regenerated and about 10 KB larger;
- `_wv9_ld` (cz 11443) plus its one call in `_run_wv9` (`wc[1]` → `_wv9_ld(wc[1], data)`);
- `PREP_EST_S` (cz 11807): `swv` 41 → 46 and `"mkw": 55.0`;
- `_board_route` and `_fallback_chain`: `mkw=0` added;
- `_o11_apply_adopt` (cz 4625) plus the import-time call at cz 12255;
- `prepare`: `_mkw_maybe(state, weights)` and the dead `if O11_LAB:` block.

AST diff: 416 → 451 top-level statements, with 47 named additions and 0 named removals. Added: `O11_LAB`, `O11_ADOPT`, the three `O11_LAB_*` constants, `_MKW_CUDA`, `_MKW_PYBIND`, `_MKW`, `_MKW_VARIANTS`, `_MKW_MINBS/MAXBS`, the `_mkw_*` set (`_gen_rs`, `_cap`, `_s`, `_fill_variants`, `_source`, `_vid`, `_build`, `_repack_one`, `_repack`, `_grid`, `_gemm`, `_hd`, `_table`, `_synth`, `_selftest_bucket`, `_prepare`, `_maybe`), `_ms_kw_fused`, `_ms_ms_bucket`, `_ms_moe_dispatch`, `_o11_set_var`, `_o11_apply_adopt`, `_wv9_ld`. Changed: docstring, `_layer`, `_WV9_CU`, `_run_wv9`, `PREP_EST_S`, `_board_route`, `_fallback_chain`, `prepare`. No other named statement changed; the 12 positional keys reported as "removed" are index shifts from the inserted block and the docstring (the only new unnamed top-level statement is the `_o11_apply_adopt()` call).

Regeneration (re-run during this review, CPU only):

```
python3 o14/make_o11a.py cand_o10k_frozen.py    /tmp/.../regen_plain.py --freeze --adopt mkw256,wv9t256f
python3 o14/make_o11a.py cand_o10k_cz_frozen.py /tmp/.../regen_cz.py    --freeze --adopt mkw256,wv9t256f
```

Both outputs are byte-identical to the shipped files (`cmp` clean; md5 `b1288096…` / `464c8be1…`), so the shipped files are exactly this generator's output, not a hand-edited variant.

cz vs plain: the new mkw Python block (41,248 B), `_MKW_CUDA` (24,197 B) and `_WV9_CU` (59,470 B) are byte-identical between the two files. The remaining cz/plain difference is the pre-existing cz-only build/plan path; both files are generated by the same `make_o11a.py` invocation with the same flags, so the same delta was reviewed for both. The cz file is what the judge ran, the plain one is what the local gate runs.

No new runtime I/O or environment dependence: the only `os.environ` reads are the pre-existing dev overrides (`MOE_ARCH`, `TORCH_CUDA_ARCH_LIST`); no subprocess/socket/file read of the reference or outputs; no timing branch on the result path (the budget clock is prepare-only). The mkw weight copy stays NVFP4 codes + scales (no upcast), as the rules require.

### (b) mkw port is in-layer and lossless

Template and build. `_MKW_CUDA` (cz 3657) is the r19 `moe_w4a16/r19/mkw_post.py` template: identical except one trailing newline (24,197 vs 24,198 B), with its two placeholders (`@@WGRS@@`, `@@MKW_VARIANTS@@`) substituted by `_mkw_source()` at build time — no marker reaches nvcc. `_MKW_PYBIND` is identical. `_mkw_s(8)` selects S=8 on sm_90a and S=4 on sm_120; the judge built `variants=2` and printed `#0(2, 1, 128, 8, 1, 1):187r0L #1(2, 1, 128, 8, 0, 1):187r0L`.

Repack. `_mkw_repack_one` produces the same byte count as the source rows (int32 word `[nrb,64,32,4]` = 2,048 B per 64-row group, scales 256 B) and zeroes codes only where the scale byte is zero (the identity transform, since a zero scale contributes zero). `_mkw_repack` builds a second per-expert copy of w13/w2 (`state["kw_*_q/s/nrb"]`). The judge self-test (`[mkw] prepare 38.7s buckets [256] worst rel 0.00e+00`) compares the hybrid against the board path at bs 182, 219 and 256 and is bit-exact on sm_90a; that is the strongest evidence the repack and the W128 hot path are lossless.

rdy/DF resets. `moe_combine` zeroes the 32 counters at its start, after `griddep_wait`, CTA 0 / tid<32 (cz 2750). The hybrid passes `nrdy=32` exactly when the cold entry's pdl field has a nonzero df (`df` from `kw[6]`, from the bucket-128 defaults: df=17, fl=3), and 0 otherwise. `_ms_kw_fused`'s `except` zeroes `rdy` (when not capturing a graph) and re-raises; `_mkw_prepare`'s per-bucket `except` synchronizes, zeroes and drops that bucket, and its outer `except` zeroes and returns `None`; `_mkw_maybe` skips entirely when MS/sf_fast is absent or the budget refuses. Local checks confirm the state after every path: the gate's stress stage (14 shapes × 40 graph replays) reports `rdy_bad=0`, the pair run checked `rdy==0` after every case and after 20 direct hybrid calls, and the skewed-routing checks below left `rdy 0` after the mixed, all-hot and graph cases.

SASS (fresh `o14/dump_sass.py cand_o11a_frozen.py` under the GPU lock, sm_90a):

- `mkw_gemm<2,1,128,8,false,1>`: 4,520 instructions, 5 ACQBULK, 2 EXIT, wfirst 4, exit_wait True;
- `mkw_gemm<2,1,128,8,true,1>`: 5,776 instructions, 5 ACQBULK, 2 EXIT, wfirst 4, exit_wait True;
- `mkw_split`: 160 instructions, 0 ACQBULK;
- the auditor's "SASS OK".

For each of the four pipeline waits the W loads are before it and the x loads after it (straight-line 60-instruction window); the fifth ACQBULK is the exit wait (the auditor's `exit_wait True`), and the early `@!P0 EXIT` is the tail-warp path. That is the ordering the PDL contract needs (constant weights may be prefetched; x only after the wait; the split is non-PDL).

Hybrid order and partitioning. `_ms_kw_fused` runs `mkw_split` → cold K1 (honours `k1pdl`) → `after_k1` → cold K2 (pdl) → hot K1 (mode 3) → hot K2 (mode 1) → combine. `mkw_split` writes `ids_cold = -1` for tokens whose expert is hot and leaves cold ids untouched. Hot and cold row sets are disjoint, so the hot kernels writing `inter`/`y` cannot race the cold kernels reading theirs; the combine reads all rows after both branches in stream order.

Per-T plans. `DEFAULT_PLANS[256]["mkw"] = 1` comes from `O11_ADOPT` at import (cz 4627); bucket 128 is not installed (`plan["mkw"]` absent, so `plan.get` is falsy). `_ms_moe_dispatch` picks the bucket by log-distance and requires `_MKW_MINBS[b] <= T <= _MKW_MAXBS[b]` (182..256 for 256). Local forced run (`pair_frozen.py`, mkw forced on for 256 and off for 128): T256s, T256f and T200f each made 3 hybrid calls and 0 board calls; T264f, T128f, T32f and T8f each made 0 hybrid and 3 board calls. The window is honoured on both sides, including a T just above it.

Fallbacks. `_board_route` sets `mkw=0`, and `_fallback_chain`'s two board-route entries inherit that; `SAFE_PLAN` has no mkw key; `_board_moe` (used by the cold and not-admitted warm paths) goes through `_board_route`, so it clears mkw too. `_warm_plans` tries the plan first (so a healthy warm keeps the hybrid) and replaces a bucket's plan with a board route on the cold path. `_a9_prune` only rewrites `a9_s`/`a9_f` and leaves `mkw` as it was (it is a fallback for a missing a9 module, not for mkw). No `[warm] … fallback` or `not admitted` line appears for T256 in the judge log.

Hot path coverage. The in-prepare `_mkw_synth` is uniform 8-of-256, which at 182–256 tokens leaves only ~6–8 distinct tokens per local expert — all-cold, so the self-test alone would not catch a hot-only bug. The real routing is skewed (`TASK.md`: "a few experts per layer take most tokens"), and the judge's T256 profiles show both hot kernels with real time and the cold kernels ~40% shorter. I therefore forced the missing case locally with a skewed routing (4 experts × 256 tokens hot, 28 experts × ~9 cold, 4 slots −1): `ids_cold` marks exactly the hot experts and preserves the cold ids (−1 slots 1,792 = expected), hybrid vs board rel 4.815e-04, `rdy 0`; an all-hot routing (8 distinct experts × 256) rel 5.099e-04, `rdy 0`; the mixed case under a CUDA graph rel 0.000e+00, `rdy 0`. `ALL OK`.

### (c) WV9 port

`_WV9_CU` (cz 10025) reproduces byte-for-byte from `problems/attention_decode/r11/mk_wv9src.py` + `wv9_board.cu` with the file's cfg list (`wv9_regen.cu == wv9_o11a.cu`, 59,471 B). All new behaviour is behind the new VAR bits; the board configs' code path is unchanged, and the added `int64_t` casts only matter when `var<<20` exceeds 32 bits. The consumer fence is unchanged: `if (!NOFC) fence_async_smem();` in the same place as the board source.

`_wv9_usable` adds `_cid9(c) in _WV9["cfgs"]` to the existing shape/window/TU checks. `_wv9_ld` (cz 11443) keeps plan 15136 only when both caches are < 2^31 elements; otherwise it strips bit 4096, and if that id was not compiled falls to board `c[4] & 32`, then to var 0. Unit test on the frozen module: small caches keep the plan; big caches + compiled stripped id → 11040; big caches + only board id → 32; only var 0 → 0; no LD bit → untouched. The judge takes the keep branch (cache numel is far below 2^31), and the T256f profile confirms `wv9_kernel<128,4,2,1,15136>`.

The judge's own a9 check for T256f passes with the new id: `ok k0e+00 v0e+00 h5e-03 ids0.96 out6e-03 st5e-03`. Board configs are not disturbed: T128f still runs `wv9_kernel<128,4,2,1,32>` at 113.2 µs (113.0 in o10k), the var-0 kernels at 13.4/13.1 µs (13.6/13.0), `merge_tu` 10.0 µs (10.0). The new cut is 191.7 µs vs 217.2 for var 32 on T256f (−11.7%), which is where the verify-32 gain comes from.

### (d) Prepare budget

`PREP_DEADLINE_S = 250.0`, `PREP_FAILSAFE_S = 290.0`, `_bfactor` starts at 1.35 (or 1.1× the node's measured speed if larger), and `PREP_EST_S` now carries `"mkw": 55.0` with `swv` 41 → 46.

Judge run: `[budget] mkw at 137.2s: +74.2 +18.1 reserve … -> 229.6 <= 250: ADMIT`; `[mkw] build 38.5s sm_90a variants=2`; repack + self-test to 38.7 s; `[budget] prepare done at 195.0s … builds at x0.77 of the slow-node estimates`. That is 105 s under the 300 s cap, and even the 290 s failsafe has 95 s of headroom. The 55.0 s estimate is conservative against the 38.7 s measured, so the admission test is not under-provisioned.

`_mkw_maybe` runs after the MS setup and only if `sf_fast`/`rdy` exist; `_admit("mkw")` can still refuse it; `_mkw_prepare` returns `None` on any failure, leaving `state["kw"]={}` so `_ms_moe_dispatch`'s `if kw and plan.get("mkw")` falls back to the board path (the plan's flag alone cannot select an unbuilt hybrid). No SGLang JIT compile is triggered in prepare: the log prints `[warm] marlin JIT not built: … (no compile in prepare)` twice, and the warm chain ends on the board-route MoE (the 195 s total is consistent with no 217 s Marlin build).

### (e) Author-flagged items

- **Missing `try` in `_ms_fused2` (cz 3609–3638)** — inherited, unchanged from o10k; not a risk for this run, but see Low 1. The new hybrid's own `try` covers the path the delta adds, and the judged run had no exception.
- **`_o11_lab` undefined behind `O11_LAB = False`** — dead code; the enclosing `try` catches the NameError and prints, so it cannot crash prepare; see Low 2. No behavioural effect as shipped.
- **Bucket 256 `k1pdl = False`** — intended and safe; see Low 3. The pre-wait `ids` read is not reached by a PDL cold K1, and `mkw_split` never triggers early launch anyway.

### (f) Judge logs

Self-test and admission: `[ms] dfl check … e0e+00 g0e+00` for every bucket; `[mkw] prepare 38.7s buckets [256] worst rel 0.00e+00`; the build line above.

One coverage nuance worth stating: the 13 tests top out at T=128 (the largest is batch 16 × q_len 8), so 13/13 does **not** by itself reach the mkw window (182..256). Correctness of the hybrid on the judge is established by the timed calls instead: `TASK.md` says "Every test and every timed call is checked against a reference", the scored verify-32 shapes are timed at T=256, and the exact-file run reports `status: ok`, `error: null` with the score. So the hot/cold output was checked on sm_90a during the measured run.

Routes in the profiles:

- profile 10 (verify 32 sliding): cold `moe_gemm<8,2,2,2,67110913,true,2>` 115.8 µs + `moe_gemm<8,2,2,2,67127809,false,2>` 75.7 µs, both `mkw_gemm<2,1,128,8,…>` kernels (101.5 / 82.4 µs), `moe_combine` 35.8 µs; o10k had the a4 board pair at 199.5 / 123.8 µs. The sliding attention stays `wv9_kernel<64,6,2,1,0>`.
- profile 11 (verify 32 full): `wv9_kernel<128,4,2,1,15136>` 191.7 µs (was var 32 at 217.2), the two mkw kernels (101.8 / 84.5), the cold pair (95.1 / 67.9), `merge_tu` 9.3.
- profile 9 (T128 full) still uses `wv9_kernel<128,4,2,1,32>` 113.2 µs; the other ten profiles' kernel-name multisets are unchanged from o10k.

Per-shape comparison, o10k job `50a62b8b…` vs exact-file job `9112c3e6…` (µs, `best_ns`; `x` is the profile's per-shape paired ratio):

| shape | sgl 10k | sgl 11a | you 10k | you 11a | x 10k | x 11a |
|---|---|---|---|---|---|---|
| decode 1 sliding | 172.45 | 170.86 | 80.51 | 81.06 | 2.101 | 2.071 |
| decode 1 full | 182.05 | 182.38 | 92.38 | 92.99 | 1.948 | 1.901 |
| decode 16 sliding | 260.27 | 267.44 | 138.40 | 135.62 | 1.812 | 1.773 |
| decode 16 full | 433.86 | 441.95 | 221.18 | 225.22 | 1.887 | 1.859 |
| decode 32 sliding | 250.82 | 269.10 | 157.70 | 164.77 | 1.468 | 1.467 |
| decode 32 full | 607.70 | 619.60 | 334.91 | 341.70 | 1.770 | 1.855 |
| verify 1 sliding | 261.30 | 269.86 | 111.58 | 114.50 | 2.127 | 2.132 |
| verify 1 full | 272.38 | 282.24 | 116.61 | 122.02 | 2.106 | 2.078 |
| verify 16 sliding | 504.45 | 556.50 | 282.37 | 291.84 | 1.621 | 1.695 |
| verify 16 full | 695.74 | 726.72 | 384.96 | 388.35 | 1.670 | 1.726 |
| verify 32 sliding | 710.58 | 736.94 | 428.32 | 399.36 | 1.566 | 1.740 |
| verify 32 full | 1072.64 | 1093.23 | 622.75 | 566.34 | 1.659 | 1.866 |

Only the two T256 shapes show the designed change: their absolute times drop 28.96 and 56.41 µs and their ratios gain 0.174 and 0.207, while the other ten shapes move by 0.2–4% in both directions (their ratios span −0.047..+0.085, tracking the SGLang baseline's own 1–10% drift; e.g. decode 32 full's ratio rises because its baseline rose 2% while our time also rose 2%). The 1.79440 → 1.83292 geometric-mean gain is consistent with the design (the adopt flags act only on bucket 256). Note the printed `[plans]` lines are identical between the two runs, but `_fmt_plan` does not render `mkw` or the a9 configs, so that is not evidence of no rerouting — the profile multiset is.

### (g) Local RTX 5070 Ti (sm_120)

All GPU work ran under `dev/gpurun` (lock `/tmp/okc_gpu.lock`), on the plain twin.

- `F=cand_o11a_frozen.py bash o14/gate_o11a.sh tests scored nearby stress`: tests 13/13, scored 12/12, nearby 7/7, all with graph PASS; stress 14 shapes × 40 replays, `ok-lines 14 fail-lines 0`, `rdy_bad=0` on every shape, routes as expected (`_run_wv9` for the T256 sliding verify case; the usual `_run_sl`/`_run_sl2`/`_run_wv8`/`_run_c1` routes elsewhere).
- `pair_frozen.py` (forced mkw at 256, S=4): prepare installs bucket 256 with `worst rel 3.39e-04`; baked plan `256 mkw=1`; WV9 ids for TU and BN64 are compiled; T256s/T256f/T200f hybrid (3/3/3), T264f/T128f/T32f/T8f board only; `rdy 0` and graph PASS on all seven. Direct 20× `k1pdl=True` + `after_k1` hybrid: `worst rel 2.978e-04`, `rdy_bad 0`, 20 hooks; graph replay `rel 0.000e+00`, `rdy 0`. `_wv9_ld` unit OK (keep / strip / board / var-0 / stripped / no-bit).
- `hot_check.py` (skewed routing, the case the in-prepare synth misses): mixed hot/cold rel 4.815e-04, all-hot rel 5.099e-04, mixed under a graph 0.000e+00, `rdy 0` in all three; the split marks exactly the hot experts and preserves the cold ids (`ALL OK`).
- `compute-sanitizer --tool racecheck --racecheck-report hazard --kernel-name regex=mkw` on the T256 verify case (batch 32, ctx 3000, q_len 8, full): the case PASSes under the sanitizer in 27.6 s and `RACECHECK SUMMARY: 0 hazards displayed (0 errors, 0 warnings)`. Scope: the instrumented mkw kernels (hot/cold GEMMs and split); cross-kernel disjointness is by construction (hot/cold row sets), not by the sanitizer.
- SASS audit on the frozen file (above).

Local numbers are correctness plumbing, not the judge's timing; the judge run is the authority for both correctness and speed.
