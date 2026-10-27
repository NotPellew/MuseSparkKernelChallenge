CLEAN

# Independent pre-submit review: `cand_r12_frozen_d.py`

Scope: only the delta from `cand_r12_frozen_c.py` (F-c12) to `cand_r12_frozen_d.py` (F-d), md5 `94581c47df3299fac5728c75ef339f17`. No blocker/high/medium/low issues found. Local testing was correctness-only on the RTX 5070 Ti (sm_120); no `okc` command was run.

## 1. Reproduction and delta

The input hashes match the brief:

```
c7ad99607c04789f5803cfa6b0616158  cand_r12_frozen_c.py
94581c47df3299fac5728c75ef339f17  cand_r12_frozen_d.py
```

I copied c and `r13/mk_robust.py` to a temporary directory, ran `python3 /tmp/kimi_attention_r12d/r13/mk_robust.py`, and compared the result with the reviewed file. Output and `cmp` status:

```
wrote cand_r12_frozen_d.py md5 94581c47df3299fac5728c75ef339f17
94581c47df3299fac5728c75ef339f17  /tmp/kimi_attention_r12d/cand_r12_frozen_d.py
cmp: exit 0 (byte-exact)
```

The 248-line unified diff contains only the header, H2 prepare self-test and its dispatch state, H3 span gate, and H4 batch cap/plumbing. No CUDA, C++, PTX, or Triton source changed. Runtime hashes of `_C1_CU`, `_SL_CU`, `_WV_CU`, `_WV8_CU`, `_WV9_CU`, and `_MT_CU` were all identical between c and d.

## 2. Scored shapes

The live route-table objects compare equal. I traced `_choice` for both files using the exact scored page-table capacities (80001/80008 at b1; 86001/86008 at b16/b32). All 12 pairs printed `SAME`; summary:

```
SCORED_ALL_SAME True route_off [] sv_hi {'n': 64}
```

The routes are unchanged: SL for sd1/sd16/sd32/fd1, C1 for fd16/fd32, WV for sv1, and WV9 for sv16/sv32/fv1/fv16/fv32. Effective upgraded WV9 configs also match: VAR 14848 for the BN64 routes and VAR 15136 for full v16/v32. Since the kernel-source hashes and `_run_*` functions are unchanged, the executed kernels are identical too.

A correct GPU cannot alter a scored route through the self-test: only a `DENY` adds `_ROUTE_OFF` (`problems/attention_decode/cand_r12_frozen_d.py:7847-7863`). Local self-test: all 15 `OK`, `off=[]`, worst rel 0.0068. Archived H200 check log `problems/attention_decode/profiles/cand_r12_frozen_d.9f588870fd924da1.log:4-20`: all 15 `OK`, `off=[]`, `sv_hi=64`, and the intact scored table. Its JSON records 16/16 and 2.1771716x, CI [2.1445140, 2.2098292].

## 3. H2 prepare self-test

- The only call is `_route_selftest()` at `problems/attention_decode/cand_r12_frozen_d.py:7918`, inside `_init`, which runs at module prepare/import (`:7925-7928`). There is no call from `kernel_fn` (`:3514-3530`).
- It uses fixed small synthetic inputs, not submission inputs (`:7835`), checks both qf8 settings (`:7847-7852`), restores `_SPAN_LO` in `finally` (`:7857-7859`), and retains only static routing decisions `_ROUTE_OFF` / `_SV_HI`. No synthetic output or actual-input-derived object is carried into `kernel_fn`.
- The work is bounded to 15 cases (`:7777-7793`). Measured prepare self-test: 0.52-0.72 s locally and 1.41 s in the archived H200 check. Independent `r12/sim_prepare12.py` output: `worst 258.2 s`, below 270 s.
- Exceptions are contained (`:7841-7856`, `:7870-7873`, `:7917-7920`). Normal local and H200 runs had no throw or OOM under the 10G local cap.
- I forced every scored shape key through `_ROUTE_OFF`, and forced the wide b48/b64 clamp, then reference-checked the fallback outputs. All 14/14 passed (`FALLBACK_ALL_OK True`). On this no-FA3 local installation these exercised C1 fallbacks; the judge's hyb fallback implementation is unchanged from the reviewed base.

## 4. H3 full-layer span

`_SPAN_HI[False]` is 1.70, while a frozen C1 entry remains capped at 1.25 (`problems/attention_decode/cand_r12_frozen_d.py:3413-3433`). `_sl_geom` still rejects configurations above device opt-in shared memory (`:3051-3091`).

Measured geometry:

| span (page rows) | H200 smem / NS / opt-in | local smem / NS / opt-in |
|---|---|---|
| 110001 | 125192 / 2 / 232448 | 67792 / 4 / 101376 |
| 130001 | 141592 / 2 / 232448 | 75992 / 4 / 101376 |
| 141001 | 149792 / 2 / 232448 | 84192 / 4 / 101376 |

The route trace shows span 141100 takes SL and 141101 returns to C1 `(640,3,16)`. At 1M the table entry is `None`; final routes are identical to c (C1 for q_len 1 and the pre-existing full-verify WV9 heuristic for q_len 8). The 1M eager and graph tests passed.

Scratch remains shape-bounded and independent of context length except C1's chunk/grid calculation (`:1766-1806`, `:7266-7269`): full-d1 SL uses 0.515625 MiB `ws` plus 0.008057 MiB `wsl`; full-v1/v16/v32 WV9 use 4.125/4.625/5.125 MiB `ws`. At agentic 130k, full-d16 uses C1 chunk 4480/grid 32/2 MiB `wso`, and full-d32 chunk 5888/grid 24/3 MiB `wso`. Even at agentic 141k their `wso` allocations are 2/4 MiB, with 48/96 counters, far below `N_COUNTERS`.

No int32/cache overflow is reachable at these sizes. Agentic b32 at 141k has 4,850,432 page rows and 620,855,296 elements per cache; b64 at agentic 50k has 440,385,536; the 1M test has 134,218,752. All are below 2^31. WV9's 32-bit-offset LD variant additionally has the explicit `< 2**31` cache-numel guard at `:7235-7243`; page-table and scratch indexing uses the existing size_t/widened paths.

## 5. H4 sliding verify through b64

The extension is dispatch-only (`problems/attention_decode/cand_r12_frozen_d.py:3467-3476`). Static WV9 workspaces are exactly `B * nsplit` slots (`:7266-7269`), and merge_t supports nsplit 2 through its `merge_t<4>` instantiation (`:7336-7387`, `:7481-7485`, `:7512-7517`). Its combine re-reads split zero with zero weight only for inactive unrolled slots, so nsplit 2 is safe.

| B | nsplit | main CTAs | ws | combine |
|---|---:|---:|---:|---|
| 40 | 3 | 120 | 3.75 MiB | merge_t<4> |
| 48 | 2 | 96 | 3.00 MiB | merge_t<4> |
| 56 | 2 | 112 | 3.50 MiB | merge_t<4> |
| 64 | 2 | 128 | 4.00 MiB | merge_t<4> |

The route trace shows b41/b48/b56/b64 newly taking WV9, b40 retaining its c route, and b65/b128 returning to exactly c's route (C1 locally; the unchanged generic fallback on the judge). Correctness and graph results are in section 8.

## 6. Sync and PTX

No kernel changed, so there is no new fence, PDL, cp.async, or in-grid-wait protocol to validate and no new cooperative-launch requirement. All six embedded CUDA source hashes are identical to the double-clean base. The newly routed merge_t still reads only gate/v_scale before `griddepcontrol.wait` and reads WS/WSL afterward (`problems/attention_decode/cand_r12_frozen_d.py:7351-7362`); WV9 fences and cp.async barriers are byte-identical.

## 7. Challenge rules

The delta adds no output cache/replay, no actual-input-derived prepare state, no timed-call host synchronization, and no precision reduction. Self-test synchronization occurs only during `_init`; `kernel_fn` only reads static route decisions. Synthetic self-test outputs are discarded. Query/KV/output precision and all kernel math are unchanged from c.

## 8. Local correctness evidence

All GPU jobs used `OKC_MEM=10G dev/gpurun timeout <seconds> .venv-judge/bin/python ...` with bytecode writing disabled.

- Harness tests, eager + two fresh-input graph replays: **32 PASS / 0 FAIL**, `ALL OK`; includes 1M full verify.
- Scored, eager + two graph replays: **24 PASS / 0 FAIL**, `ALL OK`.
- Standard nearby, eager + two graph replays: **22 PASS / 0 FAIL**, `ALL OK`.
- Forced H2 fallbacks: **14/14 PASS**.
- Expanded nearby (110k/130k full d1 and v1, 130k full d16/d32, 141000/141100 span edge, sliding verify b40/b48/b56/b64, b65), eager + two graph replays: **26 PASS / 0 FAIL**, `EXTRA ALL OK`.
- Repeated graph stress: **24 shapes, 72/72 fresh-input replays passed**, with a 256 MiB L2 flush and reference check per replay; `STRESS ALL OK shapes=24 replays=3`.
- Prepare simulation: **worst 258.2 s**.

Archived H200 exact check `9f588870fd924da1`: **16/16, 2.177x [2.145, 2.210]**; this review did not rerun it.
