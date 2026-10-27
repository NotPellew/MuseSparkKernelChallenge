CLEAN — no blocker, high, or medium issues. Four low-severity notes in §10 plus two informational observations; none of them changes the expected judge result. Recommend submitting `dev/r13_hybrid/cand_r13_hybrid_frozen.py` as-is.

Independent pre-submit review of `dev/r13_hybrid/cand_r13_hybrid_frozen.py` for team NotPellew, problem `muse_bf16_proj`. I did not run `okc check`, `okc submit` or `okc withdraw`, changed no repo file except this report, and kept every log, probe and scratch artifact under `/tmp/rv13/`.

# 0. Artifact under review

```text
ff4ddc0f19ab57cd4e536f549a01ca25  dev/r13_hybrid/cand_r13_hybrid_frozen.py
bdeaa73951442ac6a8f69d8ff6821bb740664e5b6d8163b59131d1f5f24f438d  sha256
638762 bytes, 8527 lines, 71% of the 900000-byte limit
fb6958060bac55180b4e5bd698186ef2  dev/r12/cand_r12_a.py (unchanged)
```

The hybrid is the board-row r12 body (lines 29-4835) plus a 3692-line runtime (4836-8527): the v18 source embedded as one base64+zlib blob at line 4880, sha256-pinned to `111630ff...dcb44` and commit `86aff75e...b373` (`_HYB_V18_SHA`/`_HYB_COMMIT`, lines 4852-4853), the 27-entry route preset (4851), and the loader/validator/dispatcher. Nothing in r12 is edited in place: the hybrid captures `_hyb_prepare_ours = prepare` / `_hyb_kernel_ours = kernel_fn` (lines 8199-8200) before redefining `prepare` (8468) and `kernel_fn` (8519), so both r12 callables stay reachable by object.

# 1. Regeneration is byte-exact

Method: imported `dev/r13_hybrid/gen_hybrid.py` unmodified, redirected only `G.OUT_DIR` (to `/tmp/rv13/{lab,frozen_log,frozen_manual}`), and called `build()` three times.

```text
lab    -> 2ec223d26646668b62ffded11375c62b   cmp: byte-exact vs repo
frozen -> ff4ddc0f19ab57cd4e536f549a01ca25   cmp: byte-exact vs repo   (twice: adopt parsed from the lab log, and an explicit adopt list)
```

So the frozen artifact is exactly what the generator produces from the recorded lab adopt list; there is no hand edit in the file that the generator would not reproduce. The generator's own gates (commit check, zlib/base64 round trip, `py_compile`, single `from __future__`, size limit) run inside `build()` and all passed.

Diff provenance, measured with plain byte comparison:

```text
frozen lines 29-4835  ==  r12 lines 2-4808   byte-identical, 219977 bytes
frozen lines 1-28     header: provenance, MIT text, "route code below is r12 from line 2, unchanged"
frozen lines 4836-8527 hybrid runtime
from __future__       exactly 1 occurrence, line 50
```

The embedded blob decompresses to `sha256 111630ff...dcb44`, byte-identical to `submission.py` in the read-only clone `/home/yannic/okc_ext/muse-bf16-proj` (branch `solution`, clean at `86aff75e6aca72511bf9b41b6dc190bf1e763373`, `LICENSE` = MIT, Copyright (c) 2026 Nathen Fernandes). `_hyb_load` (8203-8211) re-checks that sha256 before `exec`, so a corrupted or swapped blob fails closed at prepare time.

# 2. Routing: 27 of 30 scored pairs to v18, nothing else moves

I imported the frozen module and monkeypatched `_hyb_kernel_ours` plus a fake `state["hyb_fn"]/["hyb_st"]/["hyb_m"]`, so the real dispatch code (8519-8527) decided every call:

```text
scored 30 (5 layers x m in {1,8,16,32,128,256}): 27 adopted -> V18, 3 -> OURS
  mismatches: []
  kept ours by design: (pooler,128) (pooler,256) (unpooler,128)
nearby 125 (5 layers x m in {2..7,9,12,15,17,24,31,33,48,64,65,100,127,129,200,255,257,300,512,1000}):
  non-scored that reached v18: []
input gates on an adopted pair (o,128):
  contiguous 16-byte-aligned bf16 -> V18
  base offset 4 bytes (ptr%16==4)  -> OURS
  non-contiguous view              -> OURS
  CPU tensor                       -> OURS
  float32 tensor                   -> OURS
  state without hyb_m / hyb_m={}   -> OURS
```

That matches the preset in the file and the lab log exactly, and it means the near-shape review cannot land on a v18 route: the table is an exact `(layer, x.shape[0])` lookup, not a range or a bucket.

One caveat that is *not* a defect: if v18's own per-shape guards rejected an adopted pair (different n/k, weird stride), the wrapper would still return v18's result, because v18's `kernel_fn` ends in `_bundle_base_kernel` rather than returning `None`. The failure mode is "v18's own cuBLAS/SGLang fallback", never a `None` output. The judge's `n`/`k` match the frozen `_n_for` for every scored pair (including the official unpooler slice `n=1024` at `m<=8`, `reference.py:22,39`), so this is unreachable on the scored set.

# 3. Numerics, robustness, graph replay

## 3.1 Judge evidence

Two independent official runs of this exact file, both in `dev/r13_hybrid/profiles/`:

```text
lab.6862af53d06441cf.log   [hyb-sum] ... n=27/30 ours_s=103 v18_s=66 prep=176 lab=1
frozen.3e6185f471614511     status ok  passed true  9/9 tests
                            speedup 1.5286  CI [1.5057, 1.5515]  score 3160.3 us
```

The frozen log shows all 27 preset pairs accepted under the judge's own weight draw (`cand_r13_hybrid_frozen.3e6185f471614511.log:23-50`), with the post-poison replay error printed per shape: 1.61e-3 to 1.67e-3 for the bf16 layers (official bar 1e-2, `reference.py:27`) and 2.4e-6 to 3.3e-6 for the router (bar 1e-4, `reference.py:29`). Those are the same margins the lab measured, so the weight draw does not move the error.

## 3.2 What prepare checks before adopting

Per preset pair (`_hyb_screen` 8364-8466): five input cases (`_hyb_x_cases` 8254-8270 — synthetic randn with one-hot probe rows, a row of 32s, a `bf16_max` spike, a dense 4096 fill, a smallest-normal fill) each compared against an FP64 matmul (`_hyb_ref`) with the official tolerances (`_hyb_err` 8217-8252), then a capture/NaN-smash/replay test (`_hyb_poison` 8278-8301). The spike case is the real non-finite guard: its reference is ~3.7e36 for `k=8192` (below the bf16 max), so entries stay comparable and a v18 intermediate overflow shows up as `nonfinite` instead of being excused by the overflow clause. Any exception, any `nonfinite`, any tolerance miss or any cache-looking replay drops that pair back to r12 and keeps going; a CUDA-poisoning exception stops adopting the rest of the list.

## 3.3 Local runs (r12 routes only, sm_120)

```text
dev/r5/gate_r5.py --mock          9/9 tests PASS, nearby 260 cases 0 failed, graph 0 failed, rc=0
dev/r11/replay_r11.py --mock --force-frozen --reps 2 --scored-reps 3   ALL OK (3s), rc=0
dev/r13_hybrid/stress_local.py    fails 0, rc=0
```

## 3.4 Fallback behaviour, forced three ways

Locally (sm_120, v18 cubins cannot load) I forced each failure point by monkeypatching only the loader and pretending the device is H200 (`_hyb_skip_reason` stubbed to ""), so `prepare` really attempted the arm; for the warm-up case the screen was additionally stubbed to adopt one pair.

```text
load exception   -> "[hyb] v18 arm failed (ImportError: ...); every route stays ours"  n=0/30  hyb keys=[]   9/9 cases PASS
v18 prepare exc  -> "[hyb] v18 arm failed (RuntimeError: ...); every route stays ours" n=0/30  hyb keys=[]   9/9 cases PASS
warm-up exc      -> "[hyb] v18 arm failed (RuntimeError: ...); every route stays ours" n=0/30  hyb_m=None    9/9 cases PASS
```

Informational: on the warm-up path the handler pops `hyb_m` but leaves `hyb_fn`/`hyb_st` in the state (8504-8510). Harmless, because the wrapper gates only on `hyb_m` (8519-8526); worth a one-line cleanup at most.

# 4. Rule compliance

- **No caching, no replay of stored outputs.** Nothing in the file keys outputs by `data_ptr`, shape or input content; no `lru_cache`; the v18 routes allocate their output per call, which the prepare-time poison test and the judge-time poison test both confirm for all 27 adopted shapes.
- **Nothing outside the timed call.** All compilation, weight packing, route screening and graph warm-up happen in `prepare` (8468-8510). `kernel_fn` (8519-8527) is a dict lookup, four tensor-attribute checks and one call into v18 or r12. Audit of the v18 run paths found no `.cpu()`, `.item()`, `.tolist()`, `cudaDeviceSynchronize`, `print`, `os.environ`, `subprocess`, network or file I/O; every `.cpu()`/`synchronize()` in v18 lives in prepare-time packing code.
- **No cross-call state / no atomics.** v18 has no global atomics and no lock-free counters; its split-K reduction is cluster/DSMEM with a fixed summation order, so it is deterministic run to run. r12's per-call workspaces are the `sk_slots`/`slots` design it already ships and re-zeroes per launch.
- **No lower precision.** Inputs stay BF16, accumulation is FP32, the router runs bf16 hi+lo with FP32 accumulation, which `TASK.md:99` explicitly allows. Weight packing is lossless (bit permutations, nibble packing with escapes); no weight is stored below its given precision.
- **No diagnostic work in the timed call.** No `printf`/`clock64` in any of the 40 decompressed v18 CUDA blobs; `query=`/`stats=`/`diag=` stay at their defaults at every call site in the run paths (`grep stats=` finds only the parameters), so no attribute-query or stats kernel is launched.
- **No side streams.** v18 uses `torch.cuda.current_stream` only, so graph capture sees a single stream.

# 5. Concurrency — low note

LOW, out of scope for the judge. `fork_state` (1809-1817) still advertises "one fork per CUDA stream makes concurrent calls safe", but a hybrid fork inherits `hyb_fn`/`hyb_st` by reference, and v18 keeps one 128 MB cuBLASLt workspace (`tt_lt__LT_WORKSPACE_BYTES = 128 << 20`, line 2316 of the byte-identical upstream `submission.py`) shared by its `run_lt` routes, which include the adopted `(qkv_gate,256)` and `(unpooler,256)` (`tt_lt__LT_H200_FIXED`). Two overlapping calls of an adopted shape on different streams would therefore share that workspace. The judge replays one shape at a time on one stream, and `fork_state` is not part of the official interface (`TASK.md`/`reference.py` never mention it), so there is no scored exposure — but the in-file sentence is now inaccurate for adopted pairs and should be narrowed if the file is kept as a template.

# 6. Sync, PTX and launch rules

- **No PDL.** Zero `griddepcontrol` in all 40 v18 blobs, so nothing issues `cudaGridDependencySynchronize` implicitly or uses launch-completion overlap; the "PDL only after a wait" rule is vacuous here.
- **No grid-wide synchronisation.** Zero `grid.sync`, zero `cudaLaunchCooperativeKernel`. Cluster-level `barrier.cluster` appears only in kernels launched with an explicit `cudaLaunchAttributeClusterDimension` (sizes computed at launch from the split factor), which is a legal cluster launch, not a cooperative grid. In-kernel waits are `mbarrier.try_wait.parity` spin loops and WGMMA fences, all intra-CTA/intra-cluster.
- **setmaxnreg is not live on any scored path.** `setmaxnreg` appears only in `ss_gemm` (blob 3, `__launch_bounds__(256,1)`, dec 32/64, inc 192/224) and in `projection` (blob 18, `__launch_bounds__((WG+PROD)*128,1)`, dec 40, inc 224). The judge's own per-shape profile (`cand_r13_hybrid_frozen.3e6185f471614511.txt`, profiles 0-29) names every kernel that actually ran for the 30 scored shapes: no `ss_gemm`, no `projection<...>` from blob 18. The `(o,256)` route goes to `run_v10_tune` -> `tt_v10_tune_build_rl([(256,64,5,7,1,1,1)])`, i.e. `rl_early_projection<256,64,5,7,1,1,1>`, which the judge profile confirms (profile 26) and which contains no `setmaxnreg` at all. I compiled that exact instantiation from the embedded blob with nvcc 13.4 `-arch=sm_90a`:

```text
rl_early_projection<256,64,5,7,1,1,1>  __launch_bounds__(128*TW+((PIPE&2)?128:0)) = 256
  154 registers, 0 spill stores, 0 spill loads, 2 barriers, setmaxnreg count 0
```

  Both possible setmaxnreg kernels carry `__launch_bounds__` anyway, and `dev/tools/setmaxnreg_check.sh` on the local toolchain reproduces the rule: `SETMAXREG x2` with launch bounds, silent drop without them (`C7508`).

- **TMA / mbarrier protocol in the live kernel** is standard: `mbarrier.arrive.expect_tx` immediately before each `cp.async.bulk.tensor.3d.shared::cluster.global.mbarrier::complete_tx::bytes`, `fence.mbarrier_init.release.cluster` after mbarrier init, `wgmma.fence` before each WGMMA, `mbarrier.try_wait.parity` with the phase parity tracked per stage. `ss_gemm` (not live) is the only blob with a `fence.proxy.async.shared::cta`, and it places it before the cross-CTA LDS read that needs it. No blob combines generic smem stores with TMA stores, so no missing proxy fence.
- **Deterministic, self-resetting split-K**: fixed-order float accumulation, no atomicAdd, and no counter that survives a call.

# 7. Licence and attribution

The header carries the full MIT text (lines 8-28), the upstream URL and the exact commit (line 3), the blob sha256 pin (4852), and a one-line statement of what was taken ("the whole stacked prepare and kernel_fn ... MIT. No output cache, no work outside the timed call"). Upstream `LICENSE` is MIT, Copyright (c) 2026 Nathen Fernandes; the notice is reproduced verbatim. This satisfies the attribution requirement for a derived submission.

# 8. Prepare budget and failure modes

`TASK.md:20` gives `prepare` 300 s. The judge log measures 176 s: 104 s r12 + 66 s v18 + ~6 s screening with 27 CUDA-graph captures. Headroom is 124 s (41%), and two official runs landed on the same 176 s.

Guards, in order: `_hyb_skip_reason` (8351-8357) skips v18 on non-sm_90 (and on `OKC_HYB_SKIP=1`), so a non-H200 fallback is all-r12 and still correct; `prepare:8477` skips v18 when our own prepare already took more than `_HYB_DEADLINE - 40 = 220` s; `_hyb_screen:8377` keeps the remaining shapes ours once 260 s is passed; any exception in load/prepare/screen/warm-up throws the whole arm away and keeps r12 for all 30 shapes (verified in §3.4).

LOW: `_HYB_DEADLINE` bounds only the screening loop, not v18's own `prepare` (the arm at 8479-8503, `ns["prepare"](w18)` at 8484), so a pathological v18 build could in principle push `prepare` past 300 s with no second guard. It has never been close (66 s for v18, twice), and the failure would be a build hang rather than a silent wrong answer, but if a future revision adds compile work inside v18 this is the line to re-check.

Memory: v18 clones the weights for its own packing (+~0.46 GB), the screen allocates a 512 MiB flush buffer (deleted after screening), the cuBLASLt workspace is 128 MB, and the 27 poison captures each leave a graph pool. Both official runs were comfortable; this only matters if someone reruns the file under a tight VRAM cap.

# 9. What the local sm_120 runs cannot cover

Every local run used `OKC_HYB_SKIP=1`, so v18's cubins were never loaded and all 30 shapes took the r12 path. Concretely, local evidence says nothing about: (a) the 27 v18 routes' numerical results (only the two official H200 runs cover those); (b) v18's sm_90a compile time and any toolchain drift between the judge image and my CUDA 13.4; (c) WGMMA/TMA/cluster behaviour, including the setmaxnreg decision for the two kernels that could use it (I covered that by compiling the exact instantiation and by reading the judge's per-shape profile, not by running it); (d) graph capture of v18's cuBLASLt routes; (e) H200 timing, so the 1.5286x and all per-shape ratios are taken from the judge's own logs rather than reproduced. My routing, gating, fallback and r12-side correctness results stand on their own; the v18-side claims rest on the two official runs plus static and compile-level checks.

# 10. Findings

No blocker, high or medium issue. Low-severity notes, all documentation/hygiene:

1. LOW `cand_r13_hybrid_frozen.py:1813` — `fork_state` docstring still claims stream-safety, which no longer holds for adopted pairs that share v18's 128 MB cuBLASLt workspace (§5). No scored exposure; the judge is single-stream and never calls `fork_state`.
2. LOW `cand_r13_hybrid_frozen.py:4854` + frozen mode — adoption is taken from the lab timing and is not re-timed at judge time (`_hyb_screen` only re-checks numerics and poison when `lab=False`, 8411-8426). The per-shape cushions are 0.71-0.95 (thinnest: (o,16) 0.9478, (o,128) 0.9471, (o,256) 0.9478, (unpooler,256) 0.9511), so a ~5% reversal on one shape would only trim that shape's win; the aggregate CI [1.5057, 1.5515] is far above the 1.3763x board row.
3. LOW `cand_r13_hybrid_frozen.py:8217-8252` — the screen is deliberately weaker than the official check: the worst-row probe samples every 5th row instead of every row, and the `tiny` case short-circuits to a finiteness check when the reference norm is under 1e-4. Similarly the m=1 poison case is a one-hot row, so its 0.00e+00 error only proves a fresh copy (the dense `wide`/`dense4k` cases still exercise a real dot product for those shapes). This bounds what the *screen* can catch, not what the judge measures; the judge's own full check passed on all 30 shapes in the same run.
4. LOW `cand_r13_hybrid_frozen.py:8477` — no wall-clock guard around v18's own `prepare` (§8).

Informational: (a) `hyb_fn`/`hyb_st` survive a failed arm (§3.4); (b) the file is at 71% of the 900 KB size limit, mostly the embedded blob, so a future adoption change has room but not a lot.

# 11. Recommendation

Submit. The artifact is reproducible from the generator, the routing table is exactly the 27 measured wins with no near-shape leakage, the numerical and poison gates run on the judge's own weight draw, the only v18 kernels that execute are ones the judge has already profiled and timed, and every failure path degrades to the r12 board row that already passes 9/9. The remaining risk is performance variance on individual shapes, not correctness, and the scored run's confidence interval sits well above the r12 baseline.

# Appendix: commands and logs

```text
# regeneration (gen_hybrid imported unmodified, only G.OUT_DIR redirected to /tmp/rv13)
#   build("lab")                     -> /tmp/rv13/lab/cand_r13_hybrid_lab.py            2ec223d2...
#   build("frozen", adopt from log)  -> /tmp/rv13/frozen_log/cand_r13_hybrid_frozen.py   ff4ddc0f...
#   build("frozen", explicit adopt)  -> /tmp/rv13/frozen_manual/...                      ff4ddc0f...
#   cmp each against dev/r13_hybrid/ -> all three byte-exact

# routing
OKC_MEM=8G dev/gpurun .venv-judge/bin/python /tmp/rv13/route_probe.py
OKC_MEM=8G dev/gpurun .venv-judge/bin/python /tmp/rv13/route_probe2.py

# r12-side regression
OKC_HYB_SKIP=1 dev/r5/gate_r5.py --mock
OKC_HYB_SKIP=1 dev/r11/replay_r11.py --mock --force-frozen --reps 2 --scored-reps 3
OKC_HYB_SKIP=1 dev/r13_hybrid/stress_local.py
OKC_MEM=8G dev/gpurun .venv-judge/bin/python /tmp/rv13/fallback_test.py {loadexc,prepexc,warmexc}

# setmaxnreg rule and the live (o,256) instantiation
bash dev/tools/setmaxnreg_check.sh
/usr/local/cuda-13.4/bin/nvcc -cubin -O3 -std=c++20 -arch=sm_90a -o /tmp/rv13/rl_o256.cubin /tmp/rv13/rl_o256.cu

# static audit of the 40 v18 CUDA blobs
/tmp/rv13/v18_blobs.cu  (decompressed copy; griddepcontrol/atomicAdd/grid.sync/printf/clock64/setmaxnreg greps)
```

Logs: `/tmp/rv13/logs/{gate,replay,stress}_frozen.log`. Probes: `/tmp/rv13/route_probe.py`, `/tmp/rv13/route_probe2.py`, `/tmp/rv13/fallback_test.py` (outputs quoted in §3.4). Regenerated trees: `/tmp/rv13/{lab,frozen_log,frozen_manual}`. Decompressed v18: `/tmp/rv13/v18_submission.py`, `/tmp/rv13/v18_blobs.cu`. Judge evidence: `dev/r13_hybrid/profiles/cand_r13_hybrid_{lab.6862af53d06441cf,frozen.3e6185f471614511}.{log,txt,json}`.
