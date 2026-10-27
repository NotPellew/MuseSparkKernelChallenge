# REVIEW grok r11_a

**Verdict: CLEAN**

No blocking issues. `dev/r11/cand_r11_a.py` is `dev/r10/cand_r10_d.py` byte for byte, plus the routing tail at lines 4549–4590. Scored `m` and the router take the old `kernel_fn`. Every other projection `m` is either in the lab ranges or `F.linear(x, W[:n])`. Local judge-like replays passed. Prepare does no new tuning, and a late build failure stays far under 300 s.

## 1. Diff

| check | result |
|---|---|
| prefix | `cand_r11_a.py` startswith `cand_r10_d.py` (209142 bytes, md5 `f74a4c3d1d069750dafb74bcd6de4be0`). First differing byte is the tail. |
| tail | 2404 bytes, lines 4549–4590. `python3 dev/r11/mk_r11.py` reproduces the candidate byte for byte (md5 `3856884cd0b90190286a860b16c4a2c0`, 4590 lines). |
| CUDA sources | AST multiset of CUDA-like string constants is equal (6 strings). Multiset of every string longer than 200 characters is equal. The tail contains no CUDA source. |

`_kernel_fn_r10 = kernel_fn` (line 4573) binds the only earlier `kernel_fn` (line 460). Later stages replace `_run`, which that function looks up at call time, so the old path is the fully wrapped r10 dispatch. `prepare` does not call `kernel_fn` (0 calls during the local prepare).

## 2. Routing tail

```4585:4590:dev/r11/cand_r11_a.py
def kernel_fn(data, state):
    x, cfg = data["x"], data["config"]
    layer = cfg["layer"]
    if layer == "router" or _r11_ours(layer, x.shape[0]):
        return _kernel_fn_r10(data, state)
    return F.linear(x, state[layer][: cfg["n"]])
```

`_r11_ours` (lines 4576–4582) is true for `m in SCORED_M = (1, 8, 16, 32, 128, 256)` and for inclusive `R11_OURS` ranges (lines 4565–4571): qkv_gate 1..16, o 1..32 and 48..64, pooler 1..64, unpooler 1..32 and 64, router 1..256. The `layer == "router"` short-circuit sends every router `m`, including 0 and `m > 256`, to the old kernel.

Independent decision check for all five layers and `m = 0..512`: 0 mismatches with that rule. Boundaries that the runtime then executed:

| m | qkv_gate | o | pooler | unpooler | router |
|---|---|---|---|---|---|
| 16 / 17 | old / F.linear | old / old | old / old | old / old | old |
| 31 / 32 | F.linear / old (32 is scored) | old / old | old / old | old / old | old |
| 47 / 48 | F.linear | F.linear / old | old | F.linear | old |
| 64 / 65 | F.linear | old / F.linear | old / F.linear | old / F.linear | old |
| 128 / 129 | old / F.linear | old / F.linear | old / F.linear | old / F.linear | old |
| 256 / 257 | old / F.linear | old / F.linear | old / F.linear | old / F.linear | old / old |

`m > 256` on a projection is `F.linear`. Router `m > 256` stays on the old kernel, whose `_default_choice` (lines 230–236) is `two_mm` once `m > 128`. That is SGLang's router path in `baseline.py` lines 61–65, not `F.linear` on the FP32 weight. Eager outputs at router `m = 257, 300, 512, 1000` were bit-identical to that two-mm.

Host sync and value-dependent control: the tail has no `.item()`, `.cpu()`, `.numpy()`, `synchronize`, or `print`. The branch reads `config["layer"]` and `x.shape[0]` only. Both branches captured as CUDA graphs for every shape below (capture raises if the region syncs).

Frozen: final flags are `LSK_TUNE = False`, `SK_TUNE = False`, `FIN_TUNE = False` (the earlier `True` is overwritten), `RK_TUNE = False`, `LSKC_TUNE = False`. The tail does not touch `prepare`.

## 3. `F.linear(x, W[:n])` vs SGLang

`baseline.py` lines 59–60 call `_bf16_gemm_dispatch_impl(x, state[layer][: config["n"]], None)` on the contiguous given weight. `prepare` in the candidate (line 393) stores that same contiguous copy. The tail slices `state[layer][: cfg["n"]]`, and `cfg["n"]` is `config["n"]`, which `reference.out_features` sets to the unpooler's first 1024 rows only for `m <= 8`. Those unpooler `m` are on the old path. Every unpooler `m` that actually takes `F.linear` uses the full 8192-row weight.

`reference.py` lines 72–76 define the checked value as `x.double() @ W[:n].double().T`. `F.linear` on a `[n, k]` BF16 weight is that product. sglang is not installed in `.venv-judge`, so `_bf16_gemm_dispatch_impl` was not imported here. `dev/tough/PLAN.md` lines 8–9 and `problems/prefill_layer/PLAN.md` line 10 record that on H200 the dispatch falls through to `F.linear` (flashinfer split-k is SM100-only; `hopper_bf16_gemv` is the flag-gated `m = 1` backend). No `F.linear` route in this tail has `m = 1`. Local check at `m = 33` on all four projections: `F.linear(x, W[:n])` was bit-identical to `x @ W[:n].T`, and every `F.linear`-routed replay was bit-identical to `F.linear`.

The resident tensor is the given weight: after prepare, each `state[layer]` matched the input dtype, shape, and values (BF16 projections, FP32 router). The slice is the leading rows, never a wider matrix. That is the storage `TASK.md` allows.

The router never takes this `F.linear` call. `m <= 8` stays on the old kernel; `m > 8` stays on the old kernel, which is the hi/lo two-mm above 256.

## 4. Replays

GPU: RTX 5070 Ti, sm_120. Lock via `dev/gpurun`. Python: `.venv-judge/bin/python`. `CUDA_HOME=/usr/local/cuda-13.4`. Script: `/tmp/grok_rev_r11a/replay.py` (removed after this review). One prepare, then for every layer and every requested `m`, plus judge `m` 5, 130, and 1000:

- eager route check (old path iff `_kernel_fn_r10` is entered once; `F.linear` path bit-identical to `F.linear`)
- CUDA graph after two side-stream warmups
- 3 replays, fresh `generate_input` (last replay outliers; the three judge outlier cases also on the first), cold L2 (read of a 256 MiB buffer), `reference.check_implementation` on every replay

155 shapes, 465 replays, 0 bad, 0 route mismatches, 0 graph failures. That covers the nine judge tests, including outliers at router `m = 9`, qkv_gate `m = 512`, and unpooler `m = 1000`.

`m = 0`: qkv_gate, o, pooler, and unpooler return `[0, n]`, finite, bit-identical to `F.linear`, and capture. Router `m = 0` raises. See the note below.

Limit: this GPU's prepare adopted the local fallbacks (lt rejected; several lskc/lzk entries not co-resident). The tail's choice of old vs `F.linear` does not depend on that table. H200 kernel identity for the old path is the byte-identical prefix.

## 5. Prepare and late build failure

Local cached prepare: 1.2 s, `[prepare] 1.2s`, and `kernel_fn` was not called. The H200 exact-file check cited for this file is 102 s, and the tail adds no prepare work.

Each `load_inline` (`okc_lskc`, `okc_rk`, `okc_lzk`, `okc_lt_*`) is attempted once and the exception is stored (`_lsk_build` / `_rk_build` / `_lzk_build` / `_lt_module`). The live plain-lsk builder was replaced at import by the lskc builder, so a failure is one `okc_lskc` attempt, not two. Sweeps stay off (`*_TUNE` final values above), so a failed build does not enter `RK_BUDGET_S` / `LSKC_BUDGET_S` / `FIN_BUDGET_S`.

Injected late failure (sleep 8 s, then `RuntimeError`), then the nine judge cases plus the range edges, one cold-L2 graph replay and a reference check each:

| mode | builds that failed | prepare | replays |
|---|---|---|---|
| all four | okc_lskc, okc_rk, okc_lzk, okc_lt_cc06249688cf | 32.7 s | 0 bad |
| lt only, other three real | okc_lt_cc06249688cf | 9.0 s | 0 bad |

Both are well under 300 s. A real nvcc error costs one compile attempt per module, the same order as a successful prepare of this prefix, because nothing retries.

## Note (not a fix for this delta)

**Severity: low, pre-existing, not a submit blocker.** Router `m = 0` raises `RuntimeError: lsk_launch (10, 8, 0, 0) m=0 n=256: cuda error 1` at `dev/r11/cand_r11_a.py:822`.

Confirmed on this GPU: the tail's router short-circuit (line 4588) calls `_kernel_fn_r10`. `m = 0` rounds up to bucket 1 (line 464), whose entry here is lsk `(10, 8, 0, 0)`. `_lsk_ok` (lines 806–812) accepts `m = 0` (`m <= LSK_MAX_ROWS * nb * 8`, no `m >= 1` guard), and `_lsk_run` launches it. The same function and the same lines are in the r10 prefix, so r10 raises the same way. The judge list and `TASK.md` shapes are all `m >= 1`. Non-router `m = 0` is the new `F.linear` path and passed.

Fix, only if empty batches must be accepted: in the tail, return an empty `[0, n]` tensor when `x.shape[0] == 0` before calling `_kernel_fn_r10`, or reject `m < 1` in `_lsk_ok` so the old kernel falls through to `_default_choice`. Not required for the scored file.
