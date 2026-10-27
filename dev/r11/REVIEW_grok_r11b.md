# REVIEW grok r11_b

**Verdict: CLEAN**

No blocking issues. `dev/r11/cand_r11_b.py` (md5 `2543c8d7b04ef121db8fa597a56650bc`) is `cand_r11_a.py` plus four lines at the top of the routing-tail `kernel_fn`. Router `m = 0` returns the baseline's FP32 `F.linear` and no longer enters the bucket-1 lsk launch. Every checked `m > 0` call takes the same path as r11_a.

## 1. Diff

| check | result |
|---|---|
| bytes | `cand_r11_a.py` md5 `3856884cd0b90190286a860b16c4a2c0` (the r11_a reviewed file). `cand_r11_b.py` md5 `2543c8d7b04ef121db8fa597a56650bc`. 211546 → 211891 bytes, 4590 → 4594 lines. |
| generator | `dev/r11/mk_r11b.py` reproduced the on-disk file in memory (equal, same md5). `OLD` occurs once and is the suffix of r11_a. |
| unified diff | Four inserted lines, nothing deleted or edited. First change is line 4588. |

```4585:4594:dev/r11/cand_r11_b.py
def kernel_fn(data, state):
    x, cfg = data["x"], data["config"]
    layer = cfg["layer"]
    if layer == "router" and x.shape[0] == 0:
        # SGLang's router at m = 0 (baseline.py: <= 8 tokens -> FP32 F.linear): an empty [0, n] float32, exactly its call.
        # The old path's bucket-1 lsk launch needs m >= 1 (gridDim.y = 0 is "cuda error 1"), so m = 0 goes to the baseline.
        return F.linear(x.float(), state["router"])
    if layer == "router" or _r11_ours(layer, x.shape[0]):
        return _kernel_fn_r10(data, state)
    return F.linear(x, state[layer][: cfg["n"]])
```

That return is the router branch of `baseline.py` lines 61–62 (`x.shape[0] <= 8` → `F.linear(x.float(), state["router"])`). The new condition is only `m == 0`. Router `m >= 1` still goes to `_kernel_fn_r10`.

CUDA sources: the AST list of every string longer than 200 characters is identical (18 strings, same order). The ten strings that contain CUDA markers are identical. The only new string constants are the two `"router"` literals in the guard. Per-string md5 of the 18 long strings matches between the two files (the CUDA bodies are the `#include <cuda_runtime.h>` sources of lengths 11167, 14253, 15324, 20228 and the launch/lt strings beside them).

## 2. Router m = 0

GPU: RTX 5070 Ti, torch 2.14.1+cu130. Lock via `dev/gpurun`. Python: `.venv-judge/bin/python`. sglang is not installed, so `baseline.py` was loaded after a stub of `_bf16_gemm_dispatch_impl` that raises if called. The router branch never calls it. Weights are `reference.generate_weights(5151)`. After both prepares, `state["router"]` matched the input weight and the baseline's `state["router"]` (fp32 `[256, 8192]`, stride `(8192, 1)`).

`reference.generate_input(0, "router", 4242)` produces bf16 `[0, 8192]`, config `n = 256`. A second input was `torch.empty` of that same shape. The r10 wrapper was counted: the guard did not enter `_kernel_fn_r10`.

| mode | candidate | baseline `kernel_fn` | direct `F.linear` |
|---|---|---|---|
| eager, both inputs | fp32 `[0, 256]` cuda, stride `(256, 1)` | same shape, dtype, device, stride, bits | same |

CUDA graph capture followed `h200/replica_core.py` (`capture`: side-stream warmup 2, sync, `torch.cuda.graph`, replay, then `copy_` of a fresh empty into the static `x` and replay again). Candidate and baseline outputs matched each other and the eager baseline on both replays. Capture called r10 zero times.

PyTorch warned once: `The CUDA Graph is empty`. `F.linear` of a 0-row tensor allocates the output and launches no kernel, so the captured graph has no nodes. The same call is what `baseline.py` captures. Replay still returns the captured fp32 `[0, 256]`. No exception.

## 3. Spot checks, m > 0

Same weights. `reference.generate_input` at `m = 1, 8, 9, 33, 129, 256` for all five layers, distributions `normal` and `outliers` (60 shapes). Each candidate ran twice. Prepare tables matched (35 entries). For each shape the tail path, bucket choice, and r10-entry count matched r11_a (r10 entered once when `_r11_ours` or `layer == "router"`, otherwise not at all).

54/60 were bit-identical to r11_a (md5 of the raw bytes matched, 0 differing elements), including every non-router shape and router `m = 1, 8, 9`. Router `m = 1` is lsk `(10, 8, 0, 0)`, the launch r11_a raises on at `m = 0`. It still runs for `m = 1` and matched.

The other 6 are router `m = 33, 129, 256` in both distributions. They are the bucket-64 / bucket-256 tmap entries `('tmap', (…, 1))`, whose last field is the FP32-atomic flag. r11_a does not match itself on those shapes:

| shape | r11_a vs r11_a max abs | r11_b vs r11_a max abs | differing elems (one pair) |
|---|---|---|---|
| router m=33 normal | 7.2e-7 | 7.2e-7 | 4910 |
| router m=129 normal | 7.2e-7 | 7.2e-7 | 19793 |
| router m=256 normal | 9.5e-7 | 7.2e-7 | 37853 |
| router m=33 outliers | 2.9e-6 | 2.9e-6 | 5509 |
| router m=129 outliers | 2.4e-6 | 2.4e-6 | 18598 |
| router m=256 outliers | 1.9e-6 | 2.9e-6 | 37000 |

r11_b's own two runs also differ. The spread stays inside r11_a's run-to-run spread (the largest cross gap is 2.9e-6 against an r11_a gap of 1.9e-6 on that same shape). The guard is false for these `m`, and r10 was entered once per call. This is the pre-existing atomic reduction, not the new branch.

Limit: this GPU's prepare kept the local fallbacks (several frozen lskc/lzk/lt entries rejected, same as the r11_a review). Both candidates built the same table from the same weights, so the bitwise comparison is on that shared dispatch. The tail's `m = 0` branch does not read the table. H200 kernel identity for `m > 0` is the unchanged prefix and the unchanged CUDA sources.

## Note

**Severity: none for this delta.** The empty-graph warning on router `m = 0` is the baseline call with nothing to launch. The router tmap atomics at `m = 33, 129, 256` were already not bit-stable in r11_a.
