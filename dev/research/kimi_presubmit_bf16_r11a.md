NEEDS FIX

# Independent delta pre-submit review: `cand_r11_a.py`

Reviewed artifact: `dev/r11/cand_r11_a.py`, MD5 `3856884cd0b90190286a860b16c4a2c0`, SHA-256 `8fb54717969fbff5e469d7a2e1abf422aaaac97e03b4e0ecb4483a6f32279320` (211,546 bytes). Base: `dev/r10/cand_r10_d.py`, MD5 `f74a4c3d1d069750dafb74bcd6de4be0` (209,142 bytes). Both hashes were unchanged after review.

I did not invoke `okc`, modify any pre-existing file, or read `PRESUBMIT_*` content. Local jobs used `dev/gpurun`, `.venv-judge/bin/python`, and CUDA 13.4. The consolidated assertions report `ALL_REQUESTED_REVIEW_CHECKS_COMPLETED` in `dev/research/r11a_review_work/summary.json`.

## Issues

### MEDIUM: router `m=0` crashes on the healthy lsk path instead of returning SGLang's empty FP32 output

**Locations:** `dev/r11/cand_r11_a.py:4585-4590`, with the inherited launch at `dev/r11/cand_r11_a.py:815-823` and zero grid dimension at `dev/r11/cand_r11_a.py:676`.

The new wrapper sends **every** router call to `_kernel_fn_r10`, without excluding `m=0`. On a healthy prepare, the bucket-1 router choice is lsk variant 10. At `m=0`, its launch computes `gridDim.y = 0` and raises:

```text
RuntimeError: lsk_launch (10, 8, 0, 0) m=0 n=256: cuda error 1
```

This is not SGLang's behavior. `baseline.py:61-62` takes the FP32 router path at zero tokens and returns `F.linear(x.float(), router)`, an empty FP32 tensor of shape `[0, 256]`.

**Runtime evidence:** the normal healthy run reproduced the error eagerly before graph capture. The lzk-only, Lt-only, and rk-only failure runs reproduced it too because lsk remained available. In contrast, the lsk/lskc failure and combined all-module failure runs used a fallback that returned the correct empty tensor, confirming the failing mechanism. The other four layers returned bit-identical empty BF16 outputs eagerly and through graph replay.

This does not affect any scored shape or the published 9/9 tests, all of which use positive `m`, but it violates the requested `m=0` edge behavior and the stated fallback contract. Route router `m=0` explicitly to `F.linear(x.float(), state["router"])`; keep the old router kernels for `1 <= m <= 256` and the old SGLang two-mm path above 256.

No other issue was found.

## Checks that passed

### 1. Exact delta and frozen native code

- The candidate starts with the exact 209,142 bytes of r10_d. The only addition is the 2,404-byte, 44-line routing tail.
- Running `dev/r11/mk_r11.py` to a new review-work file reproduced the candidate byte-for-byte, MD5 `3856884cd0b90190286a860b16c4a2c0`.
- AST comparison confirmed all eight final native source strings are byte-identical to r10_d: `_LSK_SRC`, `_LSK_CPP`, `_LZK_SRC`, `_LZK_CPP`, `_RK_SRC`, `_RK_CPP`, `_LT_SRC`, and `_LT_DECL`.
- The frozen tables, prepare implementation, and old `kernel_fn` are therefore unchanged. `_kernel_fn_r10` aliases the old function before the new wrapper is defined.

Evidence: `dev/research/r11a_review_work/static_results.json` and `regenerated_cand_r11_a.py`.

### 2. Routing boundaries, scored paths, and graph safety

I executed 3,005 wrapper decisions with a sentinel old path and spy `F.linear`, covering every layer at every `m` from 0 through 600. Every positive-`m` decision matched the required table, including all bucket edges and all scored shapes. Every non-router `m=0` decision used `F.linear`; router `m=0` is the issue above.

Confirmed ranges, with scored `m = 1, 8, 16, 32, 128, 256` always retaining the old path:

- qkv_gate: old route at 1..16;
- o: old route at 1..32 and 48..64;
- pooler: old route at 1..64;
- unpooler: old route at 1..32 and 64;
- router: old kernels at 1..256; above 256 the old default is SGLang's two-mm hi/lo path;
- every other non-router shape: `F.linear(x, state[layer][:n])`.

The tail reads only `layer`, `n`, and `x.shape[0]`. It contains no host synchronization, tensor-value read, or input-value-dependent branch. Every requested positive-`m` shape captured and replayed as a CUDA graph successfully.

Evidence: `dev/research/r11a_review_work/wrapper_results.json`, `normal.json`, and `normal.log`.

### 3. Baseline call, bit identity, and weight residency

`baseline.py` uses weights in `[n, k]` layout and slices the first `n` rows. The four projection weights and activations are BF16, with no bias or padding; SGLang's relevant H200 BF16 dispatch reaches `F.linear(x, W[:n])`. The router correctly remains special: FP32 `F.linear` through eight tokens and the BF16 hi/lo two-mm path above eight.

The fallback wrapper passes exactly the resident plain weight slice, not a compressed or transposed copy. Across the normal and five failure-mode runs, **864/864 baseline bit comparisons passed**, covering fallback calls eagerly and on every replay, router `m>256`, and successful empty-output controls.

All five plain weights remained resident, contiguous, in their given dtype, and bit-identical to the supplied weights. Thus the BF16 `F.linear` fallback still works when compressed representations are also in use. The tail adds no weight storage and stores nothing at a wider precision. Normal-mode unique state storage was **767.294 MiB**, matching the previously reviewed r10_d state to measurement precision; peak allocated memory during warm prepare was 2,053.396 MiB.

Evidence: `dev/research/r11a_review_work/normal.json` and the five `fail_*.json` files.

### 4. Judge-like fresh-input graph replays

Normal mode covered all five layers at every requested shape: all six scored `m` plus `2, 3, 7, 9, 15, 17, 31, 33, 47, 48, 64, 65, 96, 112, 127, 129, 192, 240, 255, 257, 300, 512` — **140 shapes**.

Each shape was captured once, then replayed with newly seeded inputs, a 256 MiB cold-L2 write before every replay, and `reference.check_implementation` on every replay. Scored shapes had six replays and nearby shapes three; every third replay used the outlier distribution. Results:

- **510/510 reference checks passed**;
- 0 graph-capture/replay failures;
- 0 routing mismatches;
- 0 baseline bit mismatches;
- all nine frozen compressed entries adopted.

Each of the five late-failure modes repeated the full 140-shape matrix with one checked replay per shape. They added **700/700 passing checks**. In total, **1,210/1,210 positive-`m` reference checks passed**. Empty outputs were checked separately by exact shape, dtype, and baseline bit identity because the FP64 relative-error checker is not meaningful on an empty tensor.

Evidence: `dev/research/r11a_review_work/normal.{log,json}`, `fail_*.{log,json}`, and `summary.json`.

### 5. Prepare time under late build failures

Each native build was made to fail after an injected delay, exercising the real fallback selection and the complete replay matrix:

| Mode | Prepare time |
|---|---:|
| Normal warm cache | 1.226 s |
| lzk failure after 20 s | 20.945 s |
| Lt failure after 20 s | 21.541 s |
| lsk/lskc failure after 20 s | 21.114 s |
| rk failure after 20 s | 20.990 s |
| All four, 30 s delay each | **120.788 s** |

Every prepare was far below 300 s, and all positive-`m` fallbacks passed. The routing tail adds no build or prepare work. The supplied exact-file H200 check `0554e68584044bad` independently reported 102 s, 9/9 tests, and 1.363x; I did not rerun it.

## Scope and limitations

Local execution used an RTX 5070 Ti (sm_120), not an H200. For the normal run, I bypassed only the local all-clusters co-residency performance filter with an occupancy proxy so all frozen compressed entries were reachable; kernel code and correctness checks were unchanged. The frozen Lt algorithms reject on sm_120, so their execution is not new evidence here; their source is byte-identical to the clean r10_d base and the exact-file H200 result is listed above.

The empty-router defect is reproduced on the same unchanged lsk source used by the healthy table. No new H200 performance claim is made. All requested review checks were completed before this report was written.
