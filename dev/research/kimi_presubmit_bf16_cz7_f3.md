CLEAN

# Independent second-opinion pre-submit review: `cand_cz7_f3.py`

## Issues

None found. There are no severity/`file:line`/fix entries because I found no losslessness, precision, correctness, CUDA-graph, race, frozenness, nearby-shape, or challenge-rule defect in the candidate.

The reviewed artifact is `dev/cz7/cand_cz7_f3.py`, SHA-256 `8abad1203a070369312708b23c07351f062ccd670f4134fae355bbec224991d5`. The supplied judge result is check `346fc3eba6b64ebb`, 9/9 at 1.336x; I did not rerun it or invoke `okc`. I did not read another model's pre-submit review. No candidate or other pre-existing file was modified.

Local execution used `dev/gpurun`, `.venv-judge/bin/python`, and CUDA 13.4 on an RTX 5070 Ti/sm_120. Local tests support correctness and graph safety, not an H200 performance claim.

## Independent losslessness proof

I used the candidate only to create the stored representation. My decoder independently expands `planes`, `q`, and the per-geometry `ent`/`off` records; it does not call or copy `_lskc_decode_mirror` or reuse the candidate's unpack logic. In particular, it independently reconstructs the logical coordinates as

```
row = 16*rb + 8*((a//2)%2) + lane//4
col = 64*chunk + 16*(lane%4) + 4*i + 2*(a//4) + a%2
high = ((code & 8) << 4) | ((code & 7) + Q)
bits = (high << 8) | exact_low_byte
```

and expands each row's absolute exception-entry range `[off[row], off[row+1])`. It checks integer BF16 bit patterns, the exact exception coordinate set, and every patched value, rather than comparing aggregate numerical error.

The real weights were generated locally with `reference.generate_weights(reference.WEIGHTS_SEED)`. Every element of every layer was decoded independently for each listed retained geometry. Every in-window plane value matched before exception patching, every placeholder matched, every record coordinate set matched, and every final bit matched.

| Layer | Elements | Exceptions | Independently decoded geometries `(row tile, split)` | Decode mismatches | Power-of-two kernel probe mismatches |
|---|---:|---:|---|---:|---:|
| qkv_gate | 18,874,368 | 2,641 | (16,3), (32,4) | 0 | 0 |
| o | 8,388,608 | 964 | (32,2) | 0 | 0 |
| pooler | 33,554,432 | 4,640 | (16,2), (32,2) | 0 | 0 |
| unpooler | 33,554,432 | 3,195 | (32,1) | 0 | 0 |

This covers **94,371,840 real BF16 weights**. The kernel probe sweep placed `x = 8*e_col` at every input column of every layer and compared output bits against `8*W[:,col]`, including exception columns. It used actual compressed CUDA configurations: qkv C138/S4, o C108/S2, pooler C108/S2, and unpooler C104/S1. Thus the test consumes the decoded values through `mma.sync...f32.bf16.bf16.f32`, not merely through the independent host decoder (`dev/cz7/cand_cz7_f3.py:2628-2631,2722-2735`). The `o` layer is not selected by the final frozen table, but its compression path was still tested as requested.

### Exhaustive finite-pattern and adversarial coverage

A 2048x2048 adversarial matrix contained:

- all **4,096** in-window BF16 patterns;
- all **61,184** finite out-of-window patterns;
- therefore every one of the **65,280 finite BF16 bit patterns**, including `+0`, `-0`, positive/negative subnormals, tiny and huge normals, and values immediately outside the exponent window.

Its 61,184 exceptions were distributed over the matrix. Independent decode from planes and records had **0/4,194,304 mismatches**, with an exact record coordinate set. Actual-kernel power-of-two probes had:

- **0 in-window bit mismatches**;
- **0 numerical mismatches over all 4,194,304 probes**;
- one sign-only direct-product difference for `-0`, explained below.

A separate cap-boundary matrix placed exactly 256 exceptions in one group. The kernel accepted that geometry and all **524,288** power-of-two probes were bit-exact. At 257 exceptions in one group, `_lskc_exc` rejected the geometry and `_lskc_geom_ok` kept the fallback, matching `dev/cz7/cand_cz7_f3.py:3061-3094,3143-3159`.

### Signed-zero clarification: not a candidate defect

For an isolated `8 * (-0)` probe, the direct BF16 product has bits `0x8000`, while the compressed kernel returns `0x0000`. I explicitly compared the complete output row against three controls:

- plain, uncompressed BF16 MMA: `0x0000`;
- the repository's FP64 `reference.ref_kernel`: `0x0000`;
- compressed kernel: `0x0000`.

Compressed, plain-MMA, and FP64-reference outputs were bitwise identical; plain MMA also differed from the direct product's zero sign. This is accumulator zero-sign behavior, not lost weight bits or reduced precision. The stored exception and independent decode preserve the original `0x8000` exactly, all numerical probes are exact, and the actual judge reference is matched bitwise. The two epilogue FMAs at `dev/cz7/cand_cz7_f3.py:2820-2826` reconstruct all nonzero exception probes exactly.

## Storage precision and size

The compressed path stores no FP32 copy of an exception or any wider floating-point weight:

- `planes` is `uint8`;
- exception source `vals` is BF16;
- each geometry entry is one `int32` containing `column << 16 | original_BF16_bits`;
- offsets are `int32` indices, and `rows`/`cols` are `int64` indices, not wider weight values;
- `neg_wa` is derived placeholder metadata, not a stored original exception value.

The relevant construction is at `dev/cz7/cand_cz7_f3.py:3028-3058,3084-3091`. The register-only widening for the exact correction is explicitly permitted.

My byte accounting includes the planes, retained BF16 exception values, all retained row/column indices, and all per-geometry entry/offset tensors for the geometries above:

| Layer | Original BF16 bytes | Compressed representation bytes, all overhead included | Ratio |
|---|---:|---:|---:|
| qkv_gate | 37,748,736 | 28,476,594 | 75.437% |
| o | 16,777,216 | 12,682,184 | 75.592% |
| pooler | 67,108,864 | 50,555,456 | 75.333% |
| unpooler | 67,108,864 | 50,447,526 | 75.173% |
| **Total** | **188,743,680** | **142,161,760** | **75.320%** |

Thus the compressed representation is **24.680% smaller overall**, after exception and index overhead. The planes alone are 141,557,760 bytes; all counted exception/index overhead totals 604,000 bytes. Separate plain-BF16 fallback state is not double-counted as part of the compressed representation.

## Fallback guards

All requested guards were exercised:

- Inf and NaN each made `_lskc_pack` return `non-finite` (`dev/cz7/cand_cz7_f3.py:3028-3031`).
- A full `prepare()` with both Inf and NaN in qkv weights retained no compressed qkv state or table entries; qkv used plain BF16 paths.
- 525 exceptions in a 512x1024 matrix exceeded the 0.1% limit and returned the plain path (`dev/cz7/cand_cz7_f3.py:3037-3040`).
- A fault-injected decode-mirror mismatch returned `decode mirror mismatch` (`dev/cz7/cand_cz7_f3.py:3049-3054`).
- The 256/257-exception per-group boundary behaved as described above.

Compression and fallback decisions depend on weights and geometry only. No activation-derived value influences packing or adoption (`dev/cz7/cand_cz7_f3.py:3022-3058,3311-3376`).

## CUDA graphs, fresh inputs, and replay matrix

The compressed launch allocates a fresh output and passes the current activation pointer on every call (`dev/cz7/cand_cz7_f3.py:3105-3116`). Its exception metadata is prepared only from weights. The main dispatch branches on shapes/config and tensor layout metadata, not input values (`dev/cz7/cand_cz7_f3.py:454-468,3122-3129`). I found no timed host synchronization, `.item()`, `.cpu()`, tensor printing, input-derived cache, or output replay.

The replay harness captured `kernel_fn` **once per shape**, then performed **100 replays per shape**. Every replay generated a newly seeded input, copied it into the captured input buffer, read a 256 MiB cold-L2 buffer, replayed the graph, synchronized, and ran the actual `reference.check_implementation`. Each shape had 67 normal and 33 outlier-input replays.

Coverage was all five layers at **m = 1, 2, 4, 8, 12, 16, 24, 32, 48**:

- **45 shapes, 4,500/4,500 reference checks passed**;
- **1,600/1,600** of those replays executed frozen compressed `lskc` entries;
- every frozen compressed entry was tested at its scored m and applicable nearby bucket boundaries;
- m=48 fallback paths were also captured and checked.

Local compressed-path median graph times were stable across nearby m:

- qkv: 45.06–49.15 us over m=1,2,4,8,12,16;
- pooler: 71.68–77.82 us over m=1,2,4,8,12,16,24,32;
- unpooler: 73.73 us at both m=12 and m=16.

Across all layers, local m=48/m=32 median time was at most 1.24x; qkv's m=48 path was faster than its local m=32 path. No nearby-shape pathological slowdown appeared. These are sm_120 measurements with raw graph overhead included, not H200 speedup estimates.

Two local-only harness accommodations are disclosed:

1. The 70-SM local GPU cannot co-resident the complete H200 grids. I relaxed only the prepare-time all-clusters co-residency **performance** filter in memory, leaving the candidate file, frozen configurations, kernels, and correctness checks unchanged. This allowed every frozen compressed entry to be exercised.
2. `dev/r5/mock_libs.py` supplied the unavailable flashinfer dependency for non-compressed unpooler m<=8 dispatch. Compressed paths used their actual native CUDA kernels. No mock is part of the candidate.

## Racecheck

Final command target: `dev/research/cz7_f3_review_race_small.py` under CUDA 13.4 `compute-sanitizer --tool racecheck`.

The driver ran 14 launches covering every unique frozen compressed variant/split combination (all eight table entries), at bucket-low and bucket-maximum m as applicable, with random rows, an exception-column probe row, and exactly 256 exceptions in one group. It exercised S=1,2,3,4, partial token tiles, the exception shared-memory staging path, and the cap boundary.

Result: `RACE_DRIVER_OK 14`, **0 hazards, 0 errors, 0 warnings**. Full log: `dev/research/cz7_f3_racecheck_small2.log`.

## Frozen-state, router, and challenge-rule audit

- Final performance-tuning flags are false: `LSK_TUNE`, `SK_TUNE`, `FIN_TUNE`, `RK_TUNE`, and `LSKC_TUNE` (`dev/cz7/cand_cz7_f3.py:822,1052,1790,2377,3394`). Every `_graph_time` call is inside a sweep guarded by one of those flags. Prepare retains only fixed-table adoption and correctness/admissibility checks; there is no import-time or prepare-time performance sweep.
- Router weights remain FP32 with the expressly allowed BF16 hi+lo representation and FP32 accumulation (`dev/cz7/cand_cz7_f3.py:388-395,491-492,2295-2309`). All 900 router replays in the requested matrix passed the tighter router and probe checks.
- Native CUDA is built through `torch.utils.cpp_extension.load_inline` (`dev/cz7/cand_cz7_f3.py:2984-3004`). I found no NVRTC or CuPy path.
- I found no timing/harness patch, harness-frame or harness-I/O access, loaded-module tampering, reference import, explicit process/network creation, or secret access. Compiler invocation is confined to the permitted `load_inline` build.
- BF16 activations and outputs retain their required types; all graph replay outputs had the exact reference shape and dtype.

## Evidence artifacts

- `dev/research/cz7_f3_review_lossless.py`
- `dev/research/cz7_f3_lossless_results.json`
- `dev/research/cz7_f3_review_replay.py`
- `dev/research/cz7_f3_replay_results.json`
- `dev/research/cz7_f3_review_race_small.py`
- `dev/research/cz7_f3_racecheck_small2.log`
- `dev/research/cz7_f3_review_zero_semantics.py`

No fix is required before submission on the evidence above.
