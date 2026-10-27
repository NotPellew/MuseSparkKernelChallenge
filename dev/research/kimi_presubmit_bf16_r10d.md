CLEAN

# Independent delta pre-submit review: `cand_r10_d.py`

Reviewed artifact: `dev/r10/cand_r10_d.py`, MD5 `f74a4c3d1d069750dafb74bcd6de4be0`, SHA-256 `4e5c82ccf3893362fdeeef1b34b4e3e13ef38121a0db67fe0bb67542200ea439` (209,142 bytes). The hash was unchanged after review. The r10_c control remained MD5 `ded9848d99c32f427bbe23f660283c27`.

I did not invoke `okc`, modify any pre-existing file, or read `PRESUBMIT_*` content. Local jobs used `dev/gpurun`, `.venv-judge/bin/python`, and CUDA 13.4. Final consolidated assertions report `ALL_REVIEW_CHECKS_OK` in `dev/research/r10d_review_work/summary.log`.

## Issues

No remaining issues found.

## Previously reported findings

### MEDIUM, fixed: lzk failures now preserve the complete board path

**Locations:** `dev/r10/cand_r10_d.py:4132-4175`, `dev/r10/cand_r10_d.py:4204-4213`.

**Original problem:** r10_c retained only qkv16's lskc entry before applying lzk. An lzk build/entry failure therefore dropped seven other shapes to plain/cuBLAS incumbents instead of their cz7_f3 compressed entries.

**How confirmed fixed:** the final r10_d `LSKC_TABLE` is exactly cz7_f3's eight-entry table. With an injected `okc_lzk` build failure, r10_d's complete 35-entry dispatch table exactly matched a prepared cz7_f3 control, with zero raw-choice mismatches. Separately injecting a correctness-check failure for each of the eight lzk entries changed only the targeted shape, to the same fallback as whole-build failure. unpooler32, which has no board lskc entry, correctly retained `cublas_t`.

**Fix verified:** install the full board lskc table before `_lzk_apply()`, allowing successful lzk entries to override it and rejected entries to keep it. No further fix is needed.

### LOW, fixed: stale FP32 exception-storage comment

**Location:** `dev/r10/cand_r10_d.py:3429`.

**Original problem:** the `RECW` comment called the value slots FP32 although they hold BF16 bit patterns in the low 16 bits.

**How confirmed fixed:** the comment now says `BF16 bit pattern in the low 16 bits [64]`. Independent decoding verified the actual representation, and the corrected source cross-compiles to a byte-identical cubin/SASS.

**Fix verified:** comment-only correction; no code change is needed.

## Checks that passed

### 1. Exact delta and sm_90a compilation

The diff has two unified textual hunks covering exactly the three reported change areas (the tail comment and adjacent table insertion share one unified hunk):

- the `_LZK_SRC` `RECW` comment at :3429;
- the frozen-table tail note at :4202;
- the seven added `LSKC_TABLE` entries at :4205-4212.

AST comparison confirmed r10_d's final `LSKC_TABLE == cz7_f3.LSKC_TABLE` and `LZK_TABLE == r10_c.LZK_TABLE`. I compared all eight top-level native source assignments: `_LSK_SRC`, `_LSK_CPP`, `_LZK_SRC`, `_LZK_CPP`, `_RK_SRC`, `_RK_CPP`, `_LT_SRC`, and `_LT_DECL`. Only `_LZK_SRC` differs, and replacing its corrected comment with r10_c's old comment makes the entire source string byte-identical. Every other CUDA/C++ source string is byte-identical.

I independently compiled both `_LZK_SRC` strings with CUDA 13.4 `nvcc -std=c++17 -O3 -gencode=arch=compute_90a,code=sm_90a -cubin` and disassembled both with `cuobjdump -sass`:

- cubins are byte-identical, 210,480 bytes, SHA-256 `9bd1c22b6264dbef56fbb96d921a00b9c3b5aed083b205fa7bce7b04f8c38096`;
- SASS files are byte-identical, SHA-256 `b892b20a088219d671f720d479ea57d27a7a1d1cb14ee0eac9bcf85a9e649b74`.

Evidence: `dev/research/r10d_review_work/r10c_to_r10d.diff`, `delta_compile_results.json`, and `compile/`.

### 2. Healthy adoption and complete failure dispatch

The lskc, lzk, rk, and host-side Lt modules all built successfully. With those builds healthy, r10_c and r10_d produced identical complete 35-entry adoption tables on the same seed-778 weights. All nine final compressed choices were adopted exactly: eight lzk entries plus qkv16 lskc.

The complete adoption tables for both candidates are printed as `ADOPTION_TABLE_r10_c` and `ADOPTION_TABLE_r10_d` in `dev/research/r10d_review_work/dispatch.log` and stored in `dispatch_results.json`. The adoption-relevant subset is:

| Shape | r10_c healthy | r10_d healthy | r10_d with lzk build failure |
|---|---|---|---|
| pooler m=1 | Z2:16x1d4 | Z2:16x1d4 | C132:16x2d2e |
| pooler m=8 | Z0:16x1d2 | Z0:16x1d2 | C102:32x2d2e |
| pooler m=16 | Z5:16x1d3 | Z5:16x1d3 | C138:32x2d1e |
| pooler m=32 | Z39:32x2d1ie | Z39:32x2d1ie | C108:32x2d1 |
| qkv m=1 | Z17:16x3d2 | Z17:16x3d2 | C132:16x3d2 |
| qkv m=8 | Z17:16x3d2 | Z17:16x3d2 | C132:16x3d2 |
| qkv m=16 | C138:32x4d1 | C138:32x4d1 | C138:32x4d1 |
| unpooler m=16 | Z36:32x1d2ie | Z36:32x1d2ie | C104:32x1d2e |
| unpooler m=32 | Z39:32x1d1ie | Z39:32x1d1ie | cublas_t |

The failure column also matched cz7_f3 exactly, including every non-compressed entry not shown here. Eight individual lzk-check injections produced these same respective fallbacks, with exactly one changed table entry per injection and no collateral dispatch changes.

Evidence: `dev/research/r10d_review_work/dispatch.log` and `dispatch_results.json` (`failure_count: 0`).

### 3. Independent lossless decoding of every restored geometry

My decoder reconstructs logical coordinates directly from plane bytes and independently expands each geometry's entry/offset records. It does not call `_lskc_decode_mirror`, `_lzk_verify`, `_lzk_frag`, or the CUDA decode kernel; candidate code is used only to create the packs and geometry records being audited.

Coverage included every unique geometry needed by all eight r10_d lskc entries, including all seven newly reachable entries and qkv16 as a control:

- pooler: row block 16/split 2 and row block 32/split 2;
- qkv: row block 16/split 3 and row block 32/split 4;
- unpooler: row block 32/split 1.

Results:

- real seed-5151 and seed-1234 weights: 10 layer/geometry cases passed;
- an adversarial 16,384 x 4,096 matrix containing all 65,280 finite BF16 patterns and 61,184 out-of-window records: five geometry cases passed;
- **612,368,384 total element reconstructions**, with zero final-bit, plane, placeholder, CSR, record-coordinate, split, cap, or exception-source mismatches;
- measured storage remained losslessly below BF16, approximately 12.014–12.072 stored bits/weight including record overhead.

Evidence: `dev/research/r10d_review_work/lskc_lossless.log` and `lskc_lossless_results.json`.

### 4. Racecheck, memcheck, and synccheck

Using r10_d and an adversarial 128 x 2,048 matrix with 210 finite exceptions, I exercised all seven distinct frozen lskc configurations at every supported m among 1/8/16/32. Unsupported row/config combinations were explicitly skipped, and the driver asserted that every one of the eight table entries was tested at its actual bucket m.

Each tool completed **25 valid launches**; all outputs were finite with correct shape/dtype, relative error below 5e-3, and exact exception-probe rows:

- racecheck: **0 hazards, 0 errors, 0 warnings**;
- memcheck: **0 errors**;
- synccheck: **0 errors**.

Evidence: `dev/research/r10d_review_work/lskc_racecheck.log`, `lskc_memcheck.log`, `lskc_synccheck.log`, and the corresponding `lskc_sanitizer_*.json` files.

### 5. Judge-like fresh-input graph replays

For fresh seed-1234 weights, `kernel_fn` was captured **once per shape**, then replayed 20 times. Every replay used newly seeded inputs copied into the captured buffer, a 256 MiB cold-L2 flush, synchronization, output shape/dtype validation, and the actual `reference.check_implementation`. Every fourth replay used the outlier distribution; the others used normal inputs.

Coverage was all five layers at scored m = 1, 8, 16, 32, 128, 256 and nearby m = 2, 3, 7, 9, 15, 17, 31, 33, 64, 127, 129, 255, 257:

- normal mode: **95 shapes, 1,900/1,900 checks passed**;
- injected whole-lzk-build-failure mode: **95 shapes, 1,900/1,900 checks passed**;
- combined: **3,800/3,800 checks passed**, with no graph-capture or replay failures.

The failure-mode logs confirm that the newly restored C132/C102/C138/C108/C104 paths, plus the unpooler32 `cublas_t` incumbent, executed at the scored shapes.

Evidence: `dev/research/r10d_review_work/replay_normal.log`, `replay_normal.json`, `replay_lzk_failure.log`, and `replay_lzk_failure.json`.

### 6. Prepare time and memory

I measured r10_c and r10_d in separate processes with identical seed-1234 weights. Cold runs used fully separate Triton, native-extension, and temporary build directories; compilation is included in prepare. Warm runs used the same warm cache for both candidates.

| Prepare | r10_c | r10_d | Delta |
|---|---:|---:|---:|
| Fully cold | 49.657 s | 49.733 s | +0.076 s |
| Warm | 0.899 s | 0.957 s | +0.058 s |

The cold and warm GPU allocated/reserved memory measurements were identical:

| GPU memory | r10_c | r10_d | Delta |
|---|---:|---:|---:|
| Peak allocated during prepare | 1,460.615 MiB | 1,865.396 MiB | **+404.781 MiB** |
| Final allocated after prepare | 802.924 MiB | 799.296 MiB | **−3.628 MiB** |
| Unique state storage | 770.923 MiB | 767.294 MiB | **−3.629 MiB** |

Thus the implementer's approximately +405 MiB temporary-peak and −3.6 MiB state reports reproduce. r10_d's peak reserved memory was 2.25 GiB on the local 15.46 GiB card, and cold host peak RSS was about 1.76 GiB under the 8 GiB job cap. Prepare remains far below 300 s and memory use is reasonable.

Evidence: `dev/research/r10d_review_work/resource_cold_{c,d}.json`, `resource_warm_{c,d}.json`, their logs, and `summary.json`.

## Scope and limitations

Local execution used an RTX 5070 Ti (sm_120), not an H200. As in the r10_c review, I bypassed only the local all-clusters co-residency performance filter with an occupancy proxy so the frozen compressed entries were reachable; kernel code and correctness checks were unchanged. The frozen Lt algorithms reject on sm_120, so their execution is not new evidence here; their source is unchanged from the previously clean r10_c review.

The sm_90a cubin/SASS result is a cross-compilation check. Sanitizers and graph replays ran on sm_120. This review makes no new H200 performance claim and does not substitute for the orchestrator's separately queued exact-file judge check.

No other correctness, losslessness, graph-safety, race, frozenness, fallback, resource, or challenge-rule defect was found in this delta.
