# Independent second-opinion pre-submit review: `cand_r2g.py`

CLEAN

Reviewed `dev/r2/cand_r2g.py` against `submission.py`, the task/reference/checks/baseline, R2 notes, and judge profile `90e5719608d64036`. The reviewed file and `dev/r2/cand_best.py` are byte-identical (SHA-256 `a2964ed22c92fb201598ce6591c62317300842cc248a9a79d5c46a48b687f52f`). I did not read another model's pre-submit review and did not invoke `okc`.

## Issues

None found. In particular, I found no rule violation, wrong-output path, input-derived caching, unsafe graph replay state, missing cluster fallback, or nearby-shape correctness defect.

## Rule-sensitive findings

### Frozen final module state: confirmed

- `FIN_TUNE` is initialized to `True` at `dev/r2/cand_r2g.py:1599` but overwritten to `False` at `dev/r2/cand_r2g.py:1790`, before any caller can invoke `prepare()`. `LSK_TUNE=False` and `SK_TUNE=False` are final at `dev/r2/cand_r2g.py:822` and `dev/r2/cand_r2g.py:1052`.
- All `_graph_time()` calls are inside `_lsk_sweep`, `_sk_sweep`, or `_fin_sweep`. Their only call sites are guarded by those three flags at `dev/r2/cand_r2g.py:973-975`, `dev/r2/cand_r2g.py:1349-1352`, and `dev/r2/cand_r2g.py:1749-1752`. Thus no performance sweep or CUDA-event timing executes in the final `prepare()` path.
- The remaining `time.time()` uses log total preparation/build duration (`dev/r2/cand_r2g.py:385`, `dev/r2/cand_r2g.py:450`, `dev/r2/cand_r2g.py:759-774`); those durations do not select a table entry in the final state. `_prec_bad_ms()` (`dev/r2/cand_r2g.py:294-312`) measures numerical error on synthetic data, not time. Its `prec_alt` lookup depends only on `m` at `dev/r2/cand_r2g.py:460-462`.
- I imported the final module independently and observed `FIN_TUNE=False`, `LSK_TUNE=False`, `SK_TUNE=False`, `_LSK=None`, and `_TG=None`. Therefore import itself does not build LSK, initialize tinygemm, tune, or time. The exact judge log contains only frozen table/precision/warmup output, with no LSK/SK/FIN timing-sweep lines.
- The table choices are frozen constants plus hardware-capability and numerical-precision fallbacks. No table lookup uses a timing measurement made during the current judge `prepare()` or timed call.

### Weights, activations, outputs, and caching: confirmed

- BF16 weights remain BF16 in the original contiguous state and in the transposed copy (`dev/r2/cand_r2g.py:387-407`). The `wt` copy changes layout only. LSK packing is a `view`/`permute`/`contiguous` permutation (`dev/r2/cand_r2g.py:782-792`), not a precision conversion.
- The router's original FP32 weight is retained, and its BF16 `hi`/`lo` representation is constructed at `dev/r2/cand_r2g.py:388-395`; this is the expressly allowed router exception. Active router kernels accumulate in FP32. BF16 projection outputs and FP32 router outputs are selected correctly in LSK, SK, and TMA at `dev/r2/cand_r2g.py:812`, `dev/r2/cand_r2g.py:1163-1175`, and `dev/r2/cand_r2g.py:1503-1513`.
- `kernel_fn()` dispatches on layer/config, `m`, shape/layout metadata, and capture state (`dev/r2/cand_r2g.py:454-468`, `dev/r2/cand_r2g.py:850-857`, `dev/r2/cand_r2g.py:1197-1209`, `dev/r2/cand_r2g.py:1520-1533`), never on input values. I found no `.item()`, `.cpu()`, CUDA synchronization, or tensor printing in the timed call path.
- TMA's descriptor cache contains weight descriptors only (`dev/r2/cand_r2g.py:1489-1495`). The activation descriptor is constructed from the current `x` on every call at `dev/r2/cand_r2g.py:1510`. No output or other input-derived result is cached.
- I found no reference import, harness-frame access, timing patch, network use, or harness I/O in the candidate.

### CUDA-graph replay and split-K/router state: confirmed

- The only active SK entry is `qkv_gate` bucket 32, MODE 0 (`dev/r2/cand_r2g.py:1815-1817`). Partial tiles are published before an acquire/release counter increment (`dev/r2/cand_r2g.py:1106-1110`); the completing CTA performs the fixed-order FP32 reduction and resets the counter (`dev/r2/cand_r2g.py:1114-1119`). Its workspace/counters are allocated before capture (`dev/r2/cand_r2g.py:1178-1191`, `dev/r2/cand_r2g.py:1347-1374`). A missing slot during capture selects a non-allocating fallback instead (`dev/r2/cand_r2g.py:1201-1205`).
- Active TMA router entries use `ATOMIC=1`, not the dormant self-resetting `ATOMIC=2` workspace (`dev/r2/cand_r2g.py:1811-1813`). `_tma()` creates a fresh zero-filled FP32 output for these entries at `dev/r2/cand_r2g.py:1503-1506`, and the captured kernel atomically accumulates into it at `dev/r2/cand_r2g.py:1431-1432`. The zero-fill is therefore replayed before every router GEMM. Router bucket 128 uses the equivalent incumbent zero-fill plus FP32 atomics at `dev/r2/cand_r2g.py:183` and `dev/r2/cand_r2g.py:112-113`.
- Forked states receive fresh counters/workspaces, including dormant SK/TMA-AWS slots (`dev/r2/cand_r2g.py:167-174`, `dev/r2/cand_r2g.py:1779-1784`).

### Cluster occupancy and nearby shapes: confirmed

- Frozen LSK entries are admitted only after `_lsk_ok()`, the cluster occupancy check, and a real warmup launch (`dev/r2/cand_r2g.py:954-970`). For `S>1`, insufficient co-resident clusters cause `continue` before `state["table"]` is changed, preserving the incumbent. The check uses the bucket's maximum `m`, so smaller `m` values in that bucket cannot require more CTA rows. Shape/layout failures also have an incumbent fallback at `dev/r2/cand_r2g.py:850-856`.
- The exact candidate was run locally with this occupancy guard enabled on the smaller `sm_120` GPU. Several LSK cluster entries were rejected and replaced by incumbents; all 90 nearby-shape correctness cases and all 60 graph-replay cases still passed. This exercises the fallback rather than merely inspecting it.
- Requested nearby values map to direct GPU implementations: `2/4 -> bucket 8`, `12 -> 16`, `24 -> 32`, `48 -> 64`, `96 -> 128`, and `192 -> 256`. `m=300` bypasses the bucket table and uses ordinary cuBLAS for BF16 projections or the router's two-BF16-GEMM hi/lo path (`dev/r2/cand_r2g.py:224-231`, `dev/r2/cand_r2g.py:458-468`). There is no FP64/reference or other structurally drastic slow fallback.

## Targeted local evidence

All runs used `dev/gpurun` and `.venv-judge/bin/python`; no existing source file was changed.

1. **Exact candidate, real LSK kernels forced past only the local occupancy filter:** 90 cases covering every requested nearby `m`, every layer, and both normal/outlier inputs passed; 60 fresh-input CUDA-graph replay cases passed.
2. **Same gate with TMA/SK `num_stages` reduced to 2 only in memory for `sm_120` shared-memory limits:** this activated every new path kind, including small TMA `o`, TMA router bucket 32, and `qkv_gate` SK. The same 90 nearby and 60 replay cases passed. The reduction algorithm, masking, atomics, and graph-state code are unchanged by pipeline depth; the exact H200 configurations are separately covered by the passing judge profile.
3. **Exact candidate with occupancy filtering left enabled:** all 90 nearby and 60 replay cases passed using the resulting mixture of LSK and incumbent fallbacks.
4. **Direct SK replay invariant:** with the local two-stage pipeline, `qkv_gate` at `m=17,24,31,32` completed three fresh-input graph replays each. All 12 outputs passed `reference.check_implementation`, and `sum(abs(cnt)) == 0` after every replay.
5. **Exact judged artifact:** profile `90e5719608d64036` reports 9/9 correctness tests, all 30 scored shapes, and speedup `1.269875x`; its kernel profile matches the final frozen table.

Nearby-shape speed was not independently benchmarked on H200; the performance conclusion above is limited to the actual dispatch paths. Local `sm_120` runs were used for correctness, graph replay, counter hygiene, and fallback behavior, not as H200 timing evidence.
