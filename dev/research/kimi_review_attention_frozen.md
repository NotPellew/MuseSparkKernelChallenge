CLEAN

**Issues found:** none — no blocker, major, or minor issue was confirmed in the submitted H200 paths. I found no rule violation, correctness defect, precision reduction, graph-replay hazard, or author-machine dependency that warrants changing this frozen file.

## Rule and freeze audit

- `kernel_fn` only dispatches on `config` and page-table shape (`problems/attention_decode/cand_c1_frozen.py:1478-1576`). The tuned table is static and shape-keyed; there is no branching or allocation based on input tensor values.
- Import performs only constant setup and native compilation (`cand_c1_frozen.py:1594-1608`). The `time.time()` calls measure and print extension build time, not kernel performance, and do not select configurations (`cand_c1_frozen.py:1296-1315`). There is no sweep, benchmark, tuning loop, or output self-check/cache in this file.
- Persistent state is limited to device constants, the compiled module, hardware properties, and split counters (`cand_c1_frozen.py:318-335,1293-1315`). Outputs and partial workspaces are allocated afresh from shapes on every call (`cand_c1_frozen.py:373-386,1347-1356,1415,1470`). Nothing derived from QKV, cache contents, positions, lengths, or prior outputs is reused across calls.
- The only tensor-to-host scalar read is in `_attn_torch`, the local FA3 stand-in (`cand_c1_frozen.py:1431-1433`). It is unreachable through `kernel_fn`: without FA3, `_choice` replaces every hybrid selection with K1 (`cand_c1_frozen.py:1565-1566`); with FA3, `_run_hybrid` calls `_fa3`, not `_attn_torch` (`cand_c1_frozen.py:1452-1468`). The submitted H200 path therefore has no hidden host synchronization.
- No reference import, harness/frame inspection, monkey-patching, network access, secret/I/O access, or timing patch exists. `load_inline` is ordinary source compilation; the source is embedded and hashed with the actual device architecture (`cand_c1_frozen.py:1299-1310`). There is no local file path or prebuilt binary dependency.

## Coverage, masking, and cache-store safety

- K1 and C1 both define the cached interval as `[lo, seq)`, with `lo = max(seq - (window - 1), 0)` for sliding layers and zero for full layers (`cand_c1_frozen.py:181-195,833-840,1094-1099`). Splits use `s_lo = lo + s_id * chunk` and `s_hi = min(s_lo + chunk, seq)`, so their union is exactly the required cached interval with no gaps or overlap. C1 decode's warp subranges similarly cover each split (`cand_c1_frozen.py:838-840`).
- New positions `seq + j` are processed separately. K1 stores and attends all new K/V with `jcol <= jrow` causal masking (`cand_c1_frozen.py:51-87`). C1 stores all new rows in `new_kv8` and applies causal masks to the new tile (`cand_c1_frozen.py:552-574,993-1004,1184-1185`). Thus every query attends every required past key and exactly its permitted new keys, including itself.
- Sliding verify applies a per-query lower edge `seq + j - (window - 1)` to cached keys (`cand_c1_frozen.py:219-222,1142-1144`). Combined with the causal new-token tile, this gives exactly the 2,048-token window at every block token. Full verify masks only causally inside the new block and otherwise reads the whole context.
- Cached global reads are restricted to positions below `seq`; cache stores touch only `cache_loc` for positions `seq + j`. Consequently, other split CTAs cannot race with a store to a row they read. K1/C1 attend the new values from their on-chip tile, while the hybrid's separate pre-kernel and FA3 call are stream-ordered (`cand_c1_frozen.py:1416-1419,1451-1464`).
- Paged tails are masked before page-table/K/V loads in K1 (`cand_c1_frozen.py:108-118`), and C1's `row_of` rejects `tok >= hi` before loading (`cand_c1_frozen.py:509-513`). Score tails are masked in both implementations (`cand_c1_frozen.py:123-127,603-610,988-1006`). C1's invalid `cp.async` copies use source size zero, zero-filling the unused shared-memory rows (`cand_c1_frozen.py:450-453,674-686`). I found no unmasked tail contribution.
- The apparent partial-warp shuffle concern in C1 verify is not a defect: `pr = tid >> 3`, so `pr >> 2` equals the warp index. The condition guarding `new_kv8` is therefore warp-uniform even for L between 2 and 7 (`cand_c1_frozen.py:1124-1127`); all full-warp shuffles in `norm_rope8` have every lane active.

## Split-KV merge and CUDA-graph replay

- Every partial is written before a release-side barrier/atomic sequence. K1 uses barriers and GPU-scope `acq_rel` atomics (`cand_c1_frozen.py:261-285`); C1 uses `__threadfence()`, `__syncthreads()`, and the last-arriving-CTA test (`cand_c1_frozen.py:769-810`). Merge loads bypass stale L1 copies via `.cg`/`__ldcg` (`cand_c1_frozen.py:299-302,694-706`).
- Each active group counter is reset by its group merger, and the second-level counter is reset by the final merger (`cand_c1_frozen.py:270-285,789-810`). Empty/inactive splits have `lse = -inf` and zero output, so merges remain defined when sequence lengths change the active split count between graph replays.
- My local checks specifically varied sequence lengths under `spread=mixed` across three fresh-input replays per captured graph. All passed, including one- and two-level merges; this directly exercised counter reset rather than merely checking a single replay.

## Precision and FA3 equivalence

- Queries are rounded only to permitted FP8 E4M3 after FP32 normalization/RoPE (`cand_c1_frozen.py:205-214,847-856,1107-1116,1380-1389`). New K/V remain FP8 E4M3 in the cache, with the tensor scales applied on store and attention (`cand_c1_frozen.py:67-73,170-171,196,566-570,880,1390-1394`).
- All frozen K1 configurations have `PV_FP8 = 0` (`cand_c1_frozen.py:1490,1498-1510`). K1 therefore rounds P to FP16, converts FP8 V exactly to FP16, and accumulates PV in FP32 (`cand_c1_frozen.py:121-137`). C1 likewise packs P as FP16 and uses FP16 V with FP32 MMA accumulation (`cand_c1_frozen.py:466-479,631-669,1027-1057`). There is no reachable FP8-P or lower-precision PV path, no top-k/sparsity, and no attention-weight-based value skipping. Final outputs are BF16.
- The hybrid FA3 arguments match the baseline for Q layout, cache lengths, query offsets, causal flag, softmax scale, window, page table, scheduler metadata, and K/V descaling (`cand_c1_frozen.py:1455-1464` versus `problems/attention_decode/baseline.py:107-124`). Its only additions are explicit shape-selected `num_splits` and `pack_gqa=None`; these change scheduling, not attention coverage or precision.

## Nearby shapes, integer ranges, and H200 setup

- Page 1 and the generic page 16/64 formulas are explicit in both K1 and C1 (`cand_c1_frozen.py:110-115,509-513`). KV scales are read from tensors on every call. The hybrid supplies FA3 descales exactly as the baseline does.
- At the required 1M-context scale, token/page indices fit int32. K1 promotes physical rows to int64 before byte/element addressing (`cand_c1_frozen.py:112-115`); C1 uses `size_t` for row-byte and workspace addresses (`cand_c1_frozen.py:683-685,703,770-771,1157-1159`). I found no 32-bit byte-offset overflow path.
- The scored C1 decode configuration uses 108,560 bytes of dynamic shared memory at ST=3, within H200's opt-in capacity. Stage count is clamped from the device's actual opt-in limit (`cand_c1_frozen.py:1328-1334`), and the launcher sets the corresponding function attribute before launch (`cand_c1_frozen.py:1254-1288`). Verify shared-memory sizing also reserves the larger of its pipeline layout and final merge buffer (`cand_c1_frozen.py:1062-1068`).
- The passed H200 run built C1 in 34.8 seconds, comfortably within the run-limit budget, and its profile contains only the expected K1/C1 or pre/FA3/post kernels (`profiles/cand_c1_frozen.9b50b8b9e0a14aef.log:1-2`, `profiles/cand_c1_frozen.9b50b8b9e0a14aef.txt:25-113`). `NUM_SMS=132` affects only performance heuristics, not correctness.

## Independent local validation

Using `dev/gpurun` and `.venv-judge/bin/python` on the RTX 5070 Ti, I ran six small cases eagerly and then captured/replayed each on three fresh inputs: sliding window edges through K1; mixed-length sliding and full C1 cases; page 16 with `kv_scale=1/64`; DP heads with page 64 through K1; q_len 8 sliding edges; and q_len 4 full attention. All eager checks and all 18 graph replays passed the provided reference/cache checks. FA3 itself was not exercised locally because this GPU lacks it; the hybrid assessment above is from code equivalence plus the passed 16/16 H200 run.
