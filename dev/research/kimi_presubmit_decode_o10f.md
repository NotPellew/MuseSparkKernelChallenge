CLEAN — cz (`cand_o10f_cz_frozen.py`); CLEAN — plain (`cand_o10f_frozen.py`), subject to the pre-existing board-wide routing-tolerance risk below, which is not an o10f regression.

## Issues

No BLOCKER, MAJOR, or MINOR candidate issue was found. The o9i prepare blocker is fixed. No production change is requested.

### INFO — pre-existing held-out routing-tolerance risk; not introduced by o10f

- **Location:** `problems/decode_layer/cand_o10f_frozen.py:4643-4647` (C1's permitted E4M3 QK path), and the fixed routing rule in `problems/decode_layer/reference.py:622-630`. The same C1 source is inherited by the cz twin and by board file `cand_o8a_frozen.py`.
- **What happens:** at the already-known nearby case `B32, ctx 2000, full, page 1, kv_scale 1/64`, one seed in 30 drops a reference expert whose biased score is `3.01e-02` above the ninth-best score. The keep threshold is `0.03`, so this misses by approximately `1e-4`. E4M3 queries are allowed, but the routing check uses the unrounded reference and does not scale its threshold for query error.
- **Confirmed here:** I captured each graph once and used fresh inputs and a cold L2 flush on every replay. Plain o10f C1 had **1/30** reference failures, at the same token and margin. Board o8a independently produced the identical **1/30** result. The plain o10f local FA3 fallback control passed **0/30**. All other output checks in the requested replay matrix passed.
- **Held-out assessment:** this is a real, nonzero held-out failure risk, not merely a theoretical tolerance concern. It is narrow and shape/seed-dependent; 1/30 at this particular nearby edge is not a reliable estimate of its rate on other shapes or on H200. The supplied H200 checks passed all 13 tests and all scored shapes, and there is no evidence that o10f increases the risk over the current board. A final nearby-shape rerun can nevertheless encounter it. This is a correctness-tolerance risk, not a precision-rules violation or a disqualifying technique.
- **Fix:** none in this review, as explicitly requested.

## Scope and identity

- Plain: MD5 `ef09f70835b34d425ddeaa28e623c36e`; SHA-256 `deeb8d04775839ccf923016107acceb4741f25ae27e4f10dd9142138e2c8ce9f`.
- CZ: MD5 `7990f97308560eac0df84724f2373a38`; SHA-256 `e294245869ec47217b730928d4cf290849594fa9f697d86f42d5e579eb07e251`.
- These match the supplied identities and remained unchanged after validation. The supplied H200 results (plain check `8c369cc445424552`, 1.7238x; cz check `36c107142f704df7`, 1.7449x, both 13/13 and content-hash MATCH) were reviewed as evidence, not rerun.
- The cz/plain diff is 690 insertions and 2 deletions. Shared top-level changes are exactly `_no_lsk`, `_gemm`, `_shrink_stages`, `_fmt_choice`, and the cz `prepare` wrapper, plus the appended compression block. All attention, MoE, and plain-LSK source strings are identical between the twins.
- I did not invoke `okc`, did not read any `PRESUBMIT_*` file, and did not modify an existing candidate or other pre-existing source file. All local execution used `dev/gpurun`, `.venv-judge/bin/python`, and CUDA 13.4.

## 1. The o9i prepare blocker is fixed

The new logic at `cand_o10f_frozen.py:10498-10660` puts mandatory board-route builds first, admits each combined/optional build with remaining work reserved, admits every a9 check and warm-up bucket, and prunes missing routes to their fallback or the board route. The mandatory/combined ordering is at `:12111-12130`; LT is admitted at `:11983-11990`; warm-up fallback is at `:11163-11191`. CZ additionally reserves its build/checks and the second seven-bucket warm-up at `cand_o10f_cz_frozen.py:12896-12917`.

I ran **56 independent prepare scenarios** using the actual candidate prepare code with a virtual slow-node clock and failures raised after the full attempted build time. The matrix covered no failures, each combined build, both combined builds, every separate optional build, LT, CZ, and all optional builds failing late at x1.00/x1.12/x1.15/x1.30. The x1.00 calibration was 190.5 s for plain, consistent with the supplied 188.2 s slow-node judge measurement.

| Slow-node scale | Plain, no failure | Plain worst late-failure case | CZ, no failure | CZ worst late-failure case |
|---|---:|---:|---:|---:|
| x1.00 | 190.5 s | **225.8 s** | 219.5 s | **225.0 s** |
| x1.12 | 213.2 s | **237.3 s** | 213.2 s (CZ skipped) | **236.4 s** |
| x1.15 | 218.9 s | **243.6 s** | 218.9 s (CZ skipped) | **242.7 s** |
| x1.30 | 229.3 s | **274.1 s** | 229.3 s (CZ skipped) | **274.2 s** |

Thus the worst cases are **26.4 s below the 270 s requirement at x1.15** and **25.8 s below the 300 s limit at x1.30**. CZ's own late failure at x1.00 ends at 212.0 s and retains plain plans. At x1.12 and slower, CZ is not admitted, so it adds no time.

Separate SL2/WV8 builds are not admitted at the requested slower scales once their combined build has failed; the admission guard, rather than an unguarded late build, bounds those paths. To exercise their failure handlers explicitly, I also admitted them on a faster virtual node: late SL2 and WV8 failures at x0.85 and late WV9 at x0.50 each passed **12/12 scored cases eagerly and as fresh-input graphs**. The x1.15 combined-failure path, x1.30 all-optional-failure path, and x1.00 CZ-late-failure path also each passed **12/12** in both modes. Worst-case routes degrade to the board path; no missing module remains selected.

These are conservative slow-node timing simulations with real local route decisions and correctness checks, not measurements on a physical slow H200 node.

## 2. Source provenance and frozen selection

- `_WV9_CU` and `_MT_CU` are **byte-identical** to the CLEAN attention r10e file. Their SHA-256 values are respectively `9c57e06d4114d179f54106d7754ed47c959217585ca81c7cd5f2dbea1c0963ad` and `2d3fc0e8b6dedfe547f65e55ed4a49bc77673138461aa21f542f180f2bc21741`. `_WV9_DECL` and `_MT_DECL` also match exactly.
- WV8 differs from attention r10e only by the already-reviewed `WV8_CASE(3)` instantiation. The layer-specific C1, SL, SL2, and WV8 strings are byte-identical to o9i, whose non-prepare review was clean; they are not silently new attention implementations.
- The MoE CUDA matches r17_fe after the documented BF16 conversion of the **uninstantiated** mega/SSQ norm path. The generated host template and pybind block match after the corresponding dead-path host edit. Buckets 1/8/32/128/256 have identical table entries; bucket 16 changes only `pdl 163 -> 1` (DF off), and the layer drops the track's unused 512/1024 entries. The actual layer build has 13 GEMM variants plus two combine forms.
- The CZ source differs from the CLEAN bf16 cz7 source only by coherent volatile activation loads, PDL mode/host plumbing, and trimming to the five frozen compressed variants. Packing adds the window-position guard at `cand_o10f_cz_frozen.py:12647-12648`.
- Frozen tuning flags are off. The only layer plan selection changes are the intended LAB13 entries: T16 DF off and T32 using the table's DFL pair.

Evidence: `dev/research/kimi_o10f_source_compare.py` and `kimi_o10f_o9i_source_compare.py`.

## 3. PDL and DFL: exact SASS and forward progress

I cross-compiled the exact native sources with CUDA 13.4 and audited **100 kernel/architecture SASS bodies**:

- sm_90: 43 kernels (15 MoE, 11 LSK/boundary, 12 C1/SL2, 5 CZ).
- sm_90a: those 43 plus 14 SL/WV8/WV9/merge kernels, for 57.
- All **43 cross-architecture pairs** available on both sm_90 and sm_90a have identical instruction streams. WGMMA/WV9 is correctly treated as sm_90a-only, not falsely compiled as an sm_90 production kernel.

`dev/research/kimi_o10f_sass_audit.py` found **zero errors**. In particular:

- Every merge has one `ACQBULK`; no strong workspace load precedes it, and all `ws/wsl` loads are strong-GPU loads after it. Early reads are only gate rows, sequence lengths, and scales. The main WV8/WV9 kernels are stream-ordered, not PDL-launched, so the early gate reads are safe.
- All four DFL K1 variants emit intermediate stores before the flush barrier/fence and `REDG` release, after the PDL wait. All three DFL K2 variants have only routing IDs and static W2 prologue loads before their first poll; acquire polls use strong-GPU loads with `CCTL.IVALL`. This explicitly covers the newly selected **T32 pair** (`67110913` K1 / `67127809` K2).
- `moe_combine<true>` resets the counters with an `STG` after `ACQBULK`; its dependent `y` loads follow the wait. Non-PDL combine is a separate instantiation.
- LSK's two wait sites have only packed constant weight loads between them; activations follow the mode-1 wait. Each CZ variant has its wait at instruction 5 with **zero global loads before it**, followed by coherent activation loads. Boundary and SL/SL2 predecessor reads likewise follow their waits.
- No production `GLOBALTIMER` or `CLOCK64` instruction appeared.

The host DFL gates at `cand_o10f_frozen.py:3456-3459` and `:3568-3596` disable DF unless both selected kernels are DFL builds and the separate combine runs. `rdy` is allocated once at `:3541`, K1 triggers dependents at `:2420`, and the combine resets after its wait at `:2717-2718`. Generic-scale, shared-memory, fused-combine, and DF-off fallbacks do not leave releases pending.

Dynamic evidence agrees:

- Plain and cz each had **114/114** exact-kernel_fn graph replays with `rdy == 0` after every replay, across shared state and all requested layer shapes.
- The 40 us slow-producer DFL control completed **60/60** fresh-input, cold-L2, reference-checked replays with zero bad outputs and zero stale counters, including other layer kernels and streams.
- The no-poll negative control was caught by `_ms_df_check` (graph errors about 0.3-0.4), turned T8/T32/T128 **DF OFF**, and then passed **36/36** replays with zero counters. This confirms both the polling dependency and the safe fallback.

## 4. Compression is bit-lossless

My decoder uses only the stored planes and exception records; it does not call `_cz_decode_mirror` or reuse its decode logic. It independently reconstructs logical row/column coordinates, checks every in-window value and placeholder, expands each geometry's `[off[row], off[row+1])` records, verifies the exact exception coordinate set, and compares final BF16 bit patterns.

| Matrix | Elements | Independently checked geometries `(row tile, split)` | Exceptions | Decode mismatches | Conservative size ratio incl. setup indices |
|---|---:|---|---:|---:|---:|
| qkv_gate | 18,874,368 | (16,3), (32,4) | 2,577 | **0** | 75.422% |
| pooler | 33,554,432 | (16,2), (32,2) | 4,602 | **0** | 75.345% |
| unpooler | 33,554,432 | (32,1) | 3,353 | **0** | 75.178% |
| o (unused bonus path) | 8,388,608 | (32,2) | 964 | **0** | 75.592% |
| **Total** | **94,371,840** | all retained geometries | — | **0** | — |

Every actual compressed configuration also passed a power-of-two activation sweep over **every input column of every matrix**, with zero numerical and zero bit mismatches. Planes are `uint8`; exception values and packed exception entries retain the original BF16 bits; offsets/indices are integers, not wider floating-point weights.

Guard tests at `cand_o10f_cz_frozen.py:12632-12706` confirmed:

- forced best windows `2Q-127 = -111` and `+1` both return plain, proving both sides of the new window-position guard;
- Inf, NaN, excessive exceptions, and a fault-injected mirror mismatch return plain;
- 256 exceptions in one group work and decode exactly, while 257 reject that geometry;
- missing compressed state dispatches to the plain GEMM bit-for-bit, and `_no_lsk`/`_board_route` unwrap `lskc` to its plain fallback.

Results: `dev/research/kimi_o10f_lossless_results.json`.

## 5. Judge-like replay coverage

For each candidate separately, every case captured `kernel_fn` **once**. Every replay copied newly seeded inputs into the static tensors, negated a 256 MiB L2-flush buffer immediately before replay, synchronized, and ran full `reference.check_implementation` on that replay's outputs. No output was cached or reused.

- **38 cases x 3 replays = 114/114 PASS for plain**, and **114/114 PASS for cz**, with zero stale counters.
- Coverage includes **T = 1, 8, 16, 17, 24, 32, 33, 64, 128, 136, 200, 256, 264**, in **both full and sliding modes**, with `ctx=20000, spread=mixed, page=1`. T8 covers both decode and q_len-8 verify forms.
- Additional scored-span routes use ctx 80000 and agentic/soft inputs. Page-16/64 and `kv_scale=1/64` nearby cases are included.
- Route assertions confirm full T128/T256 TU/merge paths, T256 sliding WV9+merge_t, full T8 WV9, T128 sliding's intentional SL2 choice, T16 DF off, and T24/T32/T128 DFL where supported locally.
- The cz run exercised **all seven frozen compressed entries**. Because the local 70-SM card cannot co-resident the H200 grids, only the prepare-time `CZ_CORES` **performance** filter was disabled in memory. No source or numerical configuration changed.

The supplied H200 exact-file checks cover native scored-shape execution; I make no performance inference from these local correctness runs.

## 6. Rules and fallback audit

- CUDA-graph capture succeeds on every requested case with fresh inputs. Timed host dispatch depends on shapes, config, tensor layout, and prepared state, not host-read input values. There is no `.item()`, `.cpu()`, tensor print, or timed host synchronization. The single `_layer` stream synchronize is inside the prepare-check-only `dbg` branch (`cand_o10f_frozen.py:6760-6770`), which frozen timed state does not contain.
- Outputs and activation workspaces are freshly allocated by shape and recomputed from current inputs. Cached descriptors, geometry, inverse frequencies, packed weights, and exception records are config-/weight-derived only.
- KV caches stay FP8; queries are E4M3 or finer (FP16 where used); projection/activation dtypes remain BF16 where required. CZ is lossless and stores no wider floating-point weight copy.
- Full attention covers the whole context and sliding attention the complete 2048-token window. No sparse/top-k key route or attention-weight skipping was added.
- There is no reference import, timing/harness patch, frame or harness-I/O access, loaded-module tampering, process creation, network code, or secret access. Native extension construction is through `load_inline` only (10 call sites in plain, 11 in cz). The previously reviewed ordinary cuBLASLt `dlopen`/`dlsym` use is unchanged and does not patch a module.
- Optional modules and CZ have plain fallbacks; warm-up admission resets optional routes to the board route. `dev/research/kimi_o10f_rules_audit.py` and all fallback/replay tests passed.

## Coverage limits and evidence artifacts

Local execution used an RTX 5070 Ti / sm_120 with an 8 GB job cap. Native WGMMA and the native sm_90a multi-stage WV9 pipeline cannot execute on this card; local runs use the supplied emulation implementations. Exact sm_90/sm_90a SASS and the supplied H200 judge results cover the native production kernels at the scored shapes, but native nearby-shape correctness and performance were not independently rerun on H200.

The large T256 a4 MoE configuration exceeds local opt-in shared memory, so local T256 calls take the non-DF fallback. Its exact SASS/PDL protocol was audited, and the supplied H200 judge/prepare evidence covers it, but large-shape a4 execution and forward progress were not independently exercised here. Prepare timing is a measured-cost slow-node simulation, not a physical slow-node measurement. These are coverage limitations, not newly found source defects.

Principal independent artifacts are `dev/research/kimi_o10f_budget/` (56 scenarios), `kimi_o10f_sass/` and `kimi_o10f_sass_audit.py` (100 SASS bodies), `kimi_o10f_lossless_results.json`, `kimi_o10f_replay.py`, and the `kimi_o10f_route_edge_*.log` files. No pre-existing file was changed.
