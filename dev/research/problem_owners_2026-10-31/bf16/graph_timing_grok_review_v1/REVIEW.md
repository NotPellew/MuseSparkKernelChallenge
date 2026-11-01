# graph_timing_v1 independent exact review

Reviewer area: `dev/research/problem_owners_2026-10-31/bf16/graph_timing_grok_review_v1/` and `dev/kb/bf16_graph_timing_grok_review_v1_20261101.md`.

The target tree was not modified. Neither packet is READY. This is not a hardware qualification, not a speed result, and not serving or scored acceptance. One clean exact review plus the owner final is the bounded H200 TEST_FIRST bar. Root still owns the container-wide deadline and whether to release the run.

| Packet | Verdict |
| --- | --- |
| I1 | **SCOPED_PASS_FOR_BOUNDED_TIMING_TEST** |
| I2 | **SCOPED_PASS_FOR_BOUNDED_TIMING_TEST** |

No High or Medium code, geometry, semantic, or provenance blocker. One Low descriptive-column correction is shared and does not change a gate.

## Pins

Recorded in `pin_before.json` before this text existed, and rechecked in `pin_after.json` after it.

| Packet | Manifest MD5 | Manifest SHA256 | Payloads | Mismatches |
| --- | --- | --- | --- | --- |
| I1 | `0cfcaa84f717c065bb50b3d6002886bb` | `19746972fc6a8c3be71a86c2f7e582228dacda6232c0a5b09a9d1a14a85f826c` | 38 | 0 |
| I2 | `7f42f99562501863d2b99414d6bcd200` | `02b6d4fc4658af71717139c79f6507fa372749583a0b5dd3a6d205c28a284087` | 36 | 0 |

Target tree: 21 files, tree SHA256 `b2ee1d7667c105b6166c65cd45f7d93769f3cee1c2e80f0218b1afa84508bdd6`. `I1/ONCE.json` and `I2/ONCE.json` were absent before and after. Both fetched binaries matched the prereg pins: I1 `9232dd547799b639414e0affa0c51134129de47d8dc029fb7b5b63e05bfd5a1e` (315896 bytes), I2 `05a3d978cfe6f4cccb158202129a2ef4b24f2cfc24f328f57c12f25da18265f7` (337888 bytes). Inspect printed the same manifest SHA256 values and created no output directory.

## What was executed

Two `dev/gpurun` jobs, `OKC_MEM=1G`, `OKC_NOLOCK=1`, `OKC_SKIP_STALE_LOCK_CLEANUP=1`, `MAX_JOBS=1`, `PYTHONDONTWRITEBYTECODE=1`, private disk `TMPDIR` / `TORCH_EXTENSIONS_DIR` / `CUDA_CACHE_PATH` under this review's `.cache/`. No HOME change. Torch, numpy, native loads, compiler, GPU, H200, SSH, queue, and git calls: 0. Target mtime set was unchanged after each job.

1. `/usr/bin/python3` 3.14.4, `probes/independent_probe.py`, 2026-11-01T02:22:47Z to 2026-11-01T02:22:49Z. Raw log: `probes/probe_result.json`.
2. `.venv-judge/bin/python3` 3.12.14, `probes/py312_receipt.py`, finished 2026-11-01T02:28:47Z. Raw log: `probes/py312_receipt_result.json`. Kept write: `probes/py312_i1_receipt_attempt.json` (1393 bytes). Synthetic sqlite: `probes/py312_synthetic_profile.sqlite`.

Author `test_source.py`: 11 tests, rc 0, 1.307s on 3.14.4 and 1.467s on 3.12.14. Stdout: `SYNTHETIC_STDLIB_CONTROLS_ONLY; no CUDA/native/accuracy/timing evidence`. Those tests and the synthetic sqlite do not establish CUDA.

CLI, all through the real `entry.py` / `seal.py` / `analyze.py` files:

- Missing arguments: rc 2, usage on stderr.
- `--inspect` I1 and I2 with the pinned seal MD5 and the fetched binary: rc 0, `INSPECT_ONLY`, `no_native_load` true, schedule warm A then the six A/B/AA permutations then profile A,B,B,A, caps summing to host 2520, counts workers 23 / warm 1 / clean 18 / profile 4 / export 4 / analysis 1 / clock_commands 90 / p4_loggers 22. Output directory not created. ONCE absent.
- `--inspect` with seal MD5 `0`*32: rc 3, stdout `I1 GRAPH_TIMING VERDICT INVALID RuntimeError`, output directory not created.
- `seal.py --packet I1` and `I2`: `FileExistsError` on `MANIFEST.sha256` `open('x')`. Manifest SHA256 unchanged.
- `analyze.py` with seal MD5 `bad`: rc 3, `analysis.invalid.json` verdict INVALID error `manifest_md5`.

## I1

`plan.source_bundle()` equals header `TINY_O_SOURCE_SHA256` and prereg `2ce16cb049210bc15a9cf130a0a98141d81cafd9fca9c7959254dde64482a6c0`. A fake `Backend` through real `prepare_o` / `require_primary` (not CUDA):

| Arm | Mode | Symbol | Grid | Block | smem | Fallback |
| --- | --- | --- | --- | --- | --- | --- |
| A, AA | 0 | `bf16_tiny_o_mma_raw` | [128,1,1] | [128,1,1] | 0 | false |
| B | 1 | `bf16_tiny_o_simt_raw` | [128,1,1] | [256,1,1] | 0 | false |

Those match `I1/prereg.json` and `prepared_v2/binding.cpp` `describe()` (`kernel_pointer` uint64, grid/block `py::make_tuple`). `worker.py:58` listifies geometry only. `path['context']` and descriptor `grid` / `block` stay tuples. `plan.py` requires the pointer and context members to be Python `int`.

Judge CPython 3.12.14 `json/encoder.py` encodes with `if isinstance(value, (list, tuple)):`. `json.dumps({"t": (1, 2)})` returned `{"t": [1, 2]}`. `core.write` of the worker receipt shape, including those tuples, did not raise. `json.dumps(path)` as in `worker.py:121` encoded `context` as an array and kept symbol `bf16_tiny_o_mma_raw`. The same dump succeeded on 3.14.4. The H200 timing host's recovered builds use Python 3.12 (`/usr/include/python3.12`, `/opt/sglang/lib/python3.12`). This receipt is portable to that stdlib. The author tests never dumped a real `require_primary` object; this probe did, with a fabricated backend.

`worker.py:46-63` calls `plan.prepare_o`, `require_primary`, checks `binary_version >= 90`, and launches `plan.kernel_fn` (one full op). `validate_path` (`core.py:82-86`) then checks mode, m, format, `fallback is False`, geometry, and symbol against the prereg. The I1 symbol comes from the plan, then the contract check. Mapped executable inode plus, when a pointer exists, the host pointer inside an executable mapping (`worker.py:12-27`). That is on-disk bytes plus mapped inode plus source stamp. Driver-loaded SASS stays unauthenticated, which the receipt field says.

## I2

`emit.generate()` with no `--emit`: `cuda_sha256` `d54e66441272ba64fbfe37ca65f9da56d123d151e0fcad5e3ffc1c79b38084e8`, 26872 bytes, `reverse_bytes_equal` true, `native_compiler_calls` 0, equal to `generated/i2_o8.cu` and to prereg. Escape accounting measured against `sidecar.sizes`: compact `(2*4096+entries)*4` is 32768 / 32772 / 32896 for 0 / 1 / 32 entries; fixed `4096*32*4` is 524288. `from_groups` of 4096 groups of `[1]` has `words[4096] == 4096`. `worker.py:82-88` uses that same request formula and masks int32 with `& 0xffffffff`.

Launch geometry in prereg, both modes: grid [512,1,1], block [256,1,1], dynamic smem 4096. Layout field `geometry [1,1,8,2,1]` is the codec parameter list, not the launch grid. `worker.py:69-76` copies `require_primary`, sets mode from the adapter, and sets the symbol string from the contract. `validate_path` then compares that string to the same contract, so the clean-path symbol text is not an independent observation. The discriminating clean gates are adapter mode, `generated_cuda_sha256` stamp (`worker.py:105-106`), mapped inode, and query 2 `> 0` (`worker.py:76`). Query 2 is the attribute word `numRegs*1000+min(local,999)` and returns before launch. It is a real ABI probe and a weak geometry probe. Profile geometry is the later nsys check.

`analyze.target` (`analyze.py:17-18`) strips spaces and a leading `void`. Spaced demangled names with trailing `false` and `true` matched their own contract symbols and not each other. An alternate bool spelling fails that test closed. Whether this nsys build demangles the bool as `true`/`false` is a runtime unknown.

`binding` context and pointers are `list()` (`worker.py:72`). I2 receipts do not carry the I1 pybind tuples.

## Shared gates

`core.schedule` (`core.py:70-75`): warm A at block -1, then six permutations of (A, B, AA), then profile A, B, B, A. `mode` is `int(arm=='B')`, so AA matches A. Count check is 23.

Seeds (`worker.py:110-114`): W seed 5151 on its own generator. X seed is `x_seed_base + block` on clean (I1 base 771101, I2 base 771201) and `x_seed_base + 100` on every profile. Warm uses `max(block, 0)`, so it reuses clean block 0's X and is excluded from the CI. `clean_summary` (`core.py:118-136`) requires one W, X, payload, tables, and layout hash per block. Official `reference.check_implementation` four phases: eager, poisoned graph, changed graph, final graph (`worker.py:124-169`). Changed input is in-place `x.zero_(); x[0,15]=8` on the captured storage. No checker fallback: `require_primary` rejects fallback and `validate_path` requires `fallback is False`.

Capture warmup is the side stream, then one graph of one `kernel_fn`. Poison `out.fill_(nan)` is outside the profiler range. The timed loop (`worker.py:156-165`) queues `flush.add_(1)` and then records the start event, so the flush is outside gross graph elapsed time. Samples are `elapsed_time` in microseconds. No 4 µs subtraction. `paired_ci` (`core.py:108-115`) is a paired log-t 95% interval, df 5, constant `2.5705818366147395`, n=6. A/A must sit in `[1/1.01, 1.01]`. A/B low > 1.01 is `GROSS_GRAPH_GAIN`; high < 1/1.01 is `GROSS_GRAPH_REGRESSION`; otherwise `INCONCLUSIVE`; unstable A/A is `INCONCLUSIVE_AA`. A failed gate writes INVALID and returns 3. nsys ledger is `DESCRIPTIVE_ONLY` and is not substituted for the clean interval (`analyze.py:194`).

L2 attribute 38 matches `/usr/local/cuda-13.4/targets/x86_64-linux/include/cuda.h` (`CU_DEVICE_ATTRIBUTE_L2_CACHE_SIZE = 38`). `worker.py:36-43` queries `libcuda.so.1` `cuDeviceGet` + `cuDeviceGetAttribute` and bounds `0 < L2 ≤ 512 MiB`. Flush bytes are `max(2*L2+1MiB, 1GiB)`. The 1 GiB floor is the one that applies on an H200-sized L2. One buffer, 8192 in-place adds.

Clocks are read-only. `entry.py:31-41` requires supported pair `(memory, graphics) = (3201, 1830)` and `sm != 1980`, then readback `clocks.sm,clocks.mem == [1830, 3201]`. No `-lgc` / `-lmc`. The only `killpg` is the per-command timeout (`entry.py:23-26`), not a host teardown. Recovered operational evidence, not a live query by this review: `dev/kb/infra.md:402-406` records the dev-box H200 flat at 1830 MHz idle and under load on 2026-10-29 after `-lgc 1980,1980` reported success. The code still fail-closes when the live query disagrees. P4 (`entry.py:44-68`) keeps samples inside `busy_window_epoch_ns`, which wraps the replay loop, and calls pinned `p4_validity.verdict`. Busy is utilization > 0, minimum 10. First MHz column is SM because the logger query is `clocks.sm,clocks.mem`. A fabricated swapped row (3201 MHz then 1830 MHz) raised `P4_readback`. Analysis re-filters with `persist=False` and compares the bytes (`analyze.py:152-156`). Warm has no P4 logger.

Single use: the first non-inspect call creates `ONCE.json` with `open`-via-`write` mode `x` before the worker loop (`entry.py:109-112`). A later attempt on the same seal does not clear it. Bad seal fails before that create. Subprocess rc and receipt verdict are joined (`entry.py:87-89`, `core.py:89-105`). Caps in both preregs: warm 60 + clean 18×60 + profile 4×90 + export 4×30 + analysis 60 + clock 90×5 + telemetry stop 110 + slack 280 = 2520. The 90 clock commands are the initial pair plus before/after pairs on each of the 22 non-warm jobs (2 + 22×4 = 90). Slack is inside the 2520, not added again.

Profile command (`entry.py:84-86`): `nsys profile --trace=cuda --sample=none --cpuctxsw=none --cuda-graph-trace=node --capture-range=cudaProfilerApi --capture-range-end=stop`. Export: `nsys export --type=sqlite`. Parser (`analyze.py:21-45`) requires `StringIds`, `CUPTI_ACTIVITY_KIND_KERNEL`, and `CUPTI_ACTIVITY_KIND_RUNTIME`, reads `id`/`value`, and uses `demangledName` or `nameId` as a StringIds key after `r = dict(raw)`. Optional DRIVER/MEMCPY/MEMSET tables are read when present. Geometry columns are `gridX/Y/Z`, `blockX/Y/Z`, `dynamicSharedMemory`. That is the same column set as `problems/decode_layer/porttax/x2_correctness_v2/gsrun_nsys_report.py` and the author `database()` helper. On 3.12.14, `sqlite3.Row` has no `.get` (`AttributeError` recorded). `profile_rows` converts to `dict` first, so the call is on a dict. A synthetic sqlite in the author schema, 8192 flush/target pairs plus 8192 runtime rows, returned 24576 rows: 8192 `operation`, 8192 `cold_L2_flush`, 8192 `host_API`. A wrong symbol in the author test still raises. Missing or extra GPU ops fail closed (`profile_target_count`, `profile_unexpected_operation`, `profile_sequence`). Queue time without a per-node `Launch` correlation stays `unknown` (`analyze.py:80-91`). `observed_hbm_bytes` stays null. Lanes SVG is measured kernel events on the streams present in the trace.

`source_requested_bytes` for I1 is the logical operand sum `8192*1024*2 + m*1024*2 + m*8192*2` = 16795648 at m=1 (`worker.py:61-62`). The basis string is excluded from `main_bytes` because it is not an `int`. That sum is the unique logical operands. It is not the binding reread total and not a measured HBM byte count.

## Owner questions

**989 TF/s floor.** `analyze.py:67-68` sets `flop_floor = (2*m*8192*1024)/989e12*1e6` and `main_floor = max(main_bytes/4.8e12*1e6, flop_floor)`. Line 92 stores `duration_over_floor` with basis text `CLAIMED source request + 4.8TB/s,989TF/s model; not measured bandwidth`. An AST walk of every `ast.Compare` in `analyze.py` found none whose source contains `floor` or `989` (`probe_result.json` `analyze_floor_compares: []`). Arithmetic only: I1 floor 0.016963818 µs, I2 floor 0.135710544 µs.

`989e12` is the repo judge BF16-dense constant. I1/B is FP32 SIMT (`bf16_tiny_o_simt_raw`). `prepared_v2/REAL_CODE_BINDINGS.json:155` leaves `SIMT_compute_peak_flops_per_s` null. Applying 989 TF/s to I1/B produces a time value below a real SIMT lower bound, so that number is an incorrect I1/B floor. Precise correction: keep it as a claimed model ratio, do not read it as an I1/B SIMT bound, do not invent a SIMT peak, and do not add a gate. I2 both arms are BF16 tensor format 1, so 989 is the judge dense model there. It is still a model ratio, not a hard runtime bound. FLOP and byte models are not pass/fail gates. No packet edit is required for the bounded timing test.

**1 GiB and 8192 replays.** At a 4.8 TB/s model, 8192 in-place 1 GiB uint8 adds move 8192×2×1073741824/4.8e12 = 3.665 s. That model is not a measurement. The flush loop is what makes the P4 window seconds long; `p4_validity` needs 10 samples with utilization > 0 at 100 ms. Clean cap is 60 s and the warm worker is one replay, first, cap 60 s, so an ABI or checker failure stops before the 18 cleans. Profile cap is 90 s under nsys and is a runtime unknown; timeout returns rc 124 and fails the join. Do not cut 8192 or the 1 GiB floor for cosmetics, and do not add runs. 2520 s is the preregistered envelope.

**Probes past the 11 tests.** Done above: real `prepare_o` / `require_primary` / `core.write` on 3.12 and 3.14, `emit.generate`, sidecar sizes, `analyze.target` on spaced bool names, inspect/seal/analyze CLI negatives, swapped-column P4, and `profile_rows` on 3.12. Fabricated backends, sqlite rows, and P4 csv lines are synthetic. They do not establish CUDA.

## Runtime unknowns

Fail-closed on the live path. None of these is a source pass:

- Supported-clock list contains `(3201, 1830)` and readback equals `[1830, 3201]` in that process.
- At least 10 busy P4 samples inside the replay window, SM min=max=1830, memory min=max=3201, no slowdown bits.
- This nsys version's sqlite column names, and `--cuda-graph-trace=node` emitting exactly one target kernel node and one other GPU kernel per replay, alternating, one stream.
- Demangled I2 bool spelling `true` / `false`.
- The uint8 `add_` kernel name contains `elementwise` and is a single kernel. Poison `fill_` is outside `cudaProfilerStart/Stop`.
- Profile wall time versus the 90 s cap.
- `cudaGetLastError` behavior during capture.
- Driver-loaded SASS. The mapped inode and, on I1, the host pointer, are the native identity this packet records.

## Findings

**Low. Both packets. Does not block TEST_FIRST.** `analyze.py:67-68` and `analyze.py:92`. Trigger: any reader treats `duration_over_floor` on an I1/B row as an FP32 SIMT floor ratio. Cheapest proof: the expressions above, `REAL_CODE_BINDINGS.json:155`, and the empty Compare scan. Cheapest fix, only if a later packet wants an honest label: change the basis string so I1/B is not described as a 989 TF/s floor, and leave the numeric gate set unchanged. Do not invent a SIMT peak. A repaired basis string would be a new packet identity. This sealed pair can run without that edit.

No other defect. `correctness_outcome_rate` hardcodes `fail: 0` (`core.py:133-135`) after `join` has already required every check `ok`. A failed check never reaches that dict.

## Scope left closed

Same-seal contact rerun: not done. Full performance or correctness campaign: not done. I3 runtime and timing: not in this packet. I3 compiler-exec count remains UNKNOWN. Prior CONTACT_PASS is not a speed qualification.
