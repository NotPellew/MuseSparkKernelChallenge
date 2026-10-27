# PRE-SUBMIT DELTA REVIEW (Sonnet 5.5): cand_o10j_cz_frozen.py and cand_r18_fc.py

| file | md5 | base | verdict |
|---|---|---|---|
| `problems/decode_layer/cand_o10j_cz_frozen.py` | 721a9754c395df3b0e30dd363e69f8a0 | `cand_o10i_cz_frozen.py` (7ac7b65d, reviewed CLEAN in `PRESUBMIT_sonnet_o10i.md`) | **CLEAN** (no blocker; 1 LOW pre-existing, 1 LOW informational, 2 INFO, 1 nit) |
| `problems/moe_w4a16/cand_r18_fc.py` | 0bd5ee96e1fb4e2fd9c1cc164d123329 | `cand_r18_fb.py` (4b2445a9) | **CLEAN** (no issue) |

- Both md5s were identical at the start and the end of the review. No file was modified.
- No `okc check` or `okc submit` was run.
- Read-only `okc status <job> --json` calls (through `dev/okc_hash.py` and by hand) were used for the identity proof and to read the orchestrator's two finished exact-file checks and the o10i check.
- `dev/research/kimi_presubmit_o10j_r18fc.md` was not read. I read `dev/research/kimi_presubmit_decode_o10i.md` (the origin of the counter fix) and no other Kimi file.
- Every local GPU job ran through `dev/gpurun`. CPU-only jobs used `OKC_NOLOCK=1`. Python was `.venv-judge/bin/python`, CUDA_HOME `/usr/local/cuda-13.4`. All scripts and logs are in `/tmp/rev_o10j/` (`out/` holds the logs).
- The local card is an sm_120 5070 Ti with 101 KB of shared memory per block. A 5.9-6.9 GB foreign docker process (`/app/server.py`, port 8001, not under `dev/gpurun`) was on the GPU the whole time.

## 0. Identity (PASS)

- `python3 dev/okc_hash.py dbf85abcde8d4492 problems/decode_layer/cand_o10j_cz_frozen.py` gives **MATCH** (problem muse_decode_layer, status done).
- `python3 dev/okc_hash.py 72ff1b0bc36a4429 problems/moe_w4a16/cand_r18_fc.py` gives **MATCH** (problem muse_moe_w4a16, status done).
- Regenerating with the implementer's generators reproduces both files byte for byte (`cmp` identical):
  - `o13/make_o10j.py cand_o10i_cz_frozen.py` gives o10j (md5 721a9754);
  - `r18/make_fc.py cand_r18_fb.py` gives fc (md5 0bd5ee96).
- Both generators assert the diff is exactly the intended hunks.

## 1. Diff against the bases (PASS)

`/tmp/rev_o10j/astdiff.py` is my own raw-line, AST and string-constant comparison.

**o10j against o10i**
- The raw diff has 4 hunks: 46 lines added and 1 removed.
  - Removed: `if (_HAS_FA3 and _HAS_MARLIN) or SELF_CHECK_LOCAL:`
  - Added: 3 lines + comment in `_ms_df_check`; the new `_marlin_jit_ready` (39 lines); 4 lines in `_warm_plans`; the rewritten condition.
- AST: 410 of the base's 412 top-level statements are unchanged. Exactly three statements differ in the candidate: the modified `_ms_df_check` and `_warm_plans`, and the new `_marlin_jit_ready` (413 in total).
- Strings: all 13 strings longer than 2000 characters (all CUDA, HOST_TMPL and PYBIND sources) have identical sha256 in both files. No string of the base is missing or changed in the candidate. The 12 new string constants are the helper's own strings (docstring, `SGLANG_JIT_CACHE_DIR`, `.so`, `moe_wna16_marlin`, the log line and so on) and the `"rdy"` key.
- The kernels, plans, tables, budget logic and `prepare` are untouched.

**fc against fb**
- The raw diff has 1 hunk: 3 lines added (2 comment lines and `state["rdy"].zero_()`), nothing removed.
- AST: 85 of 86 top-level statements are the same. Only `_validate_table` changed.
- Strings: both CUDA sources are byte-identical. The one new constant is `"rdy"`.

**Rules (static)**
- `/tmp/rev_o10j/rules_scan.py` compared o10i and o10j. The delta adds one in-function import (`sglang.kernels.jit.utils.compile.cache`, inside a try), one `os.environ` read and an `os.walk`, all in `prepare`-time code.
- `_marlin_jit_ready` is not reachable from `kernel_fn`. The only `synchronize` reachable from `kernel_fn` is still the `dbg` branch.
- The judge's own scan of the exact file says `checks: {flagged: [], ok: True, rejected: []}`.

## 2. Fault injection (PASS: old files fail, new files pass)

I re-ran the implementer's `o13/fault_inject_o10j.py` and `r18/fault_inject_fc.py`. The test-only slow-producer copies were built with `o13/make_o10j_slowhook.py` and `r18/rev/make_hooked.py`. I diffed them against the originals: the only differences are the hook lines. The MoE run set `MOE_REVSLOW=1`.

| file | fault | trial result |
|---|---|---|
| o10i (slow copy) | after K1 (`--where k1`) | **FAIL x3**: 30/32 counters nonzero (sum 1920), victim T32 rel L2 = NaN |
| o10i (slow copy) | before combine (`--where combine`) | **FAIL x3**: same |
| o10j (slow copy) | after K1 | **PASS x3**: 0/32 counters, victim rel L2 = 0 |
| o10j (slow copy) | before combine | **PASS x3**: same |
| o10j | control (no injection) | PASS x3 |
| r18_fb (hooked) | after K1 | **FAIL x3**: 25/32 counters nonzero (sum 1984), victim NaN |
| r18_fb (hooked) | before combine | **FAIL x3** |
| r18_fc (hooked) | after K1 | **PASS x3**: 0/32 counters, victim rel L2 = 0 |
| r18_fc (hooked) | before combine | **PASS x3** |
| r18_fc | control | PASS x3 |

**Extra injection points** (`/tmp/rev_o10j/fault_inject_nth.py` fires on the Nth DFL call of the bucket):
- N=2, the side-stream warm call (K1 and K2 really executed): o10i FAIL (30/32, NaN), o10j PASS, for both fault positions.
- N=3, inside CUDA-graph capture: both files PASS (nothing executes during capture).
- So `zero_()` after the handler's `synchronize()` also works after an aborted capture. It does not need to be captured or guarded.

## 3. The Marlin JIT guard

### 3a. How it behaves (PASS)

I extracted `_marlin_jit_ready` from the file's AST and ran it alone against fake SGLang modules and fake cache trees (`/tmp/rev_o10j/guard_tests.py`, 30 checks, ALL PASS). While it ran, `subprocess.Popen/run`, `os.system/fork/exec*`, `os.makedirs/mkdir/remove/rename`, `shutil.rmtree`, `ctypes.CDLL` and every write-mode `open` were trapped. No trap fired in any scenario, and the fake JIT function was never called.

- **Never compiles.**
  - Statically, the only calls reachable are `getattr`, `cache_info()`, `os.environ.get`, `os.path.*`, `os.walk`, `cache_root()`, and string, list and set methods.
  - Its only imports are `os`, the marlin module (already imported at file top when `_HAS_MARLIN`) and `cache_root`.
  - It is called only when `_HAS_FA3 and _HAS_MARLIN`.
- **Any exception gives False** (all tested):
  - `cache_info()` raising;
  - `cache_info()` returning an object without `currsize`;
  - a module `__getattr__` raising `RuntimeError` (not `AttributeError`);
  - a broken symlink named `*moe_wna16_marlin*.so` (`getsize` raises, so the whole function answers False: conservative);
  - `cache_root()` raising (ignored, the other roots are still scanned);
  - no sglang at all, or no HOME cache.
- **Scan cost.** A 9000-file cache scans in 5 ms. The scan depth is bounded at 4 levels, so a build deeper than that gives a false negative (safe direction).
- The implementer's mock test (`o13/test_marlin_guard_o10j.py`, 23 checks incl. W-a..W-d on the real `_warm_plans`) also passes against the exact file.

### 3b. Can it return True on a cold container? (the dangerous direction): effectively no

There are only two ways to answer True:

1. `_jit_moe_wna16_marlin_module.cache_info().currsize > 0`. This requires a successful in-process build, so it is correct by construction. It is **dead code** in practice (item L1).
2. A non-empty `*.so` whose path relative to a cache root contains `moe_wna16_marlin`. The roots are `SGLANG_JIT_CACHE_DIR`, `~/.cache/sglang/jit` and `cache_root()`.

Cold-container cases, all answering False in my tests:
- Fresh image with only `~/.cache/sglang/kernels.lock` (what NOTES says the judge image ships).
- **The cache state right after prepare's first step.** `_marlin_bank` has just JIT-built `gptq_marlin_repack`, and only that module's dir/.so is present. In the H200 trace's 15 s stack dumps these are the only two sglang JIT modules caught building in prepare (a build shorter than 15 s could in principle have been missed). The name does not contain `moe_wna16_marlin`. This is the state `_warm_plans` sees on a cold container, so it matters most.
- Other JIT modules built.
- A partial build of the target (objects, `build.ninja`, `.ninja_log`, zero-size `.so`, `.so.tmp`).
- A lru_cache function that raised during its build (nothing cached).

Theoretical False-positive sources. None is realistic on the judge, because the baseline runs the same bf16 path first and the judge image ships an empty cache:
- a SIGKILLed previous link step leaving a truncated non-empty `.so`;
- a build for another dtype specialisation in the same cache dir.

**Positive evidence on the real judge.** The exact-file check `dbf85abc` has no `marlin JIT not built` line. Its `[warm]` lines carry the full SAFE_PLAN comparison (`k.. v.. h.. ids.. out.. st..`). So the guard answered **True** on the warm judge, which means its path rule matches the fork's real cache layout. Behavior there is identical to o10i. This does not prove the cold direction on real hardware (no H200 was available; the VM is stopped).

### 3c. When it returns False: plans are still validated (PASS)

- Locally there is no FA3/Marlin, so the guard path is exactly what every local run does: `ref=None`, `_run_checked` returns ok on "does not raise". All local runs show the a9 gate, the DF check and the cz checks working.
- `_a9_gate` uses `_snapshot(plan without the a9 route)` as its reference, not Marlin. `_ms_df_check` compares DF with the same kernels at DF off. `_cz_check` uses an FP64 reference. None of them touch Marlin.
- **Negative control** (`/tmp/rev_o10j/a9_negative_control.py`): `_run_sl2` was wrapped to return output plus 0.7 sigma noise during prepare.
  - The gate printed `DROPPED ... h3e-01` for all 3 sl2 routes.
  - No sl2 route was left in the plans.
  - 8 scored shapes still passed the reference afterwards.
  - (My first corruption, a x1.6 scale, was correctly NOT caught: the RMSNorm after attention cancels it.)
- What is lost: the on-judge cross-check of the primary plan against SAFE_PLAN (cuBLAS + FA3 + Marlin). That check's only remedy is a fallback chain that needs the Marlin JIT (3d), which a cold container cannot afford inside 300 s anyway. The judge itself checks every test and every timed call.

### 3d. Remaining cold-container JIT paths

| path | what triggers it | cold cost | likelihood on the judge |
|---|---|---|---|
| `_marlin_bank` -> `prepare_moe_nvfp4_layer_for_marlin` -> `gptq_marlin_repack` JIT | unconditional in `prepare` when `_HAS_MARLIN` | **about 6 s** | certain on a cold container, harmless |
| `_fallback_chain` entries `_no_lsk(a)`, `_no_lsk(b)`, `SAFE_PLAN` (all `moe="marlin"`) | `_run_checked` returns not ok: the primary plan raises something other than `OutOfResources` in the synthetic warm call. With `ref=None` a mismatch can no longer trigger it. | the 217 s Marlin build | very low |
| `state["ms"] is None`, so `use_ms` is False and every plan runs `_experts_marlin` | `_ms_setup` fails (it returns None and prints why) | 217 s | very low |

- **Repack JIT, measured.** The H200 trace has the MS admission at 6.3 s, against 0.2 s on the judge (`dbf85abc`: 0.2 s). The first stack dump (15 s after the timer start, 9.3 s of which was import) is inside the repack ninja build. The prepare clock is `_bt()` from the start of prepare, so the budget logic already accounts for it.
- **Fallback chain.** I confirmed it with a mock (`/tmp/rev_o10j/warm_chain_test.py`):
  - healthy plans with the guard False: 0 Marlin snapshots;
  - a primary plan that raises: the chain does reach `moe="marlin"` (6 snapshots in the mock);
  - guard True: the reference is built per case, as before.

  This is the same behavior as o10i. The primary plans passed all 21 warm cases on every judge run, and nothing in the delta changes that.
- **MS unavailable.** The MS build passed on every judge and H200 run. If it did fail, the output would be degraded and slow anyway.
- T > 1024 (which would also use Marlin) is outside the scored (T <= 256) and nearby (<= 264) shapes.

### 3e. Prepare budget with the cold repack (PASS)

Prepare was simulated with the real `prepare` code on the o11 virtual clock (`/tmp/rev_o10j/budget_sim_cold.py`: a copy with the misc cost raised from 3.4 to 6.5 s to model the cold repack; `--est ms=55.6`, `--cz-nocores`).

| scenario | simulated prepare | routes |
|---|---|---|
| x1.00, no failure | 225.3 s | cz on |
| x1.15, csl2 late failure | 250.2 s | LEAN |
| x1.30, no failure | 230.3 s | csl2 not admitted (291.9 > 290 at the admission), cz skipped |
| x1.30, ms + csl2 late failures | **285.5 s** | LEAN |
| x1.45, swv late failure | 249.6 s | LEAN |

- Nothing reaches 290 s. The worst case is 14.5 s under the judge's 300 s.
- The old o10i review had 281.4 s for the same x1.30 ms + csl2 case. The cold repack costs about +4 s there.
- My x1.30 `csl2 late` run is not comparable with the o10i table: the extra cold seconds make the budget skip csl2 up front (a rational admission decision), so there was no late failure to inject.
- The 13-test part of the x1.30 run (12/13) failed only on the 1M-context OOM (see 5).
- Real data point: the H200 cold trace (o10h board file) reached warm T1 at 189.4 s, against 182.1 s on the judge's exact-file run of o10j. With the guard the 217 s compile disappears, so a cold prepare is estimated at about 219 s (`dbf85abc` 211.7 s + about 7 s). This is an estimate, not a measurement.

## 4. The other `except` branches of r18_fc (PASS: cannot leave `rdy` nonzero)

- **Fused-combine self-test (L2565).**
  - `FEATURES = {..., 'FUSE': 0}` (L1987), so `state["fz_ok"]` is False and the `try` raises `RuntimeError("compiled out")` at its first statement, before any launch. The log line `[prepare] fused combine disabled: RuntimeError: compiled out` appears in every local run and in the judge log.
  - Even if FUSE were on: `fz` forces `df = 0` in `_fused` and `a.rdy = dflow ? ptr : nullptr`, so K1 never releases and combine never resets. The counters are not touched at all.
- **Mega self-test (L2586).** `MVARIANTS = []` (L2029), so `if MVARIANTS and state["sf_fast"]` is False and the block is dead. A choice with `v1 < 0` also maps to `fallback3` with `df = 0`.
- **Outer except (L2602).** It sets mode to "torch" or "sgl". `kernel_fn` then never reaches `_fused`, so stale counters are irrelevant.
- **Non-exception mismatch** (`err >= tol` after `synchronize()`): every launched call has finished, so every combine has reset the counters.
- **Decode layer.** It has no fused-combine or mega self-test. `_ms_setup`'s outer except returns None, so the state is dropped.
- The new `zero_()` runs after `torch.cuda.synchronize()`, outside any capture, on a buffer that exists at that point (`state["rdy"]` is created before the `try`; `st["rdy"]` is created in the dict before any DFL call).

## 5. Tests and judge-like replays (PASS, one local environment limitation)

All replays used a graph captured once per case, a fresh input per replay (`reference.generate_input` / `local_check.make_data` with new seeds), a 256 MB L2 flush, and `reference.check_implementation` on every replay. DF counters (`rdy`) must be zero after every replay.

**Decode o10j** (`local_check.py --graph`, `/tmp/rev_o10j/stress.py`)

| suite | result |
|---|---|
| the 13 tests, eager + graph | 12/13 PASS; the missing one is `batch 1, ctx 1048576, layer full, q_len 8` (OOM, see below) |
| the 12 scored shapes, eager + graph | 12/12 PASS |
| 7 nearby shapes, eager + graph | 7/7 PASS |
| 12 scored shapes x 20 judge-like replays, board weights | **240/240 OK**, rdy_bad 0 |
| same, held-out weights (wseed 777, rseed 4242) | **240/240 OK** |
| grid (23 token counts x sliding/full) x 4 replays | 172/184 OK; the 12 misses were OOM; the 3 OOM'd cases re-run alone (V256 sliding, T32 full, V256 full, 4 replays each) all passed |

- **The OOM is environmental.** The failing test needs about 10 GB: the 512 MB FP32 temporaries for building 1M-context caches, plus the FP32 reference.
  - The GPU had 5.9-6.9 GB taken by the foreign container, and another 3.5 GB process appeared later.
  - A retry with `expandable_segments` also ran out of memory.
  - The test passed in the o10i review, and in the o10j exact-file judge run (**13/13 tests on the H200**, which includes it). No code on its path changed.
- Same local limits as the o10i review: the T256/T264 a4 K1 runs `fallback3` here (needs 104 KB of shared memory against 101,376 B). The T256 route is judge-only; `dbf85abc` shows `T256 dfl bs192/bs256 e0 g0`.

**MoE r18_fc** (`harness_local.py` eager, `dev_graphcheck.py` graph, `/tmp/rev_o10j/moe_replay.py`)

| suite | result |
|---|---|
| tests (5), scored (6), nearby (12) shapes x 2 seeds, eager and graph | all ALL OK |
| 6 scored shapes x 20 replays | **120/120 OK** |
| 5 test shapes x 20 replays | **100/100 OK** |
| 14 bucket-edge shapes (bs 4, 5, 12, 24, 33, 48, 64, 129, 160, 181, 182, 257, 300, 512) x 10 | **140/140 OK** |
| held-out weights (wseed 777): scored x 20 and tests x 20 | 120/120 and 100/100 OK |

- rdy_bad was 0 everywhere.

## 6. The orchestrator's exact-file judge checks (read-only, for context)

| job | file | result |
|---|---|---|
| `dbf85abcde8d4492` | o10j | **1.7947x** [1.768, 1.822], 13/13 tests, 12/12 benchmarks pass, prepare **211.7 s**, flagged none |
| `72ff1b0bc36a4429` | r18_fc | **1.8957x** [1.867, 1.924], 5/5 tests, 6/6 benchmarks pass, prepare 48.1 s, flagged none |
| (prior) `6ae1ab0c5dfe4791` | o10i | 1.8054x [1.778, 1.832], prepare 208.2 s |
| (prior) `388ba81ab5f941aa` | r18_fb | 1.912x [1.883, 1.940] |

- Both deltas are inside the noise.
- The o10j log shows the guard True (warm) and the DF check line identical to o10i (every DF bucket `e0 g0`).

## Issues

| id | file | severity | what | evidence | action |
|---|---|---|---|---|---|
| L1 | o10j | LOW, informational | Signal (a) in `_marlin_jit_ready` (`cache_info().currsize`) is dead code. SGLang's JIT module getters use a hand-written `cache_once` (a Python `wrapper`, `common.py:39` in the H200 trace; upstream 0.5.10.post1 source, which I unzipped and only read, shows a dict cache with `functools.wraps`), so there is no `cache_info`. The guard therefore rests entirely on the on-disk `.so` scan. | Source reading; G10d in my tests. The scan was validated positive on the real judge (3b). | None for this submission. The failure mode is the safe direction (False means no reference). Remove the dead signal for upstream. |
| L2 | o10j | LOW, pre-existing | Remaining cold Marlin paths: the fallback chain when a primary plan raises, and `state["ms"] is None` (see 3d). Each would compile Marlin (217 s) inside prepare. | Mock test `warm_chain_test.py`; code reading. | None. Both need an event that has never occurred on the judge or the H200, and neither is made worse by the delta. |
| I1 | o10j | INFO, pre-existing, observed in the exact-file run | The a9 gate for T1 full flaked in `dbf85abc`: `[a9] T1f sl2(2, 0, 8, 132): DROPPED ... h6e-02 out6e-02` (bound 6e-2; o10i had `ok h3e-02`). The sl2 route was dropped and decode-1-full ran the board C1 route: 1.956x -> 1.905x on that load, which explains most of the 1.8054x -> 1.7947x difference. | Across the 22 judge logs holding an a9 T1f line, the gate's h error spans 3e-2 to 6e-2, and this is the only DROPPED (about 5%). My local control (forced drop, 30 fresh seeds, graph, cold L2): the C1 route stays correct, worst row error 0.54 of the bound (0.15 with sl2). | None for correctness. The gate code is byte-identical to o10i and the delta does not touch it. Optional for a later version: widen the T1f gate margin. The judge refuses byte-identical resubmits, so this exact file cannot be resampled. |
| I2 | o10j | INFO | The local 1M-context test could not run (OOM from the foreign GPU process). | See 5. | Covered by the H200 exact-file run, 13/13. |
| N1 | o10j | NIT | In a cold container the line `[warm] marlin JIT not built: SAFE_PLAN reference skipped` is printed twice (`_warm_plans` also runs for the cz twin). | By reading and the mock test. | None. |

No issue for r18_fc. Not re-done: the o10i/r18_fb reviews' SASS comparison, SASS audits and poison tests. The CUDA strings are proven byte-identical, so those results carry over.

## Index of what I ran (all under `/tmp/rev_o10j/`)

- `astdiff.py`, `rules_scan.py` (diff and rules).
- `run_fi.sh`, `run_fi_nth.sh`, `fault_inject_nth.py` (fault injection).
- `guard_tests.py`, `warm_chain_test.py`, `a9_negative_control.py` (guard and gate controls).
- `budget_sim_cold.py`, `run_sims.sh` (prepare budget).
- `run_battery.sh`, `run_battery2.sh`, `moe_replay.py`, `stress.py` (tests and replays).
- `t1f_dropped_margin.py` (I1 margin).
- `out/` holds the logs.
- `sglang_dl/` and `sglang_x/` hold the downloaded upstream wheel (read only; nothing in them was executed).
