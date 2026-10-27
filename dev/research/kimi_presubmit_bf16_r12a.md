CLEAN

## Issues by severity

None. I found no correctness, precision, routing, graph-safety, workspace-lifetime, or restore-state blocker in `dev/r12/cand_r12_a.py`.

## Evidence

### 1. Exact delta and regeneration

- `dev/r11/cand_r11_b.py` MD5 is `2543c8d7b04ef121db8fa597a56650bc`; `dev/r12/cand_r12_a.py` MD5 is `fb6958060bac55180b4e5bd698186ef2`.
- The first 211,891 bytes of r12_a are byte-identical to all of r11_b. The only change is the expected 214-line appended tail.
- Reparsing the six `LABWIN` lines in `dev/r12/profiles/cand_r12_lab2.9085c5444b1a463d.log` with `dev/r12/mk_r12.py`, selecting the largest win per shape, and appending `mk_r12._tail(...)` to r11_b reproduced r12_a byte-for-byte, including the full MD5.
- The selected entries are exactly:
  - pooler 128: `(1, (66, 15, 1, 0, 1, 3, 35, 0, 5))`, reported workspace 0;
  - pooler 256: `(1, (66, 17, 1, 0, 0, 0, 35, 0, 5))`, reported workspace 0.
- `R12_QK` and `R12_LIB` are empty. Their generic appended installers therefore make no route changes. qkv128 remains `LTt:66/28/k4r2`, and every other tuned entry is inherited unchanged from r11_b (`dev/r12/cand_r12_a.py:4596-4637`).

### 2. LT validation and adoption are fail-closed

- `lt_algo_build` rebuilds the explicit algorithm and calls `cublasLtMatmulAlgoCheck`; rejection returns an empty blob (`dev/r12/cand_r12_a.py:4323-4350`). A rejected/empty blob does not change the table (`dev/r12/cand_r12_a.py:4482-4487`).
- `_lt_err` checks output shape, BF16 dtype, finiteness, relative L2 against an FP64 reference rounded to BF16, and bit-exact one-hot probe rows. Its overall-error bound is `max(5e-4, 1.25 * F.linear error)`. It runs twice before adoption (`dev/r12/cand_r12_a.py:4443-4465`, `4488-4499`). This is an FP64 reference, stronger than an FP32-reference check.
- `_lt_add` can temporarily register a blob before `_lt_err`, but the route table is written only after both checks pass. `_lt_post` subsequently retains only blobs referenced by adopted table entries, and removes LT state entirely if none was adopted (`dev/r12/cand_r12_a.py:4506-4519`). Thus a rejected blob cannot become a half-installed route or remain as a selectable stale blob.
- The H200 check log confirms both new entries landed with rel-L2 `2.1e-4`, equal to the reported `F.linear` error on each shape (`dev/r12/profiles/cand_r12_a.a2299f3c4d3b4a3f.log:18-20`).
- Poison/graph evidence: the r12 lab required a NaN-poisoned captured output to be rewritten correctly before emitting any `LABWIN` (`dev/r12/cand_r12_lab2.py:5295-5313`). The candidate's LT install path itself does not call `_r12_poison_ok`; that helper is used only by the empty LIB/QK installers. This is unchanged from the r11_b LT installer and is not a correctness gap in the delivered evidence: exact-file judge check `a2299f3c4d3b4a3f` captured, replayed, and checked all scored shapes, and passed 9/9.

### 3. Restore and exception behavior

The wrapper first tries all r12 entries, identifies only the r12 keys that did not land, and retries exactly those keys with their r11 frozen algorithms. It restores global `LT_FROZEN` in `finally` (`dev/r12/cand_r12_a.py:4616-4635`). If the previous algorithm also fails, the still-valid pre-LT table entry remains.

I exercised the requested failure classes on the RTX 5070 Ti. The fault-injection backend replaced only LT execution with precision-controlled `F.linear`; it did not alter the candidate's restore logic.

- Natural sm_120 rejection: both new blobs and both previous blobs were rejected, the restore pass ran, no LT state remained, and pooler 128/256 stayed on the pre-LT route.
- Injected new-pooler-128 precision failure: previous pooler-128 algo was restored; the rejected new blob was dropped. The successful new pooler-256 entry was unaffected.
- Injected new-pooler-256 `_lt_err` exception: previous pooler-256 algo was restored; new pooler-128 remained installed.
- Injected `lt_algo_build` exception for new pooler 128: previous algo restored, with no partial registration.
- Injected failure of both new and previous pooler-128 algos: the pre-LT route remained and neither blob was retained.
- Injected unexpected exception from the second/restore pass: it propagated, `LT_FROZEN` was restored by `finally`, and the route table stayed consistent.
- Successful first pass: both new entries installed without a restore pass.

All assertions passed; see `dev/r12/logs/r12a_restore_check.log:79-108`.

### 4. Precision and split-K

- The LT descriptor uses `CUBLAS_COMPUTE_32F` with BF16 inputs and BF16 output (`dev/r12/cand_r12_a.py:4287-4297`, `4329-4330`). There is no weight or activation precision reduction.
- Pooler 128 changes from split-K 4 / reduction 2 to split-K 1 / reduction 0. Its split-K reduction kernel is therefore removed and its accumulation order changes. Pooler 256 was already split-K 1 / reduction 0; its tile/layout/configuration changes.
- The new H200 algorithms passed the lab's overall precision, bit-exact probe, and poison-replay gates. The exact-file judge then passed all 9 correctness tests and all scored timed-call checks. Profile 22 has one pooler-128 nvjet kernel and no `splitKreduce`; profile 27 has one pooler-256 kernel (`dev/r12/profiles/cand_r12_a.a2299f3c4d3b4a3f.txt:155-158`, `181-184`).
- Against `reference.py`, the applicable BF16 limits are 1% overall relative L2, 5% per row, and 0.1% on probe rows. The reported new-algo overall error of about `2.1e-4` is far below the overall bound, and the judge results supply the per-row/probe validation on the actual H200 route. Router code is unchanged.

### 5. Graphs, workspace, and timed-call state

- Algorithm selection is a fixed table lookup per prepared `(layer, m)`; there is no runtime autotuning or input-dependent selection.
- LT descriptors, transposed weights, algo blobs, and the 32 MiB workspace are created in prepare. The new LABWIN records report zero required workspace, while `R12_WS_NEED` conservatively remains 32 MiB (`dev/r12/cand_r12_a.py:4601-4611`). `lt_gemm` checks the blob's required size against the allocation (`dev/r12/cand_r12_a.py:4354-4366`).
- The workspace has prepared-state lifetime and is scratch only. Each call allocates and returns a fresh output; no output or input-derived result is cached. The two new k1/r0 algorithms have no split-K reduction state. Existing qkv128 split-K behavior is unchanged.
- The local gate and additional poison-replay checks found no capture/replay failures. The H200 judge's scored graph replays also passed with the new algorithms.

### 6. Exact-shape and nearby-shape routing

- LT dispatch requires `x.shape[0] == mm`, in addition to the expected layout/width (`dev/r12/cand_r12_a.py:4414-4426`). An algo frozen at m=128 or m=256 cannot serve another m.
- Independently, r11 routing sends non-scored pooler sizes above 64 to `F.linear`; only scored m=128/256 reach these new entries (`dev/r12/cand_r12_a.py:4564-4594`). Thus pooler m=96, 112, 144, 192, and 224 do not use either new algo. Other layers' r11 routing is unchanged.
- The explicit cross-file test captured and NaN-poisoned both r11_b and r12_a at pooler m = 1, 8, 16, 32, 96, 112, 128, 144, 192, 224, and 256. On sm_120 every replay passed `reference.check_implementation` and r12_a was bitwise identical to r11_b (`dev/r12/logs/r12a_restore_check.log:66-78`).

### 7. Commands and results

- `dev/gpurun bash dev/r12/gate_r12.sh dev/r12/cand_r12_a.py routing` exited 0:
  - all 9 judge-style tests passed;
  - 260 nearby eager cases, 0 failures;
  - scored/nearby graph checks, 0 failures;
  - full fresh-input replay battery, `ALL OK` with zero bad replays and zero routing mismatches.
  - Logs: `dev/r12/logs/gate_cand_r12_a.log` and `dev/r12/logs/replay_cand_r12_a.log`.
- Additional r11_b identity, explicit-nearby, poison-replay, and restore fault-injection checks ended with `ALL RESTORE/IDENTITY CHECKS OK` (`dev/r12/logs/r12a_restore_check.log`).
- Exact-file H200 evidence: check `a2299f3c4d3b4a3f`, 9/9, 1.39417x with CI [1.3733, 1.4151], prepare 102.1 s. Both new LT entries installed; pooler times were 20.91 us at m=128 and 24.20 us at m=256.

Local limitation: sm_120 rejects every frozen LT blob, so local GPU runs validate the r11_b fallback/restore route, not execution of the two new H200 algorithms. New-algo numerical and graph evidence comes from the H200 lab and exact-file judge check.

No `okc` commands were run, and no existing source files were edited.
