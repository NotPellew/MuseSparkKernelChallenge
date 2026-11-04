# Independent delta review R-K (Kimi), round 5: M0b LUT fix and single-H200 rerun

Review time: **2026-11-03T06:47:31Z**, after `date -u`. Scope: the R4-to-R5 delta, the current artifacts and retained receipts. Paths below are relative to `serving/m0_20261103/` unless stated otherwise.

Evidence labels: **MEASURED(source/CPU)** means independently inspected source or an independently executed CPU-only check by this reviewer. **MEASURED(retained)** means a supplied receipt whose listed MD5 authenticated, not a compile or GPU execution by this reviewer. **UNKNOWN** means not established by the available evidence. Builder wall-time estimates and unexecuted native behavior are **CLAIMED** where mentioned.

No OKC, Git command, box/VM action, install, network request, child agent, GPU execution, CUDA compilation or Docker operation was used. CPU checks used `python3 -I` (with `-B` for later checks), the project venv with CUDA hidden for the inert diagnostic fixture, `patch` in `/tmp`, `diff`, `md5sum`, AST parsing and `bash -n`. Reviewer scripts were confined to `/tmp`; the only retained repository write is this report. Incidental Python bytecode created by early CPU checks was removed.

## Verdicts — blockers first

| Artifact | Verdict | Blockers |
|---|---|---|
| **M0b module and patch** | **CLEAN-WITH-RISKS** | **None.** The NW=16 compile fix is semantically correct, the MRND proof holds, both patches are clean and reproduce their overlays, and the retained serving SASS is unchanged. The literal NW=8 LUT source path is reordered rather than byte-identical (R5-N1), and native LUT execution remains UNKNOWN. |
| **Single-H200 qualification batch rerun** | **OK TO RUN** | **None.** The full 12-build receipt includes every stage-1 build, stage 1 still requires the LUT path rather than permitting stock fallback, and no inherent LUT self-test-bound violation or new box-time blocker was found. This approves the reviewed experiment under the operator's existing authorization and caps, not a VM start by this reviewer. |

A batch PASS would still be synthetic single-GPU qualification, not serving admission. Real-weight behavior, TP8/EP8 collectives, 60-layer exact-token agreement, TTFT and the later 8-GPU helper remain outside this verdict.

## Non-blocking findings

### R5-N1 — the NW=8 LUT source is not literally byte-identical; no serving semantic effect found

**MEASURED(source/CPU):** the new guard at `make_port_m0.py:108-114`, emitted at `out_m0b/overlay/python/sglang/srt/layers/moe/muse_spark_fast_moe.py:1392-1399` and the corresponding M0 lines, moves the `sg0/sg80` declaration before `sw1`. R4 order was `sw0`, `sw1`, `sg0/sg80`, `sg1/sg81`; preprocessed R5 NW=8 LUT order is `sw0`, `sg0/sg80`, `sw1`, `sg1/sg81`.

My small preprocessor reproduced this exact declaration reorder and no other NW=8 LUT difference. The NW=8 PRMT path is byte-identical. The moved declarations are independent (`sg0` depends on `sw0`; `sw1` depends on `sc1` and `sh`), so this is not evidence of a numerical change. Serving compiles NW=16 only, and all retained NW=16 SASS hashes match R4. Therefore this does **not** block the current batch, but the review item's literal “NW=8 path is byte-identical” condition is not met.

**Concrete cleanup if byte-preservation of the parent NW=8 source is required:** use two `#if OKC_NW == 8` regions in `lut_nw_fix()`: leave `sw1` at its original position before `sg0/sg80`, and guard `sg1/sg81` separately at its original position. Regenerate both variants and re-authenticate the resulting MD5s. Do not silently substitute this source cleanup for the already reviewed MD5.

### R5-N2 — build-matrix evidence is in `/tmp`, not the stated repository directory; run C is a superset of the box's eight builds

**MEASURED(source/retained):** `box/local_preflight.sh:24-29` passes a fresh `/tmp/m0qual_buildmatrix_*` directory to the matrix script. The authenticated `box/local_preflight_r5.log:18` names `/tmp/m0qual_buildmatrix_DmFId3`. There is no `tests/out/build_matrix/` directory and no such entries in `MD5SUMS_ALL`. I inspected the actual retained `/tmp/m0qual_buildmatrix_DmFId3/build_matrix.json` and its 12 per-build logs.

`box/m0_box.py:628-665` uses two default M0b SC6 builds plus six additional builds: four M0b plain/LUT and two M0 SC6. Thus stage 1 uses **eight** builds. The 12-cell matrix adds four M0 plain/LUT builds. This is good extra coverage, but `box/local_preflight.sh:10-12,29` should say “12-build superset; all eight box builds,” not imply that the box itself has 12 builds. `tests/box_build_matrix.py:10` already describes the superset correctly.

**Concrete evidence-retention fix:** copy the JSON and 12 logs into `tests/out/build_matrix/` before the next freeze and add them to `MD5SUMS_ALL`; correct the two wording locations. This is not needed for execution of the current pinned batch.

### R5-N3 — diagnostic retention cannot create a false PASS, but a failure-only diagnostic rerun has a budget edge case

**MEASURED(source):** `box/m0_box.py:595-616` leaves the original build record `ok=False` regardless of the diagnostic rerun's result. The stage-1 expression at `:701-705` does not consume `full_log` or any new stock-timing field. Diagnostic exceptions from the child are caught. Consequently there is no route from diagnostic retention to a false PASS.

The implementation nevertheless reruns the build child with a fresh timeout of up to `_BUILD_TIMEOUT_S` rather than retaining the first child's already captured output. A late compiler failure could therefore consume the stage's remaining 1,200-second cap and turn the reported failure class into timeout/CRASH. It cannot promote the qualification, but it can discard the intended compiler diagnostic. The diagnostic `subprocess.run` also lacks the original child's process-group cleanup.

**Concrete hardening for a later revision:** propagate the first child's complete stdout/stderr into the exception and avoid a second build. If a rerun must remain, use the remaining stage budget, `start_new_session=True`, and kill the process group on timeout. This edge case does not block a rerun whose 12 configurations have already compiled in the retained full-build receipt.

## 1. Artifact delta, LUT semantics and patch reconstruction

### Exact delta

**MEASURED(source/CPU):** for both M0 and M0b, replacing the one docstring line and applying `LUT_NW_OLD -> LUT_NW_NEW` exactly once to the frozen R4 module reproduces the R5 module byte-for-byte. Reversing those two edits reproduces R4. The generated patch delta consists only of the corresponding module hunk, its new blob ID and its line count.

- `make_port_m0.py:117-121` applies the exact-once, reversible transformation; `:181` applies it before `mrnd()` for both variants.
- `diff -rq` of the candidate trees found only the expected module, patch and `MD5SUMS` changes, apart from generated `__pycache__` directories. The three hook overlays, `port_tail_m0.py`, `box/run_m0_qual.sh` and the two 8-GPU helper files are unchanged.
- Current `MD5SUMS_ALL` is `eb61317c0c493203fd55b7d0d7b9b922`; all **133** entries authenticated. Frozen `reviewed_r4/MD5SUMS_R4` is `da1bc892860eecccc72ff0861a8a1de2`.
- Current M0b module / patch: `b3c522868335d0232812f2584137616b` / `3697f3f7ac2b1b3960c317d26235c69b`. M0: `6c0e104fc47873afa0bfa6bca7376343` / `060c623ef38b0b56e5ec33e20b012cee`. Generator: `e612fb7fb788a47a872e0a66113a4deb`. All 15 `box/PINS.md5` entries authenticated.

### NW=16 reachability

**MEASURED(source/CPU):** preprocessing `fat_compute` for both variants, both PRMT states and NW=16 leaves no `sc1`, `sw1`, `sg1` or `sg81` token. The declarations and every second-row-block use are behind `OKC_NW == 8`; see `out_m0b/.../muse_spark_fast_moe.py:1377-1426`. The new guard mirrors the existing PRMT guard and fixes the undefined-`sc1` path without replacing the LUT arithmetic.

### Patch rules and byte-exact application

**MEASURED(CPU):** `serving/tools/check_patch.py` reports CLEAN for both current patches, with no warnings or violations:

| Variant | Bytes / 737,280 | Files | Longest added line |
|---|---:|---:|---:|
| M0b | 219,834 | 4 | 367 |
| M0 | 218,810 | 4 | 367 |

I did not use the modified SGLang working tree as the base. For each variant independently, I copied the four frozen R4 overlays into `/tmp`, reverse-applied the frozen R4 patch, verified that the three recovered hook blob SHA-1s have the R5 patch's old-index prefixes (`e6cf0dd`, `97b1474`, `f6d450a`), then applied the R5 patch with `patch -p1`. Every resulting hook and module matched the current R5 overlay byte-for-byte. Scratch directories were removed. This closes patch application to the reviewed a55ab7d blobs without a Git command.

## 2. MRND proof and device-code receipts

### Token-level proof

**MEASURED(CPU):** extracting `CUDA_SRC` from the current modules, `make_port_m0.py:141-153` produces exactly M0b from M0. Independently removing the MRND define and replacing both MRND conditionals by their `#else` bodies reproduces M0 CUDA byte-for-byte. Thus the LUT transformation did not disturb the token-level MRND proof or either double-rounding site (`:2204-2213`, `:2230-2240` in the M0b module).

### R4/R5 SASS

**MEASURED(retained, independently cross-checked):** I compared every current preflight JSON with its frozen R4 counterpart by `(build tag, kernel symbol)`. All **30 kernel rows across 12 JSONs** have identical compile flags, SASS hash, instruction count, register count and spill counts. The non-PRMT, NW=16, WGS rows are explicitly present; the identity evidence is not limited to PRMT builds. `preflight/r5_chain.log:2-14` also contains **13/13** `rc=0 VERDICT PASS` pair results, including the two R4-versus-R5 LUT comparisons.

This supports the builder's narrow claim that the reviewed serving device code did not change. It is consistent with the diagnosis that `fat_compute` was not instantiated by the device-only path while full host+device compilation diagnosed it. It does **not** claim that native LUT execution has already occurred.

### Full host+device matrix

**MEASURED(retained, independently cross-checked):** `box/local_preflight_r5.log:4-17` records **12/12** successful builds, each about 34 seconds, through the modules' own `_ext`/`load_inline`. I checked every JSON row against the serving `MAIN_DEFINES`, PRMT/SC6 suffixes, Arm A suffix, MRND suffix, DQ7 addition, source-derived name hash and `sm90a` name. All names and define tuples match. All eight stage-1 configurations are present; the other four are extra M0 coverage.

`tests/box_build_matrix.py:38-55` forces capability 9.0 and calls `_ext`, whose source adds the same NS/NSF and `compute_90a/sm_90a` flags as the box (`out_m0b/.../muse_spark_fast_moe.py:3163-3194`). A fresh extension cache is used by `tests/box_build_matrix.sh:14-22`. This is valid full compile/link/import evidence, not merely `-cubin` evidence. I did not rerun the compiles.

## 3. Box diagnostics, file effects and verdict propagation

- **MEASURED(CPU):** the real `fixture_full_build_log()` passed independently. It retained both the injected `sc1` diagnostic and all 5,000 stdout characters. The supplied broader receipt reports **73/73** fixtures OK (`tests/out/box_fixtures_cpu_r5.log:98`).
- **MEASURED(source):** extra-build logs go to `out/build_fail_<variant>_<index>.log` (`box/m0_box.py:604-605`) and rank logs to `out/rank_<index>_fail.log` (`:641-643`), where `out` is the stage's fresh results `run/` directory. Tags are internally generated indices, not path input. No new arbitrary repository writer was introduced; the diagnostic child's normal compiler cache remains the pre-existing launcher-designated cache.
- **MEASURED(source):** the current `_CHILD_SRC` only imports the module, builds and reports the extension name/path (`out_m0b/.../muse_spark_fast_moe.py:3557-3563`). It does not dump environment variables or credentials. The new logs retain compiler/child output without a general redaction layer, so this is a current-path secret review, not a guarantee for arbitrary future child code.
- **MEASURED(source):** the additional stock prepare/first/second-call instrumentation at `box/m0_box.py:683-700` is beyond the brief's diagnostic-only description but is documented at `box/README.md:39`. It does not enter the stage verdict. The previous H200 stock cold-call total was **MEASURED(retained) 227.04 s**; the added second-call native cost is **UNKNOWN**, while the local stub receipt is not native timing evidence. Stage 1 retains its **MEASURED(source) 1,200 s** cap (`box/run_m0_qual.sh:244-245`).
- **MEASURED(source):** the required LUT gate remains intact. Stage 1 builds both M0b LUT configurations (`box/m0_box.py:653-665`), prepares `m0b/lut` (`:667-680`), and requires every extra build, every prepare path and every forward to pass (`:701-705`). A stock fallback sets `path_ok=False` (`:503-506`) and fails the stage. Stage 2 also includes LUT in the required inventory (`:838-842`) and applies oracle/row/expert gates (`:948-993`).

## 4. LUT self-test bound and rerun risk

**MEASURED(CPU):** I exhaustively modeled the source's LUT construction at `out_m0b/.../muse_spark_fast_moe.py:2707-2717`: all **254/254 finite E4M3FN codes** become exactly BF16-representable after multiplication by `2^64` (the two NaN codes are excluded). In particular the fixture's `0x05` is exactly `5 * 2^-9`. The LUT decode itself therefore introduces no necessary scale rounding error, and the MRND sites are independent of PRMT versus LUT scale selection.

**MEASURED(retained H200):** the failed first batch's successful M0b SC6/plain self-tests had worst reported batch `1.0e-3`, row `2.3e-3` and isolated-expert `1.6e-3`, within the unchanged bounds `1.2e-3`, `5.2e-3` and `2.8e-3` (`h200/results/m0qual_20261103T051158Z/01_build/run/stage_build.json:24-89`). Those results do not prove LUT numerics, but they provide no evidence that the common accumulation and MRND path cannot meet the bounds.

**UNKNOWN:** native NW=16 LUT forward numerics have never been measured. The local run-A LUT line uses the inert stub and relaxed local bounds, so its large printed residuals are plumbing output, not numerical evidence. I found no source-based reason to predict a deterministic LUT self-test failure and no justification for weakening the required gate. The rerun should let stage 1 and the oracle-only stage-2 LUT cases decide it.

No additional rerun-wasting defect was found. Remaining risks are the native LUT first execution, ordinary cold-start variability, the failure-only diagnostic budget edge case above, and the previously documented synthetic-data/full-depth coverage limits. The 12-build compile receipt, narrow source delta, unchanged SASS, exact LUT table and preserved fail-closed gates make the reviewed single-H200 rerun worthwhile.
