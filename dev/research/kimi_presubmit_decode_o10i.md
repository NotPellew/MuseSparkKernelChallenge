NEEDS FIX — one exceptional-path DFL counter-cleanup bug can cause a wrong subsequent MoE result; all normal-path, SASS, repack, replay, rules, and prepare-budget checks passed.

## Issue

### BLOCKER — a self-check exception can leave stale DFL release counters and invalidate a later call

- **Location:** `problems/decode_layer/cand_o10i_cz_frozen.py:3532-3536` (the `_ms_df_check` exception handler), with the only normal reset at `:2742-2743` and the next consumer poll at `:2331-2333`.
- **What is wrong:** if K1/K2 have launched but an exception occurs before `ext.combine` at `:3627`, the combine's `rdy` reset never executes. The handler synchronizes and changes only the current bucket to DF-off; it does not clear `st["rdy"]`. A later DFL bucket can therefore see an old count greater than its required count and read `inter` before its producer finishes. The normal NOPOLL/numeric-failure path does reset counters, but the exceptional fallback does not satisfy the requested “counters reset on every path” invariant. This code is inherited from o10h, but it is present in the reviewed candidate and is a correctness hazard.
- **How confirmed:** using the exact candidate, I injected one review-only exception after the real T128 K2 launch and before combine. `_ms_setup` returned with T128 DF-off but **30/32 counters nonzero, sum 1920**. The next T32 DFL call happened to be exact without artificial delay, showing that the stale state does not fail deterministically at normal timing. Repeating with only the established 40 us slow-producer mutation on every fifth K1 CTA made that same next call **wrong, relative L2 0.431872**, versus 0 for its DF-off reference. The call then cleared the counters, confirming the mechanism. On sm_120, T128 was the last locally executing DFL self-check before the T256 shared-memory fallback; on a device where a later DFL check succeeds it can clear the stale state, but an exception at the last DFL bucket has the same defect by direct control flow.
- **Fix:** add `st["rdy"].zero_()` immediately after the synchronization in the `_ms_df_check` exception handler, before continuing to another bucket or returning the state:

  ```python
          except Exception as ex:  # noqa: BLE001
              ok, msg = False, msg + f" ERR {type(ex).__name__}: {str(ex)[:80]}"
              torch.cuda.synchronize()
              st["rdy"].zero_()
  ```

  I applied this one line only to a temporary review copy. The same exception-plus-slow-producer probe then returned **all counters zero**, and the next DFL call had relative error **0.0**. No CUDA source or plan change is needed. Re-run the targeted check and an exact-file judge check after applying it to the candidate.

No other BLOCKER, MAJOR, or MINOR issue was found.

## Scope and provenance

- Reviewed file: `problems/decode_layer/cand_o10i_cz_frozen.py`.
- MD5: `7ac7b65d6ed8adcd2f4bb8b7d23b5f3d` (matched at the start and end of review).
- SHA-256: `855ed9d54236b9a7958bacc2320dc75337a1aea689b386b5fc9c923a64372ffd`.
- Regenerating with `o13/make_o10i.py` from `cand_o10h_cz_frozen.py` reproduced the candidate **byte-for-byte**. The diff has only the documented MoE-block changes, the bucket-table changes, `PREP_EST_S["ms"] = 59.0` at `:10571`, and comments/docstrings. Other per-T plans are unchanged; all tuning flags remain false.
- `o13/ms_snapshot_r18fb.py` and `problems/moe_w4a16/cand_r18_fb.py` are byte-identical, with the expected SHA-256 `34dd0424aa054c48ecf000b7c5eabb170708d8f401414e28302083fb0e722036`.
- An independent AST/literal comparison found that the layer's `CUDA_SRC`, `HOST_TMPL`, and `PYBIND` match r18 after exactly the three documented BF16 post-expert-norm edits. There were no unexplained device-source differences.
- Supplied judge result reviewed, not rerun: check `6ae1ab0c5dfe4791`, **1.8054x, 13/13, prepare 208.2 s**. I did not invoke `okc`, read any `PRESUBMIT_*` file, or modify an existing source file. Review helpers and hooked copies were created only under `/tmp`.

## Lossless repack and weight precision

I independently inverted the layer's actual packed-code and scale permutations; this was not a comparison of the candidate against itself.

- Covered all 32 local W13 experts and all 32 local W2 experts: **201,326,592 packed 32-bit words** and **100,663,296 scale bytes**.
- Recovered code nibbles and scale bytes matched the originals with **zero mismatches**. There were **zero zero-scale groups** in the real weights, so no don't-care code canonicalization was involved. Global scale multiplication by 256 followed by division by 256 was bit-exact.
- Packed storage remains four bits per NVFP4 code, scales remain uint8, and global scales remain FP32. No weight is stored at a wider or reduced precision.
- `post_expert_norm` arrives as BF16 and is kept as BF16 at `:3569`. The combine takes a BF16 pointer and forms `1 + w` in FP32 at `:2738-2741`; host launch checks require BF16 at `:3037`.

## sm_90 SASS and PDL/DFL ordering

I rebuilt both exact sources locally with CUDA 13.4 for `compute_90/sm_90`: the layer's actual 14 GEMM variants plus two combine forms, and r18's 25 GEMM variants plus two combine forms. Builds took 27.2 s and 30.7 s respectively.

- **16/16 layer functions matched r18**, including instruction text and raw instruction encodings. One initial apparent difference was only `cuobjdump` trailing padding/blank-line formatting; all 1,720 instructions in that fallback3 function were identical. The rebuilt layer dump also matched the supplied o13 dump 16/16, and the rebuilt r18 dump matched its supplied dump 27/27.
- All five DFL K1 variants passed the path-sensitive release audit: **`STG < BAR.SYNC 0 < MEMBAR.ALL.GPU < REDG` on every path** to a release.
- All four DFL K2 variants passed the path-sensitive acquire audit: every dependent `LDGSTS` follows `LDG.E.STRONG.GPU` plus `CCTL.IVALL` (72/48/24/24 dependent reads in the a2/n2/n1/KS4 forms).
- The pre-wait inventory covered all 14 GEMM functions. K1 has only the five routing/id constant loads and shared routing atomics before its wait; K2 adds only the permitted W2 prologue loads. **No x/inter `LDGSTS` or other predecessor-output load occurs before the applicable wait or acquire poll.**
- The conservative audit's reported reachable `ACQBULK` under `dflow != 0` was manually checked in SASS: the preceding predicate branches over it for the dataflow path. It is not an executed wait on that path.
- Forward progress is supported by the occupancy-bounded K1 grids, the final-task lazy flush, and K2's `__nanosleep(128)` polling loop. K1 never waits for K2. The slow-producer and NOPOLL runtime controls below exercise this mechanism rather than merely inspecting it.
- The combine resets counters after its PDL wait and before dependent y reads on every completed DFL call. The only missed cleanup is the exceptional path described in the blocker.

## Fresh-input graph replays and poison controls

Every stress replay captured `kernel_fn` once, copied newly seeded tensors into the static inputs, read a 256 MiB L2-flush buffer immediately before replay, and ran the full problem `reference.check_implementation` on that replay. It also required `state["ms"]["rdy"]` to be zero afterward.

| Suite | Result |
|---|---:|
| Exact cz candidate, local 13 judge-like tests, eager + graph | **13/13 PASS**, including 300K sliding and 1,048,576-token full contexts |
| Exact cz candidate, requested full/sliding T matrix | **160/160 replays**, zero failures and zero counter violations |
| Exact cz slow-producer copy, 17 cases, eager + graph | **17/17 PASS** |
| Exact cz slow-producer copy, fresh/cold/reference-checked replays | **85/85 PASS**, zero counter violations |
| NOPOLL with DF self-check enabled | T4/T8/T32/T128 turned DF-off; **17/17 PASS** |
| NOPOLL with DF self-check disabled | **17/17 FAIL**, as required for a sensitive negative control |

The 32-case exact-file matrix covers every requested token count in both full and sliding modes: **T = 1, 4, 5, 8, 9, 16, 17, 32, 33, 48, 64, 128, 129, 256, 264**, with the additional T8 verify form. This explicitly adds the T48 coverage missing from the existing gate script. Five fresh replays were run per case.

The 40 us producer delay leaves the DFL self-check enabled at T4/T8/T32/T128 and all reference checks pass. NOPOLL produces large self-check errors, routes those buckets to their DF-off entries, and makes the layer pass; disabling that fallback exposes NaN/Inf or large numerical errors in every negative-control case.

## Prepare time and late failures

I ran the actual candidate prepare logic under the existing virtual slow-node clock, charging full build time before each injected late failure and then checking all 12 scored cases eagerly and as CUDA graphs. These are conservative route-decision simulations, not physical slow-H200 measurements.

| Scale / injected failure | Simulated prepare | Correctness |
|---|---:|---:|
| x1.00, none | 221.7 s | 12/12 |
| x1.00, late CSL2 + SWV | 227.9 s | 12/12 |
| x1.00, late CZ | 214.1 s | 12/12 |
| x1.15, none | 221.2 s | 12/12 |
| x1.15, late CSL2 + SWV | 245.9 s | 12/12 |
| x1.30, none | 231.9 s | 12/12 |
| x1.30, late CSL2 + SWV | **277.9 s** | 12/12 |
| x1.30, all optional builds late | 277.8 s | 12/12 |
| x1.30, late mandatory C1 + SL and CSL2 + SWV | **277.9 s** | 12/12 |
| x1.30, late MS | 237.5 s | 12/12 |

The worst measured simulated case is **277.9 s**, below 300 s. Failed optional modules are pruned to board routes; the late-MS case uses the documented Marlin fallback. CZ is skipped on the slower scenarios as designed. All ten scenarios passed all correctness checks.

## Rules review and fallback routing

- **CUDA graphs / fresh inputs:** the exact candidate captured and replayed successfully throughout the suites above. The normal frozen timed path has no host synchronization, input-value host branch, or input-derived cache. Synchronizations in `_ms_df_check`, tuning, and prepare are untimed; the `dbg` synchronization in `_layer` is used only by prepare's `_snapshot` diagnostics and is absent from the frozen state.
- **Precision and every key:** attention, FP8 KV-cache, and query code are byte-untouched from the CLEAN o10h board file. The o10h review's E4M3-or-better query and all-key evidence therefore applies directly. The new exact-file checks include full/sliding long contexts, `kv_scale = 1/64`, new-cache validation, and routing/output checks on every replay.
- **No prohibited facilities:** static inspection found no reference/harness import, timing patch, harness-frame access, network use, process creation, or loaded-module patch. Native CUDA extension construction is through `load_inline`; the cuBLASLt helper resolves the already loaded math library within that extension.
- **Frozen:** `TUNE`, `_ms_TUNE`, and the optional sweep flags are false; only the documented MoE table and prepare estimate differ from o10h.
- **Fallbacks:** DF self-check failure selects the same kernels with DF off; shared-memory overflow selects fallback3; MS unavailability selects Marlin; failed or unadmitted optional builds are removed from plans or reset to board routes. The prepare matrix exercised these routes and passed correctness after each failure.

## Local coverage limits

Local execution was RTX 5070 Ti / sm_120 with a 101,376-byte opt-in shared-memory limit. At T256 the a4 dequant-once K1 needs **107,456 bytes**, so the exact local file uses fallback3; the T256/T264 a4 execution and its native H200 DFL behavior remain **judge-only** from this review. The a2 K1/K2 at T32/T128 fit and execute locally (52,032/54,720 bytes).

Native H200 timing, FA3/WGMMA behavior, cuBLASLt selection, and CZ cluster co-residency were not inferred from sm_120 results. The supplied passing H200 check covers the scored candidate, but was not rerun. Local sm_90 compilation establishes the SASS facts above; it is not an H200 runtime substitute.

**Bottom line:** normal candidate evidence is strong, but do not submit this exact file without the one-line exceptional-path `rdy` cleanup and its targeted recheck.
