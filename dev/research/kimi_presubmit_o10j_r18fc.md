problems/decode_layer/cand_o10j_cz_frozen.py — **NEEDS FIX** — the DFL counter fix and all requested functional/replay checks pass, but the cold-prepare guard still permits Marlin JIT through warm-up fallbacks, and its on-disk probe can return a dangerous false `True` for a non-current `.so`.

problems/moe_w4a16/cand_r18_fc.py — **CLEAN** — the `_validate_table` counter fix passes fault injection, the other two self-test handlers cannot create stale DFL counters in this frozen build, and all requested tests pass.

## Issues

### MAJOR — o10j suppresses only the SAFE_PLAN reference, not later prepare-time Marlin execution

- **Locations:** `problems/decode_layer/cand_o10j_cz_frozen.py:11278-11298` (guard and warm loop), `:11223-11229` (`_fallback_chain`), and `:6809-6813` (the actual Marlin call).
- With `_marlin_jit_ready()` false, `ref=None` correctly suppresses the initial SAFE_PLAN snapshot. It does **not** remove or rewrite the later `_fallback_chain` entries with `moe="marlin"`, including `SAFE_PLAN`. If the MS candidates raise or exhaust their shared-memory retries, `_run_checked` executes those Marlin candidates even with `ref=None`. On a cold cache, the first such execution enters the same `moe_wna16_marlin` JIT that took about 217 s in the H200 trace.
- I confirmed the control flow on the exact candidate with the real `_fallback_chain`, `_warm_plans`, and `_run_checked`, a mocked false guard, and review-injected MS snapshot failures. The snapshot MoE sequence was `['ms', 'ms', 'marlin', 'marlin', 'marlin']`, and the selected plan became `moe="marlin"`. Only the expensive external Marlin call was mocked; the branch selection was the candidate's own.
- The same hole exists when `_ms_setup` returns `None`: `use_ms` is then false at `:6724`, so even a plan saying `moe="ms"` uses `_experts_marlin` at `:6810-6812`. That can affect `_a9_gate` as well as the first warm-up candidate; it is not limited to SAFE_PLAN.
- **Likelihood:** low on the observed successful H200 route. The cold trace had successful a9 and DFL checks and no warm fallback before the original reference JIT, and the local exact-file checks also take the primary plans. Thus the normal cold-container case is improved as intended. Nevertheless, this is the exact fallback path meant to handle prepare failures, and it can still add ~217 s and exceed 300 s. The new guard is therefore not a complete cold-prepare fix.
- **Fix:** when the module is not ready, prevent **all** prepare-time Marlin execution, not just the reference. For example, use an MS/non-Marlin safe fallback in `_fallback_chain` and handle `state["ms"] is None` explicitly (or skip affected warm checks). Re-run a forced-primary-failure cold-cache probe after the change.

### MINOR — o10j's disk probe can say “built” for an artifact that the current JIT request will not use

- **Location:** `problems/decode_layer/cand_o10j_cz_frozen.py:11245-11264`.
- The recursive scan accepts any non-empty `.so` whose relative path contains `moe_wna16_marlin`, under any of the environment root, the default home root, or `cache_root()`. It does not establish that the artifact has the current target/build/dependency key, specialization, source version, or even that it is loadable. The supplied U4 mock explicitly demonstrates that an arbitrarily named `module.so` under a matching directory is enough for `True`.
- SGLang's content-addressed cache selects artifacts by target, build key, and dependency state ([cache layout](https://raw.githubusercontent.com/sgl-project/sglang/main/python/sglang/kernels/jit/utils/compile/cache.py)). A stale artifact from another architecture, source/build configuration, or specialization can therefore make this guard return `True` while the actual request still compiles. Scanning all three roots also means an old artifact in one root can override the fact that the configured root is empty.
- This cannot cause a false `True` in the stated truly empty cold judge cache, and an artifact just built by the matching baseline request is the safe case. It is a stale/shared-cache or interrupted-cache risk, but it is the dangerous direction called out in the review request. Prefer SGLang's own current-key prebuilt lookup; otherwise answer `False` rather than trusting name plus nonzero size.
- Exception behavior is otherwise conservative: my six injected import/cache/filesystem failure probes returned `False`, and the guard did not invoke the mocked JIT. One literal corner remains: the inner `cache_root()` exception is deliberately swallowed, so if another root contains a matching `.so`, that internal exception need not force `False`. This should follow the same “any doubt means False” policy.

No BLOCKER, MAJOR, or MINOR issue was found in `cand_r18_fc.py`.

## Exact-delta verification

- Final identities, unchanged from the start of review:
  - `cand_o10j_cz_frozen.py`: MD5 `721a9754c395df3b0e30dd363e69f8a0`; SHA-256 `0c3f44052f87ddf84b1622445903fbaa644f24dcc00fae0a3c85294150d052d3`.
  - `cand_r18_fc.py`: MD5 `0bd5ee96e1fb4e2fd9c1cc164d123329`; SHA-256 `074ff202a2335273d29e08dfc758d6f2a4ed3e16895e1e8b10dcb652c04084b8`.
- I independently diffed o10j against o10i and r18_fc against r18_fb. o10j changes only the DFL reset, Marlin helper/guard condition, and associated comments; r18_fc changes only its DFL reset and comments.
- Regenerating both into `/tmp` with `o13/make_o10j.py` and `r18/make_fc.py` reproduced the candidates byte-for-byte. Their exactly-one-match assertions held.
- An independent AST/literal comparison found all **13/13 CUDA-like source strings** in decode and **3/3** in MoE byte-identical to their bases. These cover the `_ms_*`, projection, attention, LT, CZ, and MoE CUDA/host/pybind sources. No device source changed.

## DFL fault injection

Each row used the implementer's real fault-injection driver and real candidate exception handler. The victim used another DFL bucket, fresh routing, NaN-poisoned allocator blocks, and comparison against the same kernels with DF off. Three trials were run per row.

| Candidate / injection | Result after handler | Next DFL victim |
|---|---|---|
| o10j exact, after K1 | 3/3, **0/32 counters nonzero, sum 0** | 3/3 exact, relative L2 **0.0** |
| o10j exact, after K2 / before combine | 3/3, **0/32, sum 0** | 3/3 exact, **0.0** |
| o10j 40 us slow-producer copy, before combine | 3/3, **0/32, sum 0** | 3/3 exact, **0.0** |
| r18_fc exact, after K1 | 3/3, **0/32, sum 0** | 3/3 exact, **0.0** |
| r18_fc exact, after K2 / before combine | 3/3, **0/32, sum 0** | 3/3 exact, **0.0** |
| r18_fc 40 us slow-producer copy, before combine | 3/3, **0/32, sum 0** | 3/3 exact, **0.0** |

The injected bucket was turned DF-off in every non-control trial, and the victim completed with its counters back at zero. The slow-producer rows make the original stale-counter race timing-visible rather than relying on a naturally fast producer.

## Marlin guard and other prepare paths

- All supplied mock tests in `o13/test_marlin_guard_o10j.py` passed: missing/empty cache, unrelated or zero-size artifacts, named artifacts in default/environment/`cache_root()` locations, already-filled in-process cache, no SAFE snapshot when not ready, exactly one skip log, and unchanged local self-check behavior.
- Additional review probes injected exceptions in `cache_info`, `cache_root`, `expanduser`, `isdir`, `walk`, and `getsize`; all six returned `False` when no other usable root was present. No guard path invoked the fake JIT.
- With the guard false, `_warm_plans` still executes candidates for compile/OOR validation, but it no longer performs the SAFE_PLAN numerical comparison. Independent validation remains: `_ms_df_check` compares DFL against DF-off eagerly and under graphs, and `_a9_gate` compares every adopted a9 route against the same plan without that route. LT/CZ also retain their own checks. These other checks do not close the Marlin fallback issue above.
- `_marlin_bank` still calls `prepare_moe_nvfp4_layer_for_marlin`, whose `gptq_marlin_repack` has a separate JIT. The supplied cold H200 trace shows this build before the MS build, with the first budget line at **6.3 s**; it is not the ~217 s `moe_wna16_marlin` build seen later at warm-up. I found no evidence that this short repack JIT alone threatens the 300 s limit.
- The tuning-only SAFE_PLAN uses are disabled in this frozen file (`TUNE=False`). The remaining relevant cold-JIT entries are the warm fallbacks and the `ms=None` path described in the MAJOR issue.

## r18_fc's other exception handlers

- **Fused-combine self-test (`:2548-2568`):** this exact file has `FEATURES['FUSE'] = 0`, so the handler is entered through the deliberate `compiled out` exception before a fused call. Even in a FUSE-enabled build, `_fused` forces `df=0` when `fz` is set (`:2341-2344`) and returns before the separate combine. Such a call cannot increment `rdy`; its arrival counters are the separate per-token `cnt` buffer. No additional `rdy` reset is needed here.
- **Mega self-test (`:2569-2588`):** `MVARIANTS=[]` in the frozen candidate, so this block is skipped. The negative-variant branch in this file also selects fallback3 with `df=0`; it is not a DFL release path.
- The outer prepare failure selects torch/SGLang rather than continuing to use the fused DFL state. The newly fixed `_validate_table` handler is the one that retries and later continues using DFL, and it now clears the counters before either fallback branch.

## Correctness and fresh-input graph replays

Every scored graph was captured once. Each replay copied newly seeded inputs into static buffers, flushed 256 MiB for cold L2, replayed, synchronized, and ran the full local `reference.check_implementation`. DFL counters were checked after every replay.

| Suite | Result |
|---|---|
| o10j, all 12 scored decode/verify shapes, sliding + full | **240/240 PASS** (20 fresh replays per shape), zero counter violations |
| r18_fc, all six scored bs shapes `{1, 16, 32, 8, 128, 256}` | **120/120 PASS** (20 fresh replays per shape), zero counter violations |
| r18_fc, five standard local judge-like tests | **5/5 PASS** |
| o10j, standard local tests other than the 1M-context case | **12/12 executed cases PASS**, eager + graph |

The decode 1,048,576-token full-attention test was attempted in the full suite and again in a fresh process. Both attempts stopped with CUDA OOM before a correctness comparison while another server held about **5.9 GiB** of the 15.46 GiB GPU. I do **not** count that case as passing or as a candidate correctness failure; it remains locally unverified. This does not affect any requested scored-shape replay.

## Scope and limits

- Runtime used `.venv-judge/bin/python`, `CUDA_HOME=/usr/local/cuda-13.4`, and `dev/gpurun` for the GPU/test jobs. Review-only generated copies and probes were confined to `/tmp`; no existing source file was edited.
- I did not run `okc` and did not read any file named `PRESUBMIT_*`. Judge checks `dbf85abcde8d4492` and `72ff1b0bc36a4429` were supplied as queued by the orchestrator, not as results reviewed here.
- Local execution is RTX 5070 Ti / sm_120 without SGLang installed. The real SGLang/H200 cold prepare was therefore audited through the candidate control flow, mocks, and supplied H200 trace, not rerun locally. As in the base review, local large-a4 shapes can select fallback3 because of the smaller opt-in shared-memory limit; these results are not a substitute for native H200 execution of those kernels.
