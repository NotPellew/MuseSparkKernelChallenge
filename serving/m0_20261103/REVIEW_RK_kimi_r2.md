# Independent delta review R-K (Kimi), round 2: M0b and H200 batch

Review time: **2026-11-03T03:20:26Z** (`date -u` run immediately before writing). Scope: the round-2 delta against `reviewed_r1/`, source and retained receipts only. I did not read the parallel Sol round-2 output. No GPU execution, compilation, installation, OKC, Git command, box operation, or child agent was used. CPU-only checks used `python3 -I`, `bash -n`, `diff -r`, `md5sum`, and the existing patch checker. The only repository write is this report.

Reviewed candidate: `out_m0b/.../muse_spark_fast_moe.py` MD5 `7af36a5da90cd6a4e7c3a1116cf182cd`; `out_m0b/patch_m0b.diff` MD5 `6688354c97e3bca2e1c7dcb0437f6799`.

## Verdicts, blockers first

| Artifact | Verdict | Reason |
|---|---|---|
| **M0b source** | **CLEAN-WITH-RISKS** | The round-1 source blockers are closed. I found no new serving-rule, hook, EP-map, collective, precision, or patch-scope blocker. Native sm_90a execution, real-weight numerics, graph lifetime, full startup/memory, and stock output agreement remain unqualified. |
| **Single-H200 box batch, as shipped** | **BLOCKED** | A stage `FAIL` exits with status 0, so the launcher can continue and finish with `status=0` after failed qualification gates. Fix R2-B1 before spending box time. |
| **8-GPU full-depth plan** | **BLOCKED as an item-5 / admission gate** | Missing requests and an all-stock candidate can be reported as success, and the short conversations do not exercise the judge-relevant long-context TTFT, chunked-prefill, or SWA/prefix-reuse regimes. |

M0 remains demoted to a control arm. This is a source/batch review, not release qualification. An official real TP8/EP8 serve check is still required after local qualification.

### R2-B1 — box stage failures return success

**MEASURED(source):** `box/m0_box.py:1376` maps both `PASS` and `FAIL` to return code **0**. The launcher relies on those return codes to set `STATUS` and stop/continue at `box/run_m0_qual.sh:187-194`; the summary also returns 0 unconditionally at `box/m0_box.py:1361-1363`. Thus failed numerics, soak, controls, or startup can produce a successful overall command. This is a concrete false-pass path, not a reporting nuance.

There is a related coverage hole: `mandatory_soak_complete` is computed at `box/m0_box.py:932-933`, but the soak verdict at `:934-936` does not include it. A reduced replay/size run can therefore say `PASS` while the mandatory 2,000-replay matrix is incomplete.

**Concrete fix:** map `FAIL` to a nonzero status (and retain nonzero for `CRASH`/`INVALID`), include `res["mandatory_soak_complete"]` in the non-local soak pass condition, and add a CPU regression that injects a failed stage and proves that the launcher stops and returns nonzero. Regenerate `PINS.md5`/`MD5SUMS_ALL` after the edit.

### R2-B2 — full-depth comparison and active-path accounting can false-pass

**MEASURED(source):**

- Worker exceptions are not collected and `run()` checks only `n_tokens` on rows that happen to exist (`box/full_depth_client.py:68-92`). It never requires `conversations * turns` result rows.
- `compare()` uses only the intersection of reference and candidate keys (`:115-116`), so missing candidate requests disappear from the comparison.
- `compare()` returns 0 unconditionally (`:125`), including for missing requests, output disagreement, or TTFT greater than 2x stock.
- The candidate's fast/stock log lines are merely counted into files (`box/full_depth_8gpu.sh:69-71`). There is no hard gate that all 60 NVFP4 layers activated on every one of the 8 ranks. An all-stock fallback can therefore look like a correct candidate run.

**MEASURED(CPU, this review):** with a two-request reference and a one-request candidate, the real comparator printed `exact match 1.000` and returned **0**. It compared only the surviving request.

**Concrete fix:** propagate worker failures; require the exact expected row/key set and 220 logprob tokens for every request; return nonzero for missing/non-220 requests and objective TTFT violations; require an explicit reviewed agreement decision against stock A/A rather than unconditional success. Parse per-rank/per-layer activation and fail the candidate qualification unless the intended 60 layers/rank are active (or a deliberately partial arm is explicitly labeled). Include startup and server-error health in the same gate.

### R2-B3 — the proposed full-depth workload does not measure admission-relevant TTFT/cache behavior

**MEASURED(source):** the conversations are one-sentence coding prompts plus three short follow-ups (`box/full_depth_client.py:22-32`, default `--turns 3` at `:135`). Each response is capped at 220 tokens (`:35-37`). **CLAIMED(arithmetic):** even the third turn has only about two prior 220-token responses plus short instructions—far below the 2,048-token window and the 16,384-token prefill chunk. The long-context server flags at `box/full_depth_8gpu.sh:43-47` do not create long inputs.

Consequently this plan does not exercise long first-turn prefill, chunk boundaries in a real server, contexts beyond the SWA window, representative prefix/hierarchical-cache reuse, or realistic TTFT at c=1/4/16/32. It also reports only a ratio of median TTFTs (`box/full_depth_client.py:120`), with no first/later-turn distribution or admission verdict. Graphs-off, acceptance, and clean server shutdown controls from round-1 item 5 are absent.

**Concrete fix:** use deterministic long agentic-coding fixtures with verified tokenized lengths, including contexts beyond 2,048 tokens, prefill sizes around and above 16K, and long cached multi-turn contexts representative of the serving workload. Keep the inputs identical across arms, record actual cache/prefix behavior, and report first/later-turn TTFT distributions per rung plus throughput, acceptance, token agreement, and clean health/exit. Add the graph-on/off and bucket-transition controls (the existing judge-flag run remains the primary graph-on arm). Do not tune fixtures to hidden judge data.

## Round-1 findings: closure audit

| Round-1 item | Round-2 status | Evidence |
|---|---|---|
| **M0 numerical blocker** | **Closed by demotion, not by repairing M0** | M0 is control-only (`README.md:17,25-28`). M0b retains the stock-like double rounding in the active epilogue (`muse_spark_fast_moe.py:2196-2205,2222-2228`). No M0 serving promotion should occur. |
| **Sol B1: parent re-enters JIT outside the child deadline** | **Closed** | The child reports `MSFM_BUILT` (`muse_spark_fast_moe.py:3554-3560`); the parent validates and loads that exact library with `ExtensionFileLoader` (`:3590-3601`) and populates `_LOADED`/`_EXTS` (`:3612-3619`). No parent `load_inline` remains on this path. The retained regression receipt shows no parent `load_inline`, successful import while another process held the build flock, correct DQ7/PDL state, reuse, and a red pre-fix control (`tests/out/b1_import_check_m0b.json:4-63`). |
| **Unbounded repack/self-test and GPU-hang behavior** | **Closed at source, with a small caveat** | One 1,500 s deadline covers build/repack/self-test (`muse_spark_fast_moe.py:3464-3469,3492-3494,3957-3987`); deadline misses latch later layers to stock (`:4014-4020`). The watchdog exits code 70 after another 300 s (`:3622-3628,4011-4013`). The retained fixture exited 70 in 4.4 s with the expected log (`tests/out/image_check_m0b.json:577-580`). Caveat: the final synchronize at `:3990` has no subsequent deadline check, so a call completing between 1,500 and 1,800 s can still commit after the nominal deadline. Add a final `_check_time` if the 1,500 s bound is intended literally. |
| **Aggregate-only self-test can hide a bad row/expert** | **Closed at source** | Per-row and per-expert gates are implemented at `muse_spark_fast_moe.py:3898-3922`; isolation routing covers every local expert at T=32/128 (`:3881-3889,3942-3945`). These remain kernel-vs-oracle sanity gates, not serving agreement evidence. |
| **One shared scratch set without an overlap guard** | **Closed for the declared judge configuration** | `_check_serving_mode` refuses two-batch overlap, single-batch overlap, PD-mux, and unreadable config before building (`:3538-3551`, called at `:3961`). It reads the resolved process config through `get_exec()`/`get_disagg()` (`serving/sglang/python/sglang/srt/runtime_context.py:1306-1331`), not an unrelated raw/global guess. The fields are real and default false (`arg_groups/fields/exec_.py:930-936`, `fields/disagg.py:170-173`). The router side stream joins before experts (`models/muse_spark.py:834-875`). Actual multi-rank serving still needs the full-depth test. |
| **Arm A switch / same-bank dispatch** | **Implemented; native hand-off still unmeasured** | Per-range defaults and defines are at `muse_spark_fast_moe.py:3471-3479,3512-3535`; chunk dispatch is at `:3667-3685`; env defaults are main on / small-T off (`environ.py:1775-1776`). Both extensions read the same bank. T=400 self-test coverage and the mixed box soak are appropriate probes, not yet H200 evidence. |
| **Must-measure H200 items 1-4 and 6** | **Substantially scripted, not closed** | The batch now covers most requested shapes and controls, but R2-B1 can invalidate its verdict. Coverage omissions are listed below. |
| **Must-measure item 5** | **Not closed** | The real-model 8-GPU attempt is useful in principle, but R2-B2/B3 prevent it from establishing the requested gate. The official serve check remains necessary. |

## Serving-rule compliance of the new mechanisms

**Watchdog:** `os._exit(70)` is confined to startup after deadline plus grace (`muse_spark_fast_moe.py:3622-3628`). It is a fail-fast response to a possibly unusable CUDA context, not request-dependent branching, output manipulation, or timing/harness interaction. I see no serving-rule violation. It correctly avoids pretending that a hung GPU kernel can safely fall back to Marlin. The fixture proves the timer/exit mechanism, not recovery from a real GPU fault.

**Deadline, startup, and TTFT:** the deadline and fallback run only during weight preparation. They do not move work out of timed forwards or alter the fixed judge flags. However, a **per-layer** 1,500 s deadline is not a whole-server startup guarantee. The serving run includes load/JIT/capture in its 90-minute window, and the retained check plan has a 35-minute deadline (`serving/RECON_2026-10-27.md:139-140,157-158`). Sixty later-layer self-tests, multi-rank lock waits, checkpoint loading, graph capture, and KV sizing still need end-to-end timing. TTFT after a healthy start is separate; no source evidence here proves the 2x TTFT gate.

**Overlap guard:** the guard reads the correct resolved configuration and fails closed. It is appropriate for the supplied judge flags. It is intentionally a load-time guard, not a general runtime concurrency mechanism; enabling such modes after commitment is outside the declared configuration.

**Patch/manifest checks:** **MEASURED(CPU, this review):** all 92 `MD5SUMS_ALL` entries matched. `check_patch.py` reports CLEAN for the exact M0b patch: 219,629 bytes, four allowed Python files, no removed lines, longest added line 367, and no violations. `diff -r --brief` found the expected round-2 module/env/manifest changes; no unrelated hook file changed. Python AST and shell syntax checks passed for the reviewed driver/client/module files.

## Numerics: what the looser bounds prove

### Startup self-test: useful gross/local-defect screen

**MEASURED(source):** M0b now uses aggregate 1.2e-3, row 5.2e-3, and isolated-expert 2.8e-3 (`muse_spark_fast_moe.py:3455-3461`), enforced at `:3905-3922`.

**MEASURED(retained sm_120 receipt, not WGS execution):** stock Marlin versus the M0b oracle reached 5.95564e-4 aggregate, 2.55494e-3 worst row, and 1.37259e-3 worst isolated expert (`tests/out/image_check_m0b.json:585-596`). The new limits are approximately twice those proxy errors. This is a reasonable provisional way to avoid rejecting a kernel merely for Marlin-like accumulation differences on these fixtures.

The perturbation receipts demonstrate that the new gate dimensions fire: the actual raised expert case was 3.817e-3 while batch/row checks had passed, and the actual raised row case was 7.792e-3 with batch 6.837e-4 (`tests/out/image_check_m0b.json:568-575`; stub implementation `tests/image_check_m0.py:448-464,562-594`). This validates gate wiring and those two localized error bands. It does **not** establish sensitivity to every wrong-scale, wrong-expert, stale-state, or routing bug, and it says nothing about 60-layer token agreement.

### Box M0b-vs-stock rule: screening only, not an output-match gate

The accepted box rule is **MEASURED(source)** per gated case aggregate <=1.5e-3, per-Arm-A median <=1e-3, and median bit-identical share >=0.90 (`box/m0_box.py:60-62,696-727`). It should reject the known M0 discrepancy and other gross errors. It is not a meaningful proxy for the official “nearly as well as stock agrees with itself” admission rule by itself:

1. The driver already computes direct `row_vs_marlin` and `expert_vs_marlin` (`box/m0_box.py:627-634`) but does not gate them; the verdict gates direct stock error only in aggregate at `:713-724`. Localized stock disagreement can therefore be hidden by the aggregate/median rule.
2. A 0.90 **median** bit share permits half the cases to fall below 0.90 and is looser than the retained M0b-oracle/stock fixtures (about 0.97 or higher). It is not derived from the serving judge's self-agreement allowance.
3. The retained stock A/A observation—up to 2.1e-4 relative L2 and 99.87% bit equality on one differing local pair, with other pairs equal—is **MEASURED(sm_120 controls logs)**, not an H200 stock-A/A distribution. Non-determinism rules out a universal bit-equality requirement; it does not justify arbitrary or much larger candidate divergence. The serving plan explicitly says the same (`dev/research/FINAL_PUSH_20261102/SERVING_PLAN_20261103.md:224-228`).
4. No kernel-level threshold can establish full-model token matching. The judge has no published numeric tolerance (`serving/RECON_2026-10-27.md:96-112`).

**Recommendation:** keep the existing absolute limits only as a pre-registered gross-error screen. Add same-H200 stock-A/A runs on identical inputs, and report/gate direct per-case row and expert errors against stock rather than relying on medians. Record max-absolute error as requested in round 1. Do not loosen thresholds after seeing candidate results. Final acceptance must come from full-model stock-self versus candidate agreement, not these numbers.

## Box coverage against the must-measure list

1. **Cold build/refusal:** strong source coverage: 8 racing build clients, default and alternate builds, parent import, master-off, refusal, build failure, and watchdog. Real eight-rank server startup remains separate.
2. **Native numerics:** broad offsets, shapes, routes, activation scales, Arm-A states, and synthetic early/late/plain/LUT weights. Still missing real-weight shards, intermediate gate/up-SiLU/down comparisons (explicitly acknowledged at `box/README.md:84-91`), max-absolute reporting, same-H200 stock A/A, and direct row/expert stock gates.
3. **Graph lifetime/race soak:** the default matrix is substantial: two configurations, seven T values, 2,000 queued replays, mixed layers/buckets/eager transitions, no-local/hot routes, and side-stream traffic. Include `mandatory_soak_complete` in the verdict. A side-stream copy is not a real TP8 collective; full-node testing remains open.
4. **Startup/memory:** the 60-layer warm-build synthetic test records per-layer time, peaks, scratch, banks, and chain graphs. It does not measure a stock full-model memory arm, real checkpoint loading, attention/endpoints, KV allocation, or cold full-server time to healthy. The 8-GPU run must supply those and enforce the relevant startup window.
5. **Full-depth agreement:** not yet sound for the reasons in R2-B2/B3. The released model's real BF16 endpoints and collectives are a strength of this plan, but they do not compensate for missing workload and pass-gate coverage.
6. **Performance:** graph timing, A/A, alternating order, all Arm-A combinations, raw samples, and separate nsys are present. Still required before a performance claim: the script-extracted per-operation time/wait table with reasons, roofline/time-moved analysis, busy-clock/power-cap validation, and full-depth serving TTFT/throughput. Stage 4 is correctly `REPORT`, not an automatic speed pass; the P4 summary at `box/m0_box.py:1311-1327` is informational and does not itself invalidate bad timing.

## Residual risks and required promotion gate

- **UNKNOWN:** no native sm_90a WGS result exists in this packet. Local sm_120 Marlin/oracle measurements and compile/SASS evidence are not native kernel correctness or race-safety evidence.
- **UNKNOWN:** real-weight coverage is limited to prior scale scans and synthetic real-format fixtures. Real 60-layer numerical drift, SC6 eligibility on every layer, and actual checkpoint memory peaks are unmeasured.
- **UNKNOWN:** real TP8/EP8 collective behavior, rank-specific activation/fallback, full-server startup, KV capacity, output agreement, exactly 220 tokens on every request, TTFT <=2x stock at every rung, and throughput.
- The deadline/watchdog reduce hang risk but do not prove bounded whole-server startup. Add the final post-synchronize deadline check for literal semantics.
- The short greedy full-depth fixtures would not cover hidden sampling parameters or long-context behavior even after their comparator bugs are fixed.

**Bottom line:** M0b remains **CLEAN-WITH-RISKS** at source level; the round-1 fixes are real and the watchdog/config guard are serving-rule compatible. The box is **BLOCKED as shipped** by a concrete false-success exit path. Fix R2-B1 before running it. Fix R2-B2/B3 before treating the 8-GPU plan as item-5 or serving-admission evidence, and treat the current numerical thresholds as screening rather than proof of stock output match.
