# Independent review: stack10rnx2 / stack10rnx2w and the first cold/warm correctness jobs

Reviewed 2026-10-31 11:08 UTC. Read-only candidate and job review with CPU-only AST/source probes. No subagent, GPU, H200/SSH/queue, okc, git, install, external message, candidate-module import, or CUDA compilation was used. Only this report and `/tmp/stack10rnx2_review_probe.py` plus its temporary fixtures were written. Other files were preserved.

## Verdicts

- **`cand_stack10rnx2.py`: NEEDS FIX as a candidate.** B1, S1 and the active frozen-path B2 defects are fixed in source, and N2/N3 remain addressed in their previous scopes. It remains a **multi-layout price/control diagnostic**, not a portable serving candidate. The broken no-bank fallback and fail-open partial MoE check also need repair.
- **`cand_stack10rnx2w.py`: NEEDS FIX as a candidate.** Its WGS-only branch retains one agent layout only in the narrow healthy, PRMT-accepted, no-Marlin-bank state. Ordinary warm prepare, MoE fallback, and rejected PRMT violate the one-layout requirement.
- **J3 cold: NOT RUN-READY.** It can become a useful bounded **diagnostic** after the gate fixes below. Its current PASS does not establish the intended MoE route or prove that no SGLang compilation was attempted. A measured `prepare_full_s <= 270` would be an empirical result for that draw, not a prepare-time bound.
- **Warm J1b with `expect_stack10rn_family.json` for both files: NOT RUN-READY.** It has no rnx2w layout/main-route assertion, unconditionally requires `bank=true`, and can turn an allowed unknown/cold probe policy into a fake correctness FAIL. It also lacks the template's post-restart warm-up unless root supplies that externally.

Neither file is cleared for okc check/submission or portable-candidate acceptance by this review. A repaired J3 may still run explicitly to measure cold correctness, actual prepare time, and WGS-at-small-T behavior without certifying candidate acceptance.

## Severity-ranked findings

### F1 — BLOCKER: rnx2w does not retain exactly one MoE layout in ordinary and fallback states

**Sites:** `problems/decode_layer/stack/stack10r/cand_stack10rnx2w.py:13394-13422`, `:14376-14402`, `:14730-14745`, `:14754-14766`, `:14795-14802`.

The WGS-only branch does materially reduce `st["ma_w"]`: slots 12/13 hold the WGS codes-plus-scales copies and the other full-layout slots are aliases of one 16-byte placeholder (`:13394-13403`). This is a real layout reduction, not just the `NP_WGS_ONLY` name. But the same prepare subsequently does this:

1. **Healthy warm state:** a warm probe plus bank admission calls `_marlin_bank` at `:14762-14763`. The returned bank owns separate Marlin weight tensors at `:14397-14402`, while the WGS copy remains in `st["ma_w"]`. Thus the normal warm rnx2w state has **two full MoE representations**. Two representations are 1.6875 GiB/layer, or 101.25 GiB over 60 layers, before dense weights/KV/scratch; more importantly, it directly violates the one-layout rule.
2. **Sweep/self-check fallback:** `_ma_prepare` has already retained WGS when a sweep failure makes `ma_ok=False` (`:14730-14745`) or when `np_moe_bad` makes the bank mandatory (`:14795-14802`). The mandatory bank is added without releasing WGS, again leaving two layouts.
3. **Rejected PRMT:** `st["ma_sfx"]` is empty, so `_ma_prepare` takes the `else` at `:13404-13422` and retains packed, fat, unit, and, when enabled, WGS representations. That is the rnx multi-layout state, not a one-layout generic fallback. Four representations are 3.375 GiB/layer = 202.5 GiB/60 layers; a bank is additional.

The original full checkpoint code/scale tensors are **not** additionally retained by this candidate's returned `st` in the healthy WGS/no-bank branch. The remaining aliases there are the tiny FP32 global scales and BF16 post-norm (`:13397-13398`), and the temporary torch-reference dequantization cache is cleared at `:15228`. Caller-owned input weights and serving's need to drop checkpoint aliases are separate integration concerns. These alias facts do not cure the Marlin-bank and rejected-PRMT cases.

**Cheapest proof:** direct source lifetime tracing above; no GPU allocation is needed. The bank is a separately returned dictionary of repacked tensors, not a view of `ma_w`.

**Fix direction:** in PRMT/WGS-only mode, do not build the optional warm bank. If the main build is rejected after WGS allocation, release the agent layout before committing to Marlin. For rejected PRMT, choose one generic representation and one main/fallback build at every T rather than the rnx branch. Preserve exactly one layout on every commit path; a fallback that cannot be constructed must fail explicitly, not retain/use two layouts.

### F2 — BLOCKER: a failed mandatory bank can re-enable a disabled or known-bad agent backend

**Sites:** `cand_stack10rnx2w.py:14754-14761`, `:15768-15780`, `:15815-15827` (same lines in rnx2).

`_np_bank` catches every exception and leaves `st["bank"] is None`. Backend selection then oscillates between Marlin and agent at `:15768-15774`.

Concrete cases, using the exact statements:

- `moe="marlin"`, `ma_ok=False`, `bank=None`: `:15769` changes to agent, `:15771` changes back to Marlin, and `:15773` changes to agent again. The final `use_ma=True` path reads `state["ma_w"]` at `:15824`. If the MoE build was off, `_ma_prepare` never ran and this key is absent; if the sweep failed, the agent is used despite `ma_ok=False`.
- `moe="agent"`, `ma_ok=True`, the current build is in `np_moe_bad`, but mandatory bank construction failed: the Marlin override at `:15775` requires `bank is not None`, so the known-bad agent remains enabled.

A CPU evaluation of those exact predicates produced `agent`, `agent`, and `marlin` respectively for no-bank/ma-off, no-bank/known-bad, and bank-present/known-bad. This is a source control-flow proof, not an H200 failure observation.

**Fix direction:** replace the toggles with one terminal choice: use agent only when `ma_ok` and its current build is not bad; otherwise use Marlin only when a bank exists; otherwise raise a clear no-backend error during prepare. Do not silently run a disabled, missing, or rejected implementation. Record bank-build failure in the receipt.

### F3 — HIGH: the 270 s mechanism is conditional admission, not a bound; partial MoE validation fails open

**Sites:** `cand_stack10rnx2w.py:14717-14725`, `:14813-14831`, `:15032-15040`, `:15058-15078`, `:15200-15204`, `:15228-15231`.

The source honestly states the limitation at `:15036-15040`: optional steps are admitted only when `elapsed + estimate + tail <= 270`; there is no preemption. Therefore the following remain possible:

- a mandatory cold Marlin bank at `:14759-14761` or `:14798-14802` invokes SGLang JIT without a time bound;
- cold Triton compilation in warm-up and the attention self-test/guards at `:14813-14822` is unbounded;
- any admitted step can exceed its estimate, and `_np_moe_ref` has no intra-T timeout;
- extension threads are joined only until 190 s. A live thread continues its `load_inline`/nvcc after that deadline and can finish/import after prepare has returned (`:14717-14725`). The current state's component is disabled through `np_off`, `att_ok`, and `ma_ok`, which protects ordinary dispatch, but it does not stop background work or global extension-cache mutation.

There is also a correctness-specific fail-open: if the MoE check crosses `t_end`, it breaks at `:15200-15204`, then stores the currently empty/partial `bad` set at `:15229`. Builds and token ranges never checked are consequently treated as not bad and stay enabled. `np_moe_bad=[]` is not evidence of complete validation. This contradicts the broad “safe default” wording for budget-limited preparation.

J3's `prepare_full_s` check is therefore the right kind of **empirical gate**, but it cannot prove an intrinsic 270/300 s bound. Likewise, J3 C2 records only new `load_inline` calls after prepare; it cannot see a previously started call completing later. A qualifying receipt should have `builds_late=[]` and `builds_err=[]` (the expected `att_ok=ma_ok=true` already excludes the ordinary late-component states).

**Fix direction:** report the feature only as admission control. For a hard serving bound, mandatory paths must use prebuilt/AOT artifacts or a stock fallback that needs no JIT; do not add a candidate-spawned watchdog process to evade the process rule. Track and return the exact checked build/T set, and disable every unvalidated build/range or mark the check incomplete rather than passing it. Do not return a qualifying state with live compiler threads.

### F4 — HIGH: J3 accepts wrong routes and an unproven cold-no-compilation state

**Sites:** `dev/research/portable_jobs_2026-10-31/j3_cold/expect_j3_cold.json:1-3`, `j3_gate.py:27-63`, `j3_job.sh:25-42`.

The expectation says bank/bfp/RR/v18/Lt/MoE-bad state is “gated by `j3_gate.py` from the receipt,” but `j3_gate.py:49-55` only copies those fields into a report. It never checks `variant`, `moe_layout`, per-T MoE build, conditional admission consistency, or `np_moe_bad`.

The following CPU fixtures against the unchanged gate demonstrate the gap:

- `moe_layout="rnx"` in an rnx2w receipt: **PASS**;
- `mandatory=["bank"]`, `np_moe_bad=["main"]`, a synthetic driver INVALID, and no `.so`: **PASS**;
- `prepare_full_s=NaN`: **PASS**, because `NaN > 270` is false;
- `sgl_jit="unknown"`: **FAIL**, not INVALID, although the test condition was not established.

C5's absence of a `.so` at `j3_gate.py:56-58` is only an artifact check. It does not prove no compiler was attempted: a failed build can leave no `.so`. In particular, a mandatory cold bank followed by the F2 fallback behavior is a concrete route by which compilation failure need not produce a J3 ERROR. The gate also records `info["invalid"]` and the shell records the driver rc without using them. The current sealed driver's non-C1 INVALID is its warm-cache `P` precondition, which is intentionally inapplicable to P3's torch reference; the correct fix is to waive only that specified P reason, not every driver INVALID.

The good structural parts are real: fresh output directory refusal, per-candidate empty ext/Triton/SGLang caches, candidate and checker hashes, 36 eager + 36 graph count checks, ERROR-as-INVALID, a 1500 s driver timeout per candidate, and a separate gate. These do not supply the missing route and no-compile proof.

**Fix direction:** use per-candidate expectations. Require rnx2 `moe_layout="rnx"`; on the PRMT-exact test weights require rnx2w `moe_layout="wgs_only"`, `np_moe_bad=[]`, and `_np_moe_build_of(T)=="main"` for every scored T, especially 1/8/16. Require the receipt variant to match its tag, finite `0 <= prepare_full_s <= 270`, and empty late/error sets. Validate each admitted/skipped field against the actual receipt rather than merely printing it. Treat unknown probe state or failure to establish coldness as INVALID. Reject mandatory cold-bank/JIT attempts explicitly and instrument the SGLang build entry point; keep the `.so` scan as a backstop, not the proof.

### F5 — HIGH: warm J1b's shared expectation is neither candidate-specific nor layout-aware

**Sites:** `dev/research/portable_jobs_2026-10-31/j1b/expect_stack10rn_family.json:1-4`, `j1b_driver.py:184-192`, `j1b_job.sh:29-43`.

The shared expectation requires `bank=true` for both candidates and contains no `moe_layout` or per-T MoE route. The driver's final-state dictionary likewise omits `st["prep_receipt"]`, `moe_layout`, `sgl_jit`, and checked coverage. It therefore cannot distinguish rnx2's small-T tiny/tiny2/mid route from rnx2w's intended main-WGS route.

Two different errors follow:

- With a working warm probe, rnx2w is driven into the F1 two-layout state and the job treats that as the desired state.
- If SGLang lacks the crash flag or the cache cannot be probed, the candidate deliberately keeps `bank=None`; the expectation reports G3 FAIL. That is an environment/probe precondition result, not a kernel correctness failure. An unexpected cold result against the prechecked warm cache should likewise be diagnosed as INVALID rather than silently relabeled a numerical FAIL.

`j1b_job.sh:29-37` also has no throwaway warm-up after a VM restart. Root may satisfy that externally, but the packaged command is not self-contained under `h200/spec/RUN_TEMPLATE.md:12-15`.

**Fix direction:** read and gate the full prepare receipt in the driver, use separate rnx2/rnx2w expectations, and make bank expectation conditional on `sgl_jit` and actual admission. Add rnx2w `wgs_only` and all-scored-T main assertions. Keep unknown/cold probe outcomes distinct from semantic FAIL. Add a separate throwaway warm-up that cannot populate the measured per-side caches, then reseal the changed driver/expect closure and use fresh outputs.

### F6 — MEDIUM / latent switch-state gap: B2 is not true of the compiled gluev2 alternatives

**Sites:** `cand_stack10rnx2.py:13927-13938`, `:13964-13973`, `:14017-14026`, `:15698`, `:15792-15799`, `:15834-15841` (same in rnx2w).

The frozen state is safe here: `NP_TUNE=False`, `NP_GLUEV2` is all false (`:325`, `:338`), and `FORCE_GLUEV2=None` (`:351`). But if the tuner/force switch enables gluev2, `_gemm_o` sums the unrounded FP32 o accumulator, `_route_a` sums/stores unrounded FP32 pooler output, and `_bnd2_sums` consumes unrounded FP32 unpooler output. These are the same BF16-boundary category fixed elsewhere. The o sums are also pre-collective and must remain disabled for TP serving.

**Fix direction:** the cheapest portable fix is to hard-disable gluev2 in this candidate rather than certify another nonportable branch. If it is ever offered, round each completed GEMM result before stores/norm statistics and re-audit the TP all-reduce location.

## Original findings and required checks that now pass at source level

### B1 — fixed

`cand_stack10rnx2.py:14679` retains the original BF16 `pre_ffn_norm` as `g_preffn`; the FP32 `r_gpre` tensor is gone. `_r_logits_k` loads that BF16 tensor and forms `1.0 + w` in FP32 at `:15636`, and the live call uses `state["g_preffn"]` at `:15804-15806`. This preserves the checkpoint weight representation and the effective-gain arithmetic.

### S1 — fixed

The new `_r_rstd_k` computes the token rstd first (`:15609-15619`). `_r_logits_k` then forms `(s1 * rstd) * (1 + w)` before the FP32 dot at `:15631-15640`. Normalization is no longer factored through the completed router reduction. Router weights/accumulation and logits remain FP32.

### B2 — fixed on the active frozen paths and the documented ordinary fallbacks

- Attention PV output: `pr8` now performs the BF16 round trip at `:1054-1059`, before the norm-gate consumers.
- FA3 qkv/gate fallback: `_qk_prep` rounds q/k/v/gate at `:13740-13745` before QK norm/RoPE/cache/gate use.
- o and unpooler: `_boundary1` rounds at `:14091`; `_boundary2` rounds at `:14365` before norm statistics.
- Pooler: `_route` rounds only `pooled` at `:14120`; router logits remain FP32.
- MoE gate/up and w2: `yb16` is defined at `:6042` and applied at the phase-A SiLU inputs and every `st_keep_f32(p.ybuf...)` epilogue reviewed, including `:6466-6476`, `:7650-7659`, and WGSFINSS `:8222-8239`. In WGSFINSS, `gsc` was removed from `w0/w1` and is applied inside `yb16` before the norm gain, so the scale is neither dropped nor doubled.
- BFP/v18 already produce BF16 at their required boundaries; Marlin is the stock BF16 path. Dense FP32 fallbacks now feed the rounded consumers above.

This is a source-completeness conclusion for the frozen routes, not compiled-CUDA/H200 numerical certification. F6 is the remaining non-default switch exception.

### N2 / TP statistics and zero-tail dependency — no new defect found

`NP_O1=False` at `:15398`; gluev2 is frozen off. R1's rstd is computed from `s1`, after the post-attention boundary, not from a new pre-all-reduce o partial. The serving port must still insert the actual collectives that the harness replaces by identity. The sliced unpooler is unchanged; R1 and WGS-only do not add a dependency on a harness-zero tail.

### N3 — preserved for serialized per-layer prepare

The per-layer `(kind, suffix)` extension cache and `_main_defines(sfx)` selection remain at `:9297-9327`; prepare stores each layer's suffix at `:14711-14716`, and sweep/runtime consumers pass it at `:15006` and `:15817`. rnx2w's new early return selects main at every T only when that layer has a nonempty PRMT suffix. Generic/PRMT-rejected layers do not borrow a PRMT build. Concurrent/reentrant prepare and ambient global extension settings are not certified.

## Probe/process legality and final graph-state assessment

`_sgl_jit_probe` at `:15089-15125` does not itself import `subprocess`, spawn a worker, inspect harness frames, or touch the network. It calls the same in-process SGLang JIT loaders used by the Marlin path. Those loaders fingerprint the ordinary compile toolchain with `subprocess.check_output([path, "--version"])` at `serving/sglang/python/sglang/kernels/jit/utils/compile/cache.py:241-247`; CUDA arch probing can also call nvcc at `.../utils/arch.py:40-66`. The actual no-compile branch raises under the crash flag at `.../compile/loader.py:121-145`, after build-key computation and cache lookup.

My classification is **normal prepare-time compile-toolchain behavior**, not a new candidate-initiated arbitrary process/prewarm mechanism. It is materially the same class as the inherited legal `load_inline`/Marlin JIT path, including on a cache hit. The probe's docstring “no subprocess” is inaccurate at the transitive level and should be corrected. If a reviewer instead treats every transitive compiler-version query as a prohibited process start, that strict interpretation must be applied uniformly to the existing JIT candidates; this review does not claim such a new violation.

The raw `SGLANG_CRASH_ON_JIT_COMPILE` value is restored in `finally` at `:15117-15121`, including override errors. The probe runs before the candidate's build threads start, so there is no interaction with those threads. Successful loader cache entries and failed non-cached loads are process-global but normal SGLang state. Safety with unrelated concurrent SGLang JIT/reentrant prepare is not established.

No new host synchronization or input-value-dependent branch was added to `kernel_fn`; the new torch reference and `.tolist()` are prepare-only. Late components are excluded from current-state dispatch through `att_ok`/`ma_ok`, but F3's background-build qualification remains. No new output caching, zero-tail assumption, or attention-key skipping was found.

## keep2 cuBLASLt extension identity — CPU/source PASS

Without importing GPU modules, I extracted the complete `tt_lt__LT_CPP` string and ASTs of `tt_lt__lt_build` and `_gld_lt_prepare` from board stack10, rnx2, and rnx2w. All three are identical. The source SHA-256 is `8b47136b8cfbaf5dc634084a70147edb63078961b4b70aedaea754e8160c7e60`.

This proves unchanged source and the complete loader call identity: `muse_cublaslt_v1` with the same flags/libraries, and `gld_cublaslt_f32_v1` with the same FP32/type-renaming source transforms and flags. It supports keep2's shared-name solution for the pybind Context collision. Actual H200 cache/version/load success remains unmeasured; this is not a duplicate review of the separately NEEDS-FIX J2v2/alygg harness.

## What a diagnostic run can and cannot establish

The F1 multi-layout/nonportable states and the bounded cold experiment can be measured locally as **diagnostics**; nonportability alone is not a reason to hide their measurements. Such a run must be labeled diagnostic and cannot authorize okc check/submission, candidate promotion, or a one-layout claim. F2/F3/F4/F5 should be fixed first so the result has an interpretable backend and valid gate.

By contrast, a known active rule violation—for example enabling the unrounded gluev2 B2/TP path, using a harness-only zero tail, or introducing an arbitrary candidate-spawned process—blocks candidate use rather than being laundered into acceptance by a diagnostic PASS. No such newly active violation was established in the default rnx2/rnx2w paths reviewed here.

A correctness-only job does **not** need a performance A/A, noise-band CI, P4 timing validation, clean latency timing, or a per-kernel nsys pass. The single prepare duration is a descriptive cold finding, not a kernel speed comparison. The template controls that still apply are sealed pins/prereg, fresh results, exact prepared-route gates, valid timeouts, semantic INVALID handling, non-bit-identity-aware correctness, and post-restart warm-up where applicable. J3's intentionally empty measured caches must remain empty; any warm-up must use separate throwaway state.

Even after repaired J3/J1b, missing evidence includes actual compiled B2 numerics, WGS cooperative launches at M=1..16, the real SGLang probe, full 13-test and nearby correctness, forced fallback states, long queued-graph replay/soak, multi-layer serving memory, and any performance A/B. A 36+36 scored-shape correctness result does not cover these.

## Checks actually run and reviewed hashes

Initial and post-review candidate/job hashes matched the brief and were unchanged. Generator execution in a non-main namespace regenerated both candidate strings **byte-for-byte** from the pinned rnx parent; both AST-parse successfully. Direct parent/rnx2 and rnx2/rnx2w diffs were inspected. `bash -n` on J3 passed, and its supplied CPU selftest printed `J3 GATE SELFTEST OK`. The custom AST/Lt, backend-truth-table, and J3 fixture probes above ran to completion.

Primary reviewed files:

- `cand_stack10rnx2.py`: `6e47bc19e6871d9d35e0a66f95344e15`
- `cand_stack10rnx2w.py`: `ae0e81fbe59dafdd818c769df12174a2`
- `make_stack10r2.py`: `d59f64f31e82cb917dafce4e05eeb133`
- `test_stack10r2.py`: `7ec2dead1723e0d8170b560583dfc478`
- delta parent `cand_stack10rnx.py`: `d52a58ab264ab2efdad98893d684b775`
- board `cand_stack10.py`: `1c7a451ee56156b7d8ca58f37b3cdf97`
- J3 `j3_job.sh`: `a75518363f28a64d029f3756cb22ea5e`
- J3 `j3_gate.py`: `95455a39dc34969b1010020603b9835f`
- J3 `expect_j3_cold.json`: `fcc70f3f4c3a71dbcbb2591f09f69aaf`
- J3 `MD5SUMS`: `cfef100e828610a197eaebe7c9f1bcb0`
- warm `j1b_driver.py`: `2688ef3bee0391341445afe69a85ec65`
- warm `j1b_job.sh`: `f0b38eb646a0e436c35427ac52021b90`
- warm `expect_stack10rn_family.json`: `cb53cbb7dcfce32102ba745cba5b7137`
- warm `MD5SUMS`: `0b0b47ec1102e28eceac5ebbeec2459e`

Supporting reviewed material:

- handoff: `74212c54322657ff44ab1d1e3ef247a6`
- original Sol review: `19521a8a3f3e12133ea98b8ce2a26ac2`
- original Kimi review: `c0f4c51733c30fe4a09efb41b57593df`
- serving portability audit: `67e2261517c9cc5f320989b09484080a`
- DeepSeek B2/B3 check: `34a5809e40b942112c82ef2f8b74755c`

No author-reported local GPU result was treated as independently reproduced evidence.

**FINAL: both candidates NEEDS FIX; rnx2 is diagnostic-only, rnx2w has no all-state one-layout proof; J3 and warm J1b are NOT RUN-READY as delivered.**
