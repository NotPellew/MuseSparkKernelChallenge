# Narrow stage 1 QA re-check — Sol

**CLAIMED verdict: FIX FIRST.** One residual blocker in B1: GPU architecture is still a rank-local input to the
update policy. The four original local-failure sites are repaired when startup facts agree; unconditional rank
uniformity is not. No new startup-assertion defect was found for the homogeneous H200 judge configuration.

**MEASURED identity:** patch md5 `5714677bf872f1dbeb86b27713df7aa3`, 155,469 bytes; MD5SUMS md5
`61c91ddbc2911c84ce10f446a23a694c`. Both were reasserted after testing. Reference patch:
`79ee7d9d931d8658f699fa49fed5a5e9`. Base: `297e54fd105e974cdf401e5b4d20253a22c16f90`.
Timestamp from `date -u` immediately before writing: `Wed Nov 11 22:11:54 UTC 2026`.
MEASURED means executed or directly inspected; CLAIMED means inference or judgment. `P:n` means `patch.diff:n` here.

**MEASURED scope:** independent dev-job `20261111T215407-m0e-v2b-sol-recheck-bf825853a52b`, now finished. Runner,
fixtures, mutations and applied trees ran from private copies. No GPU execution, nvcc, VM, okc or Git write.
This review is my only repository write. Evidence **E/**:
`/home/yannic/.local/state/dev-job/jobs/20261111T215407-m0e-v2b-sol-recheck-bf825853a52b/artifacts/`.

## Blocking item

### B1, residual — SM90 detection is not a shared configuration fact

**MEASURED locations:** `patch.diff:2929` gates the entire policy assignment on `_fast_moe_may_run()`;
`:2992-2995` reads process-local environment/CUDA state and the current device's capability; `:3008` repeats that
predicate inside eligibility. Applied hook: `python/sglang/srt/layers/muse_spark/muse_spark_nvfp4_moe.py:132`,
`:243-251`, `:264`. Test gap: `tests/fixtures_cpu.py:977-984` permits `_fast_moe_may_run` without establishing
uniformity of its inputs; the rank comparisons give every simulated rank the same capability.

**MEASURED reproduction:** E/independent.py and E/independent_repros.json:543-599 execute the production hook,
admission structural checks and base `_unsupported_derived_weight_cache_error`, using CPU/meta device stand-ins,
stubbed kernel work and no unrelated derived-cache refusal. Hold switch, CUDA build, BF16 EP8 model configuration,
group 16, 256 global / 32 local experts and 4096/4096/top-8 geometry constant. Change only the hook's rank-local
capability query:

- `(9, 0)`: both simulated layers admitted fast, both marked, update guard refuses, both restores refuse.
- `(8, 0)`: both layers stock, neither marked, update guard allows, both restores run stock.
- `(10, 0)`: the same allowing stock result as SM80.

**MEASURED provenance:** installed torch `cuda/__init__.py:769-803` resolves an omitted device to the current
device. Base `python/sglang/srt/distributed/bootstrap.py:131-142` selects each worker's local GPU. Its inspected
bootstrap path does not establish a common architecture; its memory-balance check at `:441-455` is not an
architecture check. `ModelOptFp4Config.get_min_capability` in `modelopt_quant.py:1549-1550` returns 80.

**CLAIMED failure scenario and impact:** a CUDA TP/EP deployment spanning SM90 and SM80 nodes, with the same model
and launch settings, can therefore publish different update policies. One GPU type per node does not imply one type
across the server. This violates the base updater's explicit rank-uniform contract (`weight_updater.py:53`) and
can let some workers enter an update while others reject it. Confidence is high in the reproduced host-policy
disagreement. A complete heterogeneous server and its distributed update consequences were not run; this is CPU
policy evidence, not physical qualification. This counterexample does not apply to an all-H200 judge deployment.

**CLAIMED minimal fix:** establish a common hardware/update-policy decision before the local hardware/backend
branch, or reject mixed architectures at startup before serving. A conservative policy using only common switch
and model configuration is another option, with its broader refusal scope documented. Keep the local GPU checks
for execution and all admission safety checks. Add a mixed-capability rank comparison that fails on these bytes;
do not treat hardware homogeneity as guaranteed merely by a comment or deployment assumption.

## Requested re-checks that passed

**MEASURED original B1 reproductions:** E/independent_repros.json exercises eligible and EP1 configurations under
healthy, watchdog, import, local tensor-layout, EP-context, scale-value, build and self-test outcomes. With common
startup facts, eligible ranks consistently refuse and EP1 ranks consistently allow. Additional wrong-map,
wrong-norm, unreadable-serving-mode, TBO, SBO and PD-mux refusals retain the eligible policy. A capability-query
exception propagates and aborts loading. No admission outcome was observed clearing the mark.

**MEASURED fail-first controls:** E/negative/N7_fixtures_on_v2.log records failures of S1, S2, S3, S4, U4 and U4b on
the v2 tree. Those tests pass on v2b. The rig now runs `_check_shapes`, `_check_ep`, `_check_norm` and
`_check_serving_mode`; native tensor metadata is real on meta tensors, global-scale checks use real CPU values,
and CUDA facts/kernel execution are stand-ins. These tests repair the prior accepted-bug expectation.

**MEASURED configured facts:** base `models/muse_spark.py:489-506,592-601` derives local expert count from model
expert count and configured EP width and passes the common geometry into the experts constructor.
`muse_spark_fp4_moe.py:104-127` stores those fields, dtype and gating configuration. Runtime-context
`parallel_widths_of:160-169` derives EP width from `cfg.ep_size`. The policy reads these stored fields, not the
later EP view, tensor layout, scale values, norm or serving-mode context.
**CLAIMED qualification:** these fields agree for a correctly configured group using the same model, dtype and
parallel configuration. Environment, torch build and GPU architecture require separate consistency assumptions;
the architecture counterexample above is not prevented by the model-configuration provenance.

**MEASURED load assertion:** 33 legitimate simulated admissions across EP sizes 2, 3, 4, 8 and 16, including every
EP8 rank, satisfy eligibility and load fast without the assertion (E/independent_repros.json). All four structural
subchecks run. **CLAIMED judge conclusion:** on stable CUDA SM90 startup facts, admission's group/gating/dtype/
geometry checks and `n_local * ep_size == n_global`, with at least two ranks, imply the policy predicate. The new
assertion cannot fire on a legitimately accepted, ordinarily constructed EP8 judge layer on that basis. No real
weight or live judge startup was exercised here.

**MEASURED admission comparison:** E/admission.diff contains only the added policy docstring bullet and ROCm
guard. The entire executable admission AST equals 79ee7d9d after removing that guard. Selftest ASTs are identical.
Only the hook and admission differ against v2 (E/v2_delta.json). Against 79ee7d9d, nine files are byte-identical;
the other five are the disclosed environ, hook, package initializer, admission and selftest files.
**CLAIMED admission conclusion:** valid CUDA judge layers face the same admission/numerical criteria as the
reference. The retained reference stage-3 readback reports 20 fast items, but this review does not measure 20/20
admissions on v2b or transfer a formal stage pass to new patch bytes.

**MEASURED device proof:** own run is IDENTICAL, 17/17. Independently byte-compared build.py, packing.py,
runner.py and all five csrc files against the verified 79ee7d9d tree. The load_inline dictionaries and g++
preprocessing record reproduce. CUDA SHA256 `b3a158cece92cfef99bc788c259fa288966034465a9573259c8c95c32bff1ab9`,
tag `738f2613`; C++ SHA256 `a768b442d615d349c891cd42c19c26868a39a95d332d75b26eb742dd5ab5a740`.
Evidence: E/identity.json, E/suites/compiled_input.log and E/suites/device_code_proof.json. No fresh SASS compilation.

**MEASURED full runner:** exit 0, 13/13 suites; no suite skipped. Both full base archives apply strictly and match
their 14-file manifests. Checker selftest PASS, patch CLEAN, fixtures 111/111, dry run 10/10 defects plus mixed and
self-test controls, schema 8/8, compiled-input reproduction, device proof and lint policy pass. Live API and llms
reads are byte-identical to the builder's retained read (E/live_rules/comparison.json). E/completion_audit.json
independently reconciles the suite, fixture, proof, pin and negative-control inventories.

## Non-blocking notes and evidence limits

**MEASURED N1 — negative-control count is wrong:** every named control ran and was caught, but there are **14**,
not 15. `tools/negative_controls_v2b.sh:142` prints a hard-coded `15 of 15`; its 14 `expect_fail` calls and the 14
records in E/negative/NEGATIVE_SUMMARY.txt disagree with that claim. My count audit fails, as retained in
E/completion_audit.json. **CLAIMED fix:** correct the report/count or identify and add the intended missing control;
derive the summary count from executed records. No named control was skipped in my run.

**CLAIMED N2 — conservative update refusal is acceptable for an SGLang PR:** refusing updates for configured Muse
EP8 layers under TBO/SBO/PD multiplexing, even when every layer stays stock, is a defensible safety tradeoff with
the documented switch-off escape. Document that configuration-based scope plainly. **MEASURED:** my three mode
probes all stay stock and retain the refusal; this is CPU host-path evidence.

**MEASURED N3 — lint policy:** ruff check/format and isort exit 0. Codespell exits 65 for exactly the three known
compiled-CUDA `ue` findings; clang-format records 40 warnings. The runner's LINT PASS uses its documented exception
policy, not an entirely clean upstream pre-commit run.

**MEASURED infrastructure:** the intentional turn interruption detached the command stream. The post-review
command completed with recorded command exit 0 and final receipts, while its managed wrapper service exited 120
(E/interrupted_wrapper_status.json). The later independent inventory check confirmed all functional suite receipts
and preserved the negative-count failure; nothing was inferred from a partially printed progress line. The final
managed session is closed with failed-audit scratch retained by dev-job's six-hour policy.

**MEASURED limits:** no GPU, VM, live server, multi-rank update, real-weight rerun, performance timing or new SASS
was exercised. **CLAIMED disposition:** keep stage 1 unrecorded until the residual rank-policy blocker is resolved;
the homogeneous-H200 admission and unchanged-device evidence are positive supporting results, not a substitute
for that host-policy guarantee.
