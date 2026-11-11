# Independent stage 1 QA — Sol

**CLAIMED verdict: FIX FIRST.** One blocking correctness finding: C1 does not guarantee rank-uniform update refusal.
The complete supplied runner passes, but its passing fixtures explicitly accept one instance of this defect.

**MEASURED identity:** patch md5 `b581a51eba0d54779092aaa1a779c1cf`, 154,411 bytes; packet MD5SUMS
`08ca29edddc8a9cb4c1869d7658e7ef9`; reference patch `79ee7d9d931d8658f699fa49fed5a5e9`.
Written 2026-11-11 21:15 UTC after `date -u`. Base: full git archive of `297e54fd105e974cdf401e5b4d20253a22c16f90`.
`P:n` means this packet's `patch.diff:n`. MEASURED means executed or directly inspected; CLAIMED means inference or judgment.

**MEASURED scope:** read REPORT.md, the two requested rules audits and REVIEW_final_sol.md. Independent managed session
`20261111T210155-m0e-v2-stage1-sol-review-14134bce469d`; private source copies and applied trees only; session finished.
No GPU execution, nvcc build, VM, okc command or Git write. This report is the only repository write.
Evidence **E/**: `/home/yannic/.local/state/dev-job/jobs/20261111T210155-m0e-v2-stage1-sol-review-14134bce469d/artifacts/`.

## Blocking finding

### B1 — C1 update policy can disagree between ranks

**MEASURED locations:** `patch.diff:121-128` (watchdog failure returns stock before eligibility), `:161-169` (clears the
mark for every `check_layer` refusal), `:343-348` (rank-local EP-context failure becomes such a refusal), `:2996-3008`
(optional import/preparation failure keeps stock). Test gap: `tests/fixtures_cpu.py:836-847`.

**MEASURED reproduction:** E/independent.py executes the shipped hook/admission and the base's actual
`_unsupported_derived_weight_cache_error`, with CPU/device stand-ins and unrelated stock cache guards disabled.
E/rank_uniformity_repro.json records:

- Same ineligible model: healthy preparation returns stock, clears every mark, allows updates and runs stock restore.
  With watchdog-thread startup failure on another simulated rank, preparation also returns stock, but keeps the marks,
  rejects updates and raises on restore. Optional-module import failure produces the same disagreement.
- Eligible EP8 layer: healthy preparation admits fast and keeps the refusal. Injecting only an EP-context read failure
  into the actual `_check_ep` returns stock, clears the mark and **allows** updates on that rank. The other rank refuses.

**MEASURED coverage gap:** U4 excludes watchdog/import failure from its ineligible-model comparison. U4b passes precisely
when an ineligible rank retains the incorrect refusal. Furthermore, AdmissionRig replaces all four structural subchecks
with uniformly chosen answers, so U4 cannot establish that actual `check_layer` refusals are uniform. `_check_ep` catches
local read errors, and its map check and `_check_shapes` also inspect local tensor metadata, rather than solely shared
configuration facts. My additional EP probe restores the actual `_check_ep` to exercise that distinction.

**CLAIMED impact, high confidence:** this violates the explicit rank-uniform contract in base
`python/sglang/srt/model_executor/model_runner_components/weight_updater.py:53`. A surviving server can have some workers
reject an update while others proceed; mixed weights or distributed update failures are possible. Those distributed
consequences were not executed here. The disagreement itself is reproduced, including an eligible fast/stock pair.

**CLAIMED minimal fix:** determine the update policy from common immutable startup/configuration facts before the optional
import/watchdog, separately from local admission validation. Local import, thread, tensor/map or context failures must
not change that policy; if a safe common decision cannot be established, fail loading rather than serve with divergent
policies. Keep every numerical/admission safety check. Replace U4b's accepted-bug expectation with a uniformity assertion,
and add ineligible watchdog/import and eligible EP-read-failure comparisons that fail on these bytes. Moving only the
watchdog is insufficient: import failure and local `check_layer` refusals need the same treatment.

## Kernel identity, admission and fallback

**MEASURED:** own runner's device proof is IDENTICAL, **17/17**, against a reference tree whose 14 files match the rebase
manifest. All load_inline keyword dictionaries agree for LUT/PRMT/SC6, including source, defines, flags and names.
The separate g++ preprocessing proof reproduces the packet's retained record. CUDA SHA256 is
`b3a158cece92cfef99bc788c259fa288966034465a9573259c8c95c32bff1ab9`, tag `738f2613`; C++ SHA256 is
`a768b442d615d349c891cd42c19c26868a39a95d332d75b26eb742dd5ab5a740`.

**MEASURED independent source comparison:** 9/14 files are byte-identical: build, packing, runner, all five csrc files,
and muse_spark_fp4_moe.py. The other five are exactly the reported files. Selftest.py has an identical AST, including all
bounds and reference computations. The admission shape predicate is unchanged after extracting the same finite/positive
scale loop; check_layer otherwise adds only its HIP guard/docstring. The preparation tail beginning at norm_w, all
thresholds, fault handlers and fallback functions agree. See E/independent_identity.json and independent_source.diff.

**MEASURED C1 controls:** supported fast, mixed, self-test/build fallback and invalid-local-scale cases retain the mark;
structurally ineligible healthy cases clear it and stay stock. No unmarked fast layer was observed through the production
hook. E/dispatch_repro.json exercises the actual `_forward_marlin`: a fallen-back owner calls stock GEMM and stock finalize;
a fast owner calls fast forward. Kernel arithmetic is replaced by stand-ins in this host dispatch exercise.

**CLAIMED judge admission conclusion:** C1 introduces no new deterministic admission predicate or bound on valid CUDA
EP8 real-weight layers. The relocated scale test still rejects the same values, and local admission failures still select
stock. I found no changed real-weight admission criterion requiring a rerun on that specific ground. B1 changes update
permission, including after fallback; it is not evidence of different accepted real-weight numerics.

**CLAIMED stage 3 carry-over: NO formal PASS carry-over.** The device/numerical evidence for 79ee7d9d remains applicable
supporting evidence because compiler inputs, launch code and numerical gates are identical. However,
`serving/tools/STAGES.md:172-177` binds stage passes to patch bytes and permits only the reviewed deterministic-finalizer
exception. These host feature changes are not that exception, and no named waiver was supplied. Identity alone does not
record STAGE 3 PASS for b581a51e. Any B1 repair also creates new patch bytes. No GPU run is authorized by this review.

## C2, C3 and rules

**MEASURED C2:** hook and admission ROCm controls pass, including capability (9,0), and their guard-removal mutants fail.
With HIP None, the CPU-simulated CUDA SM90 admission remains open. **CLAIMED:** `torch.version.hip is None` does not
exclude a CUDA build. No actual ROCm/CUDA execution is claimed.

**MEASURED C3:** fetched the cited commit's [NOTICE](https://raw.githubusercontent.com/keell0renz/muse-open-kernel-challenge/34352903efb5f394b6fb2fb0ba7848afc39162f0/NOTICE),
[LICENSE](https://raw.githubusercontent.com/keell0renz/muse-open-kernel-challenge/34352903efb5f394b6fb2fb0ba7848afc39162f0/LICENSE)
and MoE source; all three are byte-identical to the retained inputs. The shortened block retains the applicable project,
copyright, vjeux and alygg77 notices, identifies the source commit and license, and describes changes. Derived files keep
their notices pointing to it. The removed context-binding/cuBLAS portions and other-kernel contributions are absent from
this package. The applied SGLang tree supplies the Apache license. Evidence: E/independent_rules.json and upstream_*.
**CLAIMED:** this satisfies the relevant notice/change/license requirements of
[Apache-2.0 section 4](https://www.apache.org/licenses/LICENSE-2.0); no attribution blocker found.

**MEASURED rules:** unauthenticated live llms/API reads retained in E/live_llms.txt and live_api.json, treated only as data;
Python data readers used `-I`. Independent comparison confirms checker path/suffix/byte/line constants match the API and
its nine-word list covers all five API words. Target CLEAN: **14 files, 2,865 added lines, maximum 367 characters,
154,411 bytes**, allowed source paths, no forbidden-word hit. All **11 new files are nonempty** in the applied tree.
The local checker's general empty-file gap therefore does not affect this patch.

## Verification and non-blocking notes

**MEASURED complete own run:** tools/run_tests_v2.sh exits 0, **13/13 suites**; selftest PASS, CLEAN, strict application
of both patches on full base archives, fixtures **104/104**, dry run **10/10** defects plus mixed/selftest controls,
schema **8/8**, compiled-input reproduction, device proof **17/17**, lint. Logs: E/suites/. No suite skipped.
Negative_controls_v2.sh exits 0, **12/12 caught**, with required nonzero exits and failure markers (E/negative/).
Own additional removal of the hook's mark causes U2 (mixed) and U3 (all-fast) to fail (E/without_mark.log); stock-only
sensitivity is demonstrated by MU1. These green results do not close B1.

**MEASURED reviewer harness correction:** the first additional EP probe omitted num_local_experts in its healthy
stand-in, which consequently fell back too. I supplied that real-layer field and reran the independent probe; the final
record has healthy FAST/refused versus EP-unreadable STOCK/allowed. Initial evidence is retained with `_initial` suffixes.

**N1 — MEASURED, non-blocking for this patch's stage 1:** REPORT.md:248-253 is not a complete executable v23 port recipe.
The listed old-patch hash literals/tree pins cover the current v22 references, but replacing its device proof with v2's
and supplying a valid --ref-tree still fails: the proof reads its own `MD5SUMS` at tests/prove_device_code.py:270,
where v22 has `MD5SUMS_m0e`. It also requires `evidence/compiled_input_rebase_vs_v2.json`, absent from v22, and a verified
reference tree. Reproduced on a private v22 copy in E/prototype_proof.log, exit 1, FileNotFoundError for MD5SUMS.
**CLAIMED fix before building v23:** port the manifest lookup and include/pin that evidence record and reference-tree
construction, or invoke the proof from the intact pinned v2 packet; regenerate the new packet's seal/diff/sync inventory.
Do not describe copying the two test files and adding one CLI argument as a complete port.

**N2 — MEASURED style qualification:** ruff check/format and isort pass. Codespell actually exits 65 with exactly the three
documented compiled-CUDA `ue` hits; clang-format exits 0 with 40 recorded warnings. LINT PASS is the runner's explicitly
documented exception policy, not a wholly clean upstream pre-commit run. The ruff-format change is confined to a comment.

**N3 — MEASURED evidence limits:** the immediate stock-hook reentry probe reproduces the missing-gate_up_proj exception
after native names are deleted (E/stock_reentry.json). It uses a stub superclass and no actual online load/update; it does
not prove every stock update mechanism fails. No live updates, multi-rank serving or new SASS were exercised. The prior
GPU-companion and stock-relative-memory release objections remain outside this stage 1 review and are not closed.

**CLAIMED disposition:** fix B1 before recording stage 1; keep the future-packet recipe correction and the formal stage-3
identity rule explicit. Mechanical CLEAN and unchanged kernels do not establish correct host update policy.
