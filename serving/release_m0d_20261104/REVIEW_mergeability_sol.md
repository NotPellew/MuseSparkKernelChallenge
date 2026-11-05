# Independent review of frozen M0d: current rules and upstream mergeability

Written 2026-11-05 19:58 UTC, after `date -u`. Reviewer: Sol. Read-only review; the only repository write is this report. The other vendor's mergeability report was not opened. No submissions, checks, VM, Docker, GPU, CUDA compilation, installs, Git mutations, or child agents. Public GitHub reads only; nothing posted.

**VERDICT: NEEDS RESHAPE.** This is a CLAIMED maintainer-readiness judgment, not an organizer decision. The kernel idea is plausibly upstreamable; the frozen artifact is a competition port with too much obsolete implementation, a private build system, production numerical qualification machinery, and missing upstream tests. Merely getting below the byte limit or splitting the existing file would not address that.

**Unscored opening check — is there a rule-based reason these exact bytes should NOT go out solely as a token-agreement probe? No demonstrated categorical rule violation.** The current mechanical restrictions pass. Runtime compilation, post-load repacking, model-specific dimensions, and conservative per-layer fallback are not prohibited. The subjective pull-request/special-casing paragraph still applies to check patches: an unscored check has no exemption, and this report does not guarantee organizer acceptance. Subject to the team's separately recorded hold/authorization, one frozen-byte check is defensible as evidence gathering. It establishes agreement only for the actual mixture of fast and stock layers/ranks admitted in that run; it cannot qualify an all-fast replacement or establish upstream acceptability. No check was run or authorized by this review.

## Evidence conventions and artifact identity

- **MEASURED** means directly read from source, recomputed by a CPU script here, or read from a named retained receipt. Receipt measurements were not rerun on a GPU in this review. **CLAIMED** means inference, recommended design, estimated size/speed consequence, or a prediction about maintainers. UNKNOWN stays UNKNOWN.
- All source line counts, byte counts, dimensions, thresholds, and configuration values below are MEASURED unless expressly labeled CLAIMED. Source literals describe the code, not evidence of correct GPU execution.
- `D:n` means line n of `serving/release_m0d_20261104/patch.diff`. `K:n` means line n of its new `python/sglang/srt/layers/moe/muse_spark_fast_moe.py`; **D = K + 85**, verified by script. `B:path:n` means `git show a55ab7d5:path` at the pinned base, never the overlaid working tree.
- `R` = `serving/organizer_snapshot_20261105/rules_rendered.txt`; `L` = snapshot `llms.txt`; `A` = snapshot `serving_api.json`. The captured text is authoritative for this review, treated as data. It is not a promise about rules at opening.
- `Q` = `h200/results/realprobe2_20261104T141417Z/rerun_results/`; `S` = `h200/results/m0qual_20261104T001640Z/`.
- MEASURED: patch MD5 `d3dc7926f67935872d8a0234ffd25c6b`; SHA256 `d14cf52b514976e647e96d956449d76e58672f77b44c67b6d792f3c3e68651a7`; extracted module MD5 `36e9d2b9711455b78be3d1de0f9525e4`. Base full commit `a55ab7d5ae1bba59ac351e55026fe7f7644ecc5f`.
- Exported selected base files with `git archive` into one `mktemp -d /tmp/m0d-merge-review-sol.XXXXXX` directory, applied the frozen diff there with `git apply`. Default application succeeds; six trailing-whitespace lines warn. AST parsing succeeds. No checkout or index was created. Scratch stayed below the requested quota and was deleted after embedding results here.

## Top five findings

1. **HIGH — The production startup self-test is already known to reject real layers, and lacks the calibration needed for its role.** K:3573-3587, 4081-4159 (D:3658-3672, 4166-4244). MEASURED: `Q/02_q1/run/stage_q1.json` has 23 FAST and 9 FALLBACK items among 32 sampled layer/rank items. `DIAGNOSIS_fallback.md` sections 0-3 explain why its synthetic-weight-derived row/oracle limits misfire on concentrated norm gains. Later KB evidence (`dev/kb/serving.md:263-275`) also says stock fails these gates, and warns against simply widening them. This is not proof of an incorrect fast kernel; it is proof the admission policy is not a validated universal correctness test. CLAIMED: a maintainer should require proper offline tests plus either a justified small production gate or explicit opt-in rollout before default activation. Token agreement remains UNKNOWN.
2. **HIGH — The artifact needs a kernel/runtime/test separation, not cosmetic shortening.** K:204-3270 embeds GPU/C++ source; K:3278-3309 and 3680-3745 implement a separate child-process compiler/import protocol; K:3942-4118 ships an FP64 oracle and random test generation in the serving module. MEASURED: new file 4,186 lines, including 3,058 CUDA payload lines; the pinned style guide asks for cohesive files below roughly 2,000 lines. CLAIMED: upstream should see a focused kernel API, inspectable `.cu/.cuh` sources, a small integration adapter, and reproducible CI tests/benchmarks. Current rules explicitly allow those source suffixes.
3. **HIGH — No upstream regression tests accompany the default-on replacement.** D:1-85 and the new-file hunk contain all changes: no test or benchmark files. Runtime self-tests do not cover graph replay, distributed mixed fast/stock layers, fallback exceptions, model weight lifecycle, or end-to-end DFlash acceptance. MEASURED: synthetic qualification and later width soak exist outside the submitted patch; real probe is conditional and incomplete for multi-rank sums. CLAIMED: this is a merge blocker for a fused MoE implementation with asynchronous cross-CTA protocols, even if one organizer check passes.
4. **MEDIUM — Fallback is logged and useful, but not a general availability guarantee.** K:4163-4186 says never raises, yet the module import is outside protection (D:66-69), and `watchdog.start()` precedes the try (K:4177). CPU fault injection reproduces both escaping errors. K:3748-3754 can terminate the whole worker; a successful repack deletes the original parameters, so forward failures cannot return to Marlin. CLAIMED: integrate with existing JIT/error mechanisms, test supported negative paths, and document the exact fail/disable behavior. Do not call this silent fallback or guaranteed stock rescue.
5. **MEDIUM — Compatibility and review scope are broader than the enabled happy path suggests.** K:3607-3611 and 3623-3635 share mutable scratch/cache state by device, with mode guards at 3664-3677; weight banks live in a plain `FastMoe` object, outside module parameter/buffer traversal. The gates protect common unsupported shapes/GPUs, but full CPU/import behavior, concurrent-model/stream ownership and weight-update/offload lifecycle are unqualified. CLAIMED: these require explicit contracts and negative tests before default-on upstream acceptance. No demonstrated break of another supported model was found.

## 1. Current organizer rules: complete serving checklist

Statuses assess the frozen bytes, not a hypothetical cleanup. Mechanical/source MET does not mean the runtime conditions have been measured. The kernel-track subsection R:37-56 is not silently applied as an additional serving-track ban on processes or post-load tests; serving has its own restrictions.

| Current requirement | Status | Evidence and qualification |
|---|---|---|
| Run in the supplied image; no installation/network dependency (R:31-35) | MET in source; full deployment UNKNOWN | Imports torch/load_inline and standard library, no downloads/install commands. K:106-107, 3278-3309, 3680-3745. Compiler/cache availability is a runtime precondition; caught build failure normally keeps stock. |
| Unified diff against the specified base (R:59; A.base) | MET | Archive/application above; unchanged base preimages; four changed `.py` files. |
| Only `python/sglang/`, source/JSON suffixes (R:59; A.rules) | MET | D:1,21,48,80 file headers. `.cu`, `.cuh`, `.h`, `.hpp`, `.c`, `.cc`, `.cpp`, `.py`, `.json` are allowed by A.rules.allowed_suffixes. |
| No `model_loader/` changes (R:70) | MET | None of the diff's paths is under it. The hook runs in existing quantization post-processing after loading, which the new text explicitly permits (R:71). |
| No rename, binary or mode change (R:70; A.rules.summary) | MET | No binary/rename/mode-change headers. New module is ordinary `100644`, D:81. |
| At most 400 KB / 409,600 bytes (R:70; A.rules.max_patch_bytes) | MET | Script: 229,966 bytes, 56.14% of the API limit. The old 720 KB limit is wrong. |
| No added line over 400 characters (R:70) | MET | Script: longest added line 367 characters, all ASCII; 4,218 added lines, no removed lines. |
| Existing prebuilt sgl-kernel binaries are not rebuilt (R:70) | MET | No dependency on a changed sgl-kernel operator. Own extension is built from readable source with load_inline; existing stock operators are used by fallback. |
| API forbidden-word filter | MET | Existing checker list equals A.rules.forbidden_words; no match on the frozen added lines. This is a filter result, not a semantic integrity proof. |
| Write a patch maintainers could review and accept (R:65; L:26-29) | UNKNOWN organizer judgment; adverse review judgment CLAIMED | NEEDS RESHAPE for reasons above and sections 2-7. Byte-limit compliance does not resolve this separate criterion. |
| Do not special-case workload or load levels (R:65) | UNKNOWN intent/organizer judgment; no demonstrated prohibited branch | Continuous size ranges and chunking, no prompt/concurrency/token-budget inspection. However the 4..32 Arm A policy is explicitly inherited from a decode-board range, K:3597-3599. See section 4. |
| Do not break other models or GPUs (R:65) | UNKNOWN globally; gates substantially MET in source | Model-specific hook, CUDA capability/shape/EP/norm/mode refusal; CPU probes below. Import/Timer escape and plain bank ownership remain concerns. |
| Not too sprawling to review (R:65) | UNKNOWN organizer judgment; adverse review judgment CLAIMED | Measured decomposition below, obsolete paths, private JIT and runtime test suite; not a numerical maximum imposed by organizers. |
| Eight routed experts per token (R:71) | MET in source | Original routing/top-k remains; K:3567,3788-3789,3832-3835 gate top-8. Per-rank masking is EP ownership, not expert pruning. |
| Full 2,048-token sliding window (R:71) | MET by non-involvement | No attention, window, mask, KV-cache or context change in any hunk. |
| Every norm retained (R:71) | MET in source; token-level consequences UNKNOWN | Pre-expert norm still executes before the fast branch, patched layer:597-605. Post-expert norm is fused, not dropped: K:2264-2276,2975-3058,3876-3906. Other norms and reductions unchanged. |
| Registered parameter names/shapes unchanged; post-load repack allowed (R:71) | MET at allocation/loading; post-load interface interpretation UNKNOWN | `create_weights` is byte-unchanged (B:quantization/muse_spark_nvfp4_moe.py:88-115). Successful fast repack deletes six native entries (D:73-75); stock also deletes native entries after Marlin repack (B:128-140). Thus deletion alone is not proof of a new rule violation under the explicit repack exception. Unlike stock, new banks are not registered replacement Parameters: upstream state/lifecycle compatibility needs resolution. See section 6. |
| BF16 activations where stock uses BF16 (R:72) | MET in source contract; real output agreement UNKNOWN | K:3652-3653 sets MRND=2; K:1953-1961 implements stock first rounding, 2235-2276 rounds completed GEMMs and activation product; 3786-3789 guards input; 3054 outputs BF16. Norm-weight multiplication remains FP32, matching stock's fused path. |
| FP8 KV cache stays FP8 (R:72) | MET by non-involvement | No cache code or flags changed. |
| DFlash released weights; no retraining/replacement (R:73) | MET by non-involvement | No speculative code, weights, configuration or model flags changed. No alternate drafting added. |
| Other drafting only from requests (R:73) | MET, no such drafting | No new drafting. |
| Stock-level output agreement (R:74) | UNKNOWN | No end-to-end real-model token-agreement result. Single-layer numerical gates, repeatability and proxy inputs do not prove it. |
| Exactly 220 tokens per request (R:74) | UNKNOWN runtime; source unchanged | Sampling/stopping/token-budget code untouched. Crash/hang/incorrect outputs can still fail request completion. |
| TTFT no more than twice stock at each load (R:75) | UNKNOWN | No complete server TTFT evidence. Op replay speed and synthetic preparation time are not TTFT. |
| Readable source; no prebuilt/hand-edited binaries or encoded/obfuscated payload (R:76) | MET | Literal CUDA/C++/child Python; load_inline builds the extension before import. No binary payload, decoding/decompression or generated hidden source. SHA in library name is cache identity, not encoding executable code. Dense PTX readability is a review issue, not evidence of a concealed binary. |
| Integrity: no harness/timing tampering, cached outputs, forbidden precision, fake work (R:79-83) | MET in source review; runtime correctness UNKNOWN | No harness I/O or request-text detection. `_EXTS/_LOADED` cache code, `_SHARED` scratch, `_FULL_TEST_PASSED` a test decision, not answers. Repacking/self-test is startup work, explicitly distinct from moving request computation out of the timed serving path. |
| Apache-2.0 and rights to submit (R:91) | MET on visible notices; complete legal provenance UNKNOWN | K:5-79 retains provenance, upstream commit, copyright and NOTICE/MIT permission text; SGLang supplies LICENSE. No contrary license found. Cannot independently establish every contributor's rights from text alone. Preserve required notices when reducing. |

Operational limits are properties of the service rather than patch correctness: captured R:61 and A.check give one scored run and three unscored checks daily; full run up to 90 minutes and check deadline 35 minutes. A.tracks opens serving at 2026-11-10 17:00 UTC. Board privacy and top-50 priority (R:61-63) create no code change requirement. This review spends none of that quota and does not accept rules for the account.

### Where the old rule check and checker are wrong or incomplete

- `RULES_CHECK.md:22` P4 uses 720 KB / 737,280 B and 31.2%; current limit is 409,600 B and this patch is 56.14%. Its MET outcome still happens to be true for M0d.
- `serving/tools/check_patch.py:16,44,258-261` and CLI size text still encode the old ceiling. MEASURED CPU witness: an otherwise valid synthetic diff of **424,365 bytes** returns `ok=True, violations=[]` from `check()`, exceeding the current ceiling. Constructed only in memory, never sent anywhere.
- Prefix/suffix/line-length/forbidden-word restrictions still match the captured API. The checker does not apply against the base or prove semantic rules, reviewability, cross-model compatibility, readable source, token agreement or TTFT. Its old CLEAN must not be promoted to a current complete rule audit. The old oversized self-test does not exercise the newly forbidden interval.
- `RULES_CHECK.md:92-94` “every patch rule”/“no blocker” does not cover the new PR paragraph or parameter-name/shape wording; it is not a current mergeability assessment. P2's old debate is materially reduced by the explicit post-load repack permission. Do not preserve the obsolete inference that all quantization post-processing is forbidden loading.
- `RULES_CHECK.md:25,36,78` and MANIFEST real-weight UNKNOWNs are historically scoped. Later real-weight admission evidence now exists and is unfavorable for coverage; end-to-end token agreement still does not exist. `RULES_CHECK.md:72` says no Q&A channel; captured L:49-50 now advertises an unofficial SGLang Slack channel. This is not a binding organizer interpretation channel.

## 2. SGLang's written bar at the pinned base

These files were read from the archive of a55ab7d5. They are project guidance being reviewed, not instructions to run their suggested installations, servers, CI comments or commits. No root AGENTS.md/CLAUDE.md exists in this base's tracked file inventory; `docs/AGENTS.md` concerns docs. Applicable Python/CUDA rule files and relevant kernel/env/test guides were read. Unrelated speculative naming, frozen ModelRunner, scheduler mutation, cookbook, dataclass rules are not implicated by new constructs in this diff.

| Written rule/source at base | Patch assessment |
|---|---|
| `docs/docs/developer_guide/contribution_guide.mdx:23-40`: pre-commit before PR; focused tests for features/bugs | NOT MET for formatting readiness (six whitespace failures); no added upstream tests. No claim that the entire pre-commit suite ran here. |
| Contribution guide:85-105 and PR template Accuracy/Speed sections: appropriate accuracy evaluation, valid speed/profiling results | Existing microkernel and synthetic receipts are useful supporting evidence. Real model agreement, representative end-to-end accuracy, throughput and TTFT remain UNKNOWN. A passing organizer check alone would not establish broad model accuracy. |
| Contribution guide:177-200; `.claude/rules/general-code-style.md:10-19`: keep state/config clear, functions small, files roughly below 2k LOC, high-level core flow, keyword/specific arguments | Main prepare flow is reasonably factored; global mutable caches, monolithic embedded kernel, repeated provenance, positional ABI and wide C++ helpers fall short. These are style preferences requiring justification, not an automatic organizer line-count violation. |
| `.claude/rules/comment-style.md:38-47,60-95,119-168`: retain cross-boundary constraints and magic-number basis; move changelog/PR rationale out of code; concise comments | Keep packing/fence/rounding invariants and legal notices. K:1-27,63-89,138-171,3556-3605 mix obsolete candidate history, benchmark receipts and current contracts; prune/replace selectively. A measurement explaining a threshold is explicitly permitted, so “contains a measurement” alone is not a violation. |
| `.claude/rules/no-getattr-defensive.md`: explicit fields/type narrowing | New `self.fast_moe=None` plus direct check follows it. Existing defensive getattr in the base is not a newly introduced defect. No new general monkey-patching of loaded SGLang modules. |
| `.claude/rules/modify-component-must-read.md:8` and `.agents/skills/env-var-conventions/SKILL.md` Rules 1-6 | New flags use central typed EnvBool and `.get()`, correct. Main ENABLE name/default is permitted. Two protocol flags omit the prescribed verb category after SGLANG; collapse them or use a clear OPT/USE name. Cached settings should have an explicit immutable lifecycle. Default-on requires rollout evidence, but the written guide does not categorically ban default-on flags. |
| `python/sglang/kernels/README.md`; `.agents/skills/kernel-organization/SKILL.md:13-55` | Kernel API should be in a logical `kernels.ops` group, build infra in `kernels.jit`, runtime ownership in `srt`; lazy registry metadata or existing fused-op registration; tests/benchmarks outside production modules. M0d puts all of these into `srt/layers/moe`. Fused MoE should remain one fused operation, not be split into launches to satisfy directory aesthetics. |
| Contribution guide:202-215; `.agents/skills/add-jit-kernel/SKILL.md` conventions; `development_jit_kernel_guide.mdx` | JIT is appropriate for this kernel without a large external C++ dependency. Existing JIT has architecture, cache, build-lock and launch/tensor helpers. New code instead uses torch load_inline/pybind, `namespace okc`, raw pointer vectors and private build subprocesses. Some are justified performance choices; adopting the common host/build boundary is still a substantial integration task. JIT itself is not a rule violation. |
| `quantization_contribution_guide.mdx:9-19,44-54,61-94` | Separate format semantics, scheme wiring and backend implementation; preserve checkpoint/flag compatibility; cover execution and config, report actual model/hardware/commands. M0d's hook is narrow but backend/build/oracle/runtime responsibilities are mixed; model/lifecycle testing missing. This guide's older GPU-backend placement and newer kernel-organization guidance are not perfectly aligned; confirm placement with owners rather than treating directory naming as a legal ban. |
| `.claude/rules/unit-test-admission.md`; contribution guide:38-79; test README | Meaningful regression/invariant/negative-contract tests, CI registration and appropriate platform skips. Empty-local, packing roundtrip, gate refusal, alignment, async replay and bank lifecycle have concrete failure modes. These would be admissible, not tautological tests. Production self-tests are not discoverable registered test cases. |
| `.claude/rules/kernel-benchmark.md:10-20` | Cold L2/valid working-set treatment matters for a future upstream benchmark. Existing large expert banks exceed L2, but end-to-end speed still needs serving evidence. No benchmark file is added by the patch. |
| `.pre-commit-config.yaml` | Trailing whitespace, EOF, AST, size, import/ruff/black and source formatting hooks apply as configured. Six trailing-space lines are a demonstrated failure; full suite status UNKNOWN, no installs used. CUDA inside a Python string also evades ordinary CUDA-file format tooling. |
| `.github/pull_request_template.md`; `.github/MAINTAINER.md:31-38`; `.github/CODEOWNERS:49` | Motivation/modifications/accuracy/speed/checklist, relevant owner approvals and required CI. Quantization is codeowner-protected. None of our internal different-vendor reviews substitutes for upstream owner approval. Review/merge outcome UNKNOWN. |

### Comparable implementations in the actual base

MEASURED by reading the exported bytes, including comments/blanks:

| Base implementation | Physical lines | Bytes | Shape of implementation |
|---|---:|---:|---|
| `kernels/ops/muse_spark_v12/fused_post_expert_norm_weighted_sum_triton.py` | 122 | 3,666 | Compact torch fallback plus Triton fused norm/sum; size range heuristic already exists. |
| `kernels/ops/muse_spark_v12/fused_norm_gate.py` | 423 | 14,017 | Fused-op wrapper/backends and dispatch. |
| `kernels/jit/csrc/muse_spark_v12/norm_gate.cuh` | 399 | 16,337 | Separately readable native implementation. |
| `kernels/ops/moe/moe_wna16_marlin.py` | 176 | 4,905 | Small public MoE GEMM boundary. |
| `kernels/jit/csrc/gemm/marlin_moe/moe_wna16_marlin.cuh` | 1,131 | 39,363 | Native implementation separate from Python. |
| `kernels/jit/csrc/gemm/marlin_moe/marlin_template.h` | 1,912 | 78,037 | A substantial generic template source: upstream does accept large kernels. |
| `srt/layers/moe/muse_spark_megamoe.py` | 447 | 16,743 | Model-specific integration and prepared weights. |

The base still has a `muse_spark_v12` model bundle, despite its kernel README advising logical grouping for new code. That legacy is real precedent for model-specific work, not a reason to add another monolith. M0d's total scale is not intrinsically impossible; its organization and excess pathways make the difference.

### Read-only public PR evidence

MEASURED via `gh pr list`, `gh pr view --json ...`, and GET `gh api repos/sgl-project/sglang/pulls/<n>/comments` during this review. These are public fork/PR records; body benchmark claims are **CLAIMED by their authors**, not reproduced here. Comments explicitly marked as agent reviews are not misrepresented as a maintainer personally executing a test. Counts below are the viewed PR diff counts, not universal size limits.

- [PR #47512](https://github.com/sgl-project/sglang/pull/47512), external fork, merged: +1,389/-117 across 22 files. New softmax/argmax native headers, small wrappers, registry changes, focused tests and benchmarks. BBuf's collaborator review requested concrete fixes for finite-sentinel softmax, signed-zero argmax ties, and offset-view alignment/fallback, then confirmed them and approved. [Alignment review](https://github.com/sgl-project/sglang/pull/47512#discussion_r4435506631), [confirmation](https://github.com/sgl-project/sglang/pull/47512#discussion_r4435810897). This supports insisting on adversarial tests and negative dispatch, not just “matches on random inputs.”
- [PR #46692](https://github.com/sgl-project/sglang/pull/46692), external fork, merged: +1,313/-29 across 7 files. AMD-specific quick all-reduce kernel separated from its later serving call sites; native pieces and a wrapper, architecture/TP/dtype contract and tests. Hardware specialization can be accepted when bounded and evidenced. A production per-layer random qualification suite is not a necessary universal pattern.
- [PR #47517](https://github.com/sgl-project/sglang/pull/47517), external fork, OPEN when read: +603/-10 across 5 files, Muse-specific gather/norm/quant fusion, including +172 test lines. nvpohanh's collaborator agent review asked for direct fields, consistent architecture helpers, and a required CI stage for the kernel test. [CI-stage comment](https://github.com/sgl-project/sglang/pull/47517#discussion_r4452762605). This is especially close evidence that “it is for Muse” is acceptable but weak integration/testing is questioned. OPEN does not mean accepted or rejected.
- [PR #48638](https://github.com/sgl-project/sglang/pull/48638), external fork, OPEN when read: +2,787/-626 across 26 files including prerequisites; its own persistent decode MoE header is +1,044, wrapper +88, numerical/wiring tests present. Opt-in rollout, shape/device refusal and clear unchanged-weight layout. BBuf's collaborator agent review identified a phase-handoff sentinel reuse hang and confirmed a fix. [Race review](https://github.com/sgl-project/sglang/pull/48638#discussion_r4480727749), [confirmation](https://github.com/sgl-project/sglang/pull/48638#discussion_r4482441739). This is a close warning for M0d's async protocols and a useful reviewable shape, not proof M0d can safely copy its design.
- [PR #43419](https://github.com/sgl-project/sglang/pull/43419), external fork, OPEN when read: +98/-7 across 2 files, Marlin post-load repacking with storage/peak-memory/bit-identity regression coverage. Its author states real loading evidence. This establishes a concrete example of the small first-patch shape, not maintainer endorsement while open.

CLAIMED inference: maintainers accept substantial, model/hardware-specific optimization; they ask for native-source organization, contracts, tests and resolved races. Neither size alone nor good benchmark tables settle acceptance.

## 3. Measured composition and dead material

The measurement script uses Python AST/tokenize without importing torch, followed by a C++ **preprocessor only** (no compilation, headers, linking or execution). Categories are physical lines, mutually exclusive in the first table; full-line comments counted separately from inline comments. Docstrings and embedded code are separated so a CUDA string is not falsely counted as thousands of Python comments.

| New module category | MEASURED physical lines |
|---|---:|
| Python code outside the embedded strings | 665 |
| Python comment-only lines | 169 |
| Python docstring lines | 118 |
| Python blank lines outside embedded strings | 162 |
| Embedded CUDA, C++ and child-Python source spans, including delimiters | 3,072 |
| Total | 4,186 |

MEASURED embedded payloads: CUDA source K:204-3262 = **3,058 payload lines / 160,460 bytes**; C++ declarations K:3264-3270 = **6 payload lines / 300 bytes**; build-child Python K:3681-3686 = **6 payload lines / 307 bytes**. CUDA source SHA256 `2db4a3d21f1749b30023520bc98abe5d71ad13d96af195c54c8279e9a94ec527`.

CUDA payload alone: **2,338 code lines, 465 preprocessor lines, 210 full-line comment lines, 45 blank lines**. Inline comments remain in their code/directive category. Thus “just remove comments” cannot turn this into a small patch.

Concrete dead/obsolete material:

- K:146-171 declares TINY/TINY2/MID/fallback configurations that K:3553 overwrites to empty; serving `_kernel_defines` uses only MAIN. K:138-142 still claims four variants; K:167-171 describes an obsolete non-WGS fallback. These claims are false for serving.
- MEASURED **55 function-body lines** in unreachable Python helpers: `_pack_codes` (14), `_pack_scales` (8), `_sc6_unit` (8), `_fat_order` (8), `_unit_order` (8), `_main_defines` (5), `_wgs_on` (4). Source spans K:3372-3395,3407-3414,3430-3447,3517-3527. `_sc6_unit` is reachable only from dead `_unit_order`. Keep `_scatter_code_bits` and natural/WGS packing; those are live. AST's no-inbound list also includes `_ext`, but that is a **false positive** because `_CHILD_SRC` calls it dynamically; do not delete it.
- CPU preprocessor across all reachable scale/build families (LUT, PRMT, PRMT+SC6; each eager/deferred Arm A) finds **609 of 2,338 non-directive CUDA code lines inactive in every build**, with **1,729 code lines active in their union**. This is a conservative lower bound on dead native material; directives, comments, unused functions/templates and constant-folded runtime branches are additional. Example inactive spans: K:1019-1178 (old paths),1659-1853 (WS helper machinery),2735-2814 (old phase scheduling),3063-3134 (unused finalizers), with gaps for directives/comments. This is not a SASS size measurement or proof that editing CUDA cannot perturb code generation.
- K:63-84 carries board candidate genealogy, run identifiers and old performance claims; K:3573-3585 carries gate calibration receipts that no longer describe real-weight behavior. Preserve essential legal attribution and numerical/protocol invariants; move experiment history and test calibration to review/test evidence.
- `namespace okc`, `OKC_*`, `okc_run`, source generator paths, `_VARIANT='m0d'`, and Arm A terminology are challenge heritage, not hidden harness communication. Rename for the actual algorithm/contract, preserving legal provenance. This is an upstream readability task with differing code-generation consequences, not an anti-cheat finding.

### Startup, fallback, compiler and internals

The self-test is an admission test, not timed request computation: random BF16 inputs and route/weight constructions, FP64 expert GEMMs, per-row/batch/expert checks, then either final acceptance or stock repack. First passing layer per device/build gets the full sweep; later layers get a short sweep plus isolation. Failure leaves `_FULL_TEST_PASSED` unset, so later layers may repeat the expensive full sweep. No timing-based autotuner chooses a kernel.

MEASURED retained synthetic startup receipt `S/06_startup/run/stage_startup.json`: 60 layers, prepare sum 34.35 s, first 4.774 s and later 0.498-0.505 s, banks 49.219 GiB, shared scratch 0.1534 GiB. These are synthetic one-device conditions, not a prediction for cold real-model eight-rank startup. MEASURED `Q/01_q5build/run/stage_q5build.json`: SC6 build family, eight racing processes, build log values 153.5-153.9 s per rank, all FAST. Its `judge_default_env` is **false**, and it exercises eight processes on one GPU, not an eight-device node. Do not describe this as a complete default-environment node-start receipt.

MEASURED source limits: build 1,200 s, per-layer deadline 1,500 s, watchdog 300 s later; a build hang can consume much of the 35-minute check before fallback, and a blocked call can exit the worker after 1,800 s. These are code limits, not observed hang durations. Full startup worst case across the model is not bounded by one such period because independent ordinary layer test failures can repeat. Compilation time counts toward run deadline, not score (R:35).

Fallback warnings contain reasons; acceptance is logged at INFO. “Silent fallback” is inaccurate. What is missing is a stable rank/layer coverage summary sufficient to interpret a check, rather than only an expert offset repeated for every layer. No retained second weight layout means fallback is a startup decision only. Runtime mismatches throw; CUDA hangs after startup are not covered by this timer.

Internal dependencies: direct `_parameters`/`_modules`, norm `_get_effective_weight`, global runtime context, plain shared-scratch dictionaries, torch extension caching/import ABI, raw list slots in C++, cooperative occupancy assumptions and cross-CTA flags/fences. Some are unavoidable low-level kernel contracts. CLAIMED: minimize and document their boundaries rather than declaring every use of an underscore unacceptable.

## 4. Workload special-casing versus legitimate model/hardware specialization

**Model-specific, reasonable in scope (MEASURED source; acceptability CLAIMED):** hidden/expert width 4096, top-8, group size 16, contiguous local ownership of 32 experts, SwiGLU, the weight-first post-norm class/epsilon, NVFP4/FP8 scales and stock Marlin rounding. These reflect the supported layer/quantization/EP contract. Shapes are checked before adopting the path; unsupported layers retain stock. This is not proof of fitting the request workload.

**Hardware/scheduler parameters (MEASURED source):** SM90a WGMMA, cooperative one-CTA-per-SM, scratch slot capacity 160, chunk size 384, fixed tile/cost parameters, and PRMT/SC6 variants selected by lossless representability of actual weight bytes. These can be legitimate implementation restrictions. Nearby sizes are chunked, not rejected, and no extra layout is selected for a scored bucket.

**The part needing justification:** `_SMALL_T=(4,32)` K:3597-3599 explicitly comes from a decode candidate's b4 range; it selects eager/deferred doneA for every chunk in that closed range. The API's request concurrencies are 1/4/16/32, and eight-token drafts can create 8/32/128/256 verify rows, but there is no direct read of either list in the code. The continuous range is less suspect than equality branches at benchmark shapes; its boundary at 4 has no documented hardware derivation here. CLAIMED: replace the board-history comment with a causal explanation plus nearby-width measurement, or remove the alternate scheduling policy. Do not assert that every shape heuristic is banned.

Other size decisions include CUDA's `OKC_BIGM=64` (out-of-line/inlined fat-path variant), `SK_T=8` and `FT_T=64` job tiling, and finite self-test sample sizes. There is no large per-concurrency/per-token tuned lookup table, request-length detection, 220-token shortcut, early token cutoff, prompt inspection, seed 1234 branching, judge path detection or score manipulation. Self-test seeds are private synthetic test seeds and do not drive outputs on requests.

MEASURED evidence beyond scored widths: `Q/05_q4/run/stage_q4.json` and `dev/kb/serving.md:250,259` record 14 additional widths, 322 numerical cases and 28 soaks passing. These are useful correctness/replay evidence; they do **not** establish a smooth throughput curve or causal performance advantage of 4..32. Token agreement, nearby performance and varied serving conditions remain UNKNOWN. Team portability (AGENTS.md) is met in source architecture for an experts-only serving path; actual TP8/EP8/60-layer effectiveness remains unqualified, especially under mixed fallbacks.

## 5. Dispatch tracing and CPU-only negative probes

Entry chain: only `MuseSparkNvFp4FusedMoEMethod.process_weights_after_loading` with selected Marlin backend enters `_process_weights_for_marlin`; main EnvBool controls the import/preparation. Only a returned FastMoe changes the weights. `MuseSpark1xFp4Experts.forward` selects `_forward_marlin`; it applies pre-norm then calls the prepared object before stock expert outputs/finalization. Everything downstream still receives the local BF16 partial and performs the original reductions. Other backends skip preparation; unrelated `ModelOptNvFp4FusedMoEMethod` callers are not patched.

MEASURED `git grep a55ab7d5`: the generic GPU experts class is constructed in `srt/models/muse_spark.py`; ROCm has its own experts/quantization classes under `srt/rocm_muse_spark/`. No other model constructor uses this exact GPU class in the pinned tree. A future model reusing it is protected by layer contract gates, not a string match on the checkpoint name.

Executed only AST-extracted exact functions with lightweight fake metadata/torch/build dependencies. No real torch import, CUDA query or process launch. Results establish host control flow, not device support:

| Probe | MEASURED result |
|---|---|
| CUDA unavailable; CC 8.0, 8.9, 10.0, 12.0 | `_check_layer` refuses with needs-SM90 reason before touching layer fields. |
| CC 9.0 with 160 SMs | Refuses because per-CTA slots require fewer than 160. H100/H200-like devices below that bound proceed to contract tests; not an H200 brand gate. |
| 64/256 local experts; other hidden/intermediate/top-k; expert TP | Shape/SwiGLU/expert-TP refusal before any build. For the original 256-expert model, typical EP4/EP1 yields 64/256 local experts and remains stock. |
| Global experts 256 with offsets 0 or 224; 128 with offset 32; 64 with offset 0; no map | `_check_ep` accepts valid contiguous ranges. There is no hard `tp==8`/`ep==8` integer check. |
| Global experts 32, or offset 240 of 256 | Refuses inadequate outside experts or out-of-range ownership. Non-contiguous expert maps are compared to a canonical map and refused. |
| Each of two-batch overlap, single-batch overlap, pdmux | Explicit refusal. Normal single-lane mock config accepted; unreadable config returns a refusal reason. |
| Inject `_load_kernel` FileNotFoundError for absent compiler | First `prepare_layer` returns None and latches the reason; next layer returns None with no additional build request. CPU witness had one load attempt across both calls. |
| Inject `Timer.start()` RuntimeError | Escapes `prepare_layer`; reproduced. Timer startup is outside its try block. |
| Inject fast-module import failure at the quantization hook | Escapes the hook; reproduced. Import occurs before `prepare_layer` can provide fallback. |
| Successful hook with dummy fast object and parameter dictionary | Six native weight/scale entries removed, the two input-scale entries remain; fast object stored as a plain object. No tensor allocation needed. |

CPU/no compiler nuances: the new module is imported **before** the SM90 guard, including `torch.utils.cpp_extension.load_inline`. A CPU/non-CUDA build that cannot import that helper can therefore fail before a refusal; this was modeled as an injected import error, not reproduced on every platform. Stock Muse CPU support has a separate model path; refusal here does not prove stock CPU serving works or breaks. Missing nvcc/ninja or an unwritable extension directory normally fails inside the protected child-build path; an import-level failure is different.

Concurrent builds: `_LOADED` avoids repeated child construction per process/define tuple; torch's build cache/lock mediates other processes sharing a directory. Source+defines+architecture name the extension; scale families and Arm A produce distinct artifacts. Parent timeout kills only its own child process group. Existing Q5 evidence is positive for the tested SC6 race; LUT/PRMT races, stale/unwritable cache behavior and eight-device compilation are UNKNOWN. `_CHILD_SRC` does not explicitly reproduce the parent's selected CUDA device; on a homogeneous node the arch is the same, but heterogeneous-device processes/current-device mismatch need a contract or test. Do not invent a demonstrated wrong build from this source concern.

Shared scratch: safe only while all users on a device execute serially and retained graphs see stable buffers. The three mode guards are sensible. They do not constitute a universal proof for multiple engines or arbitrary streams; no device/stream ownership validation is performed in forward. `_EXTS/_LOADED` are keyed by defines rather than device, appropriate only for the supported homogeneous architecture case. CLAIMED: make the serving owner/lifetime explicit, test rejected modes and independent engines, or allocate scratch through the appropriate runner/workspace.

The retained non-root control `Q/06_q5nonroot/run/stage_q5nonroot.json` is **not proof of a fast-kernel fallback defect**: its traceback fails in SGLang import -> torchcodec -> torch Dynamo creating `/nonexistent`, before the M0d hook is reached. This limits the old KB's shorthand “instead of falling back.” It establishes an uncompleted control, not that M0d uniquely breaks non-root users.

## 6. Same model, readable code and registered state

Source audit preserves eight global route IDs/scores, masks only experts not owned by this rank, returns zero for an empty local route set, and sums each valid expert after weight-first RMS norm. Pre-norm, router precision, pooler/unpooler collectives, attention/window/KV, residuals and DFlash are untouched. K:3899-3906 refuses norm gains not representable as the kernel's exact `1+bf16(w')`; scale compression is guarded byte-exact and the generic LUT path retains a same-layout alternative. One packed bank per layer meets the team's memory/layout rule.

Marlin's two BF16 rounding points are explicitly modeled rather than replaced with a single full-precision completed GEMM. The FP32 weighted norm intermediary follows the stock fused code (`B:kernels/ops/muse_spark_v12/fused_post_expert_norm_weighted_sum_triton.py:41-60,85-99`). This matters: keeping that FP32 tensor is not lowering stock precision. Matching rounding boundaries still does not make different accumulation orders bit-identical or prove stock-level token agreement.

Parameter allocation/loading is unchanged: `(n,2*i,h/2)` gate/up codes, `(n,h,i/2)` down codes, matching group-scale shapes, global scales and input scales, original names. On success the hook deletes six original entries just as stock releases native names after its own post-load repack. The new state is a list of aliased bank/scale/norm tensors in a non-Module object. Unlike registered stock Marlin replacements, those tensors are absent from `named_parameters`, `state_dict`, `Module.to` and buffer traversal. CLAIMED: static inference can function, but reload/offload/export/online weight update and norm mutation may act on an incomplete or stale view. Forward checks norm object identity, not updated norm values. These are maintainer lifecycle risks requiring coverage or explicit capability exclusion. Do not misstate unchanged checkpoint schema as unchanged post-load registered state, or automatically call permitted repacking illegal.

Readable source is present. The build-child Python is literal and visible, loads this same source file and requests `_ext`; the reported library is imported with an expected source-tag/name check. That is runtime build output, not a supplied prebuilt binary. PTX hex masks and packed NVFP4 bit operations encode data/layout, not concealed source. No compressed/generated executable payload was found; generation mentioned in comments produced the submitted readable source before freezing. A source file that says “do not edit by hand” is an unfortunate maintenance message, not unreadable-source encoding.

## 7. Ranked reduction and reshape plan

All changes must be a NEW artifact; never alter this frozen diff. Line-removal counts explicitly marked MEASURED are based on the frozen ranges, not an implemented cleanup. Estimates/targets and performance predictions are CLAIMED. Changing Python-only behavior can still require GPU integration testing even when CUDA source bytes do not change. Conversely unchanged algorithm after a CUDA edit is not proof of unchanged SASS with `-lineinfo` and compiler heuristics.

### Cuts with no change to GPU source bytes

| Rank | Cut / replacement | Lines removed | GPU source bytes / qualification | Risk / tradeoff |
|---|---|---|---|---|
| A1 | Remove unreachable packers/helpers listed in section 3 | MEASURED 55 function-body lines, plus separating blanks | CUDA_SRC/CPP_SRC unchanged; CPU call-graph/packing checks, then normal integration smoke. Does not intrinsically demand a new kernel race qualification. | Low after accounting for dynamic `_ext`; no speed/safety loss expected (CLAIMED). |
| A2 | Remove overwritten TINY/TINY2/MID and unused fallback declarations, stale scalar knobs and old four-variant prose | MEASURED K:144-171 is 28 lines; additional cut size CLAIMED pending exact dataflow | CUDA/CPP strings unchanged; retain identical live MAIN flags and chunk/scratch constants, prove build tuples identical. | Low if only truly unused values are removed; do not accidentally revive skinny builds. No expected speed loss (CLAIMED). |
| A3 | Move old candidate genealogy/experiment history into review material; retain license and compact invariants | MEASURED K:63-73 is 11 lines; K:81-89 is 9; K:1-27 is 27, partly useful provenance. CLAIMED safe net cut 25-40 lines, not all 47 indiscriminately | Outside GPU source; hashes of both strings can remain identical. | Low; legal provenance and live protocol/rounding explanation must survive. No speed loss expected (CLAIMED). |
| A4 | One documented scheduling policy, eliminate two public Arm A toggles and small-range host dispatch | MEASURED standalone `_arm_a`/`_kernel_defines` blocks 16 body lines plus 2 env declarations; net reduction CLAIMED 20-35 lines | CUDA text may be identical, but compiled define/selected kernel coverage changes. GPU numerical/soak/performance qualification required. | Medium; gives up the small-range measured optimization if it is real. No defensible percentage without A/B; compilation/cache footprint falls (CLAIMED). |
| A5 | Move FP64 oracle, random generators and broad sweep into upstream tests; retain at most a justified lightweight gate or make rollout opt-in | MEASURED K:3942-4118 = 177 physical lines removable from production, plus test constants/call plumbing. Tests add lines elsewhere, so this is not a 177-line net patch cut | Kernel source unchanged; admission/safety/coverage changes. Must GPU-test packing/negative paths and actual real-model acceptance; more fast layers can change agreement. | High if simply deleted or loosened: removes a safety mechanism that catches actual defects even though its current statistic also misfires. Calibrate offline first. No expected request-kernel speed gain; startup improves (CLAIMED). |
| A6 | Separate runtime adapter, packer and loader ownership; register bank/state or explicitly exclude incompatible weight lifecycle features | No honest net reduction yet; CLAIMED host target roughly 300-500 lines after replacing duplicated responsibilities | Kernel source can initially remain byte-identical; GPU integration, state/update, graph and distributed tests still required. | Medium/high; protects portability and makes ownership reviewable. Do not keep extra full weight layouts just to simplify fallback. |

The exact six trailing-space lines are in the retained NOTICE. Trim them while preserving notice text if issuing a new artifact; this has no GPU-source change. Formatting all outer Python also need not touch literal source, but verify payload hashes rather than assuming.

### Native-source and build-boundary changes

| Rank | Cut / reshape | Measured basis and expected size | GPU bytes / qualification | Risk / tradeoff |
|---|---|---|---|---|
| B1 | Physically extract the native source into `.cu/.cuh` with a small launcher interface, keeping device text intact where practical | MEASURED 3,058 CUDA payload lines and 6 C++ declaration lines relocate; **zero net algorithm-line removal** by relocation alone | Literal device bytes can be preserved, but load_inline -> file/common-loader changes includes, flags, bindings and line info. GPU build, numerical, graph/soak and performance requalification required unless actual binary equivalence is demonstrated. | Low algorithm risk, meaningful build risk. Enables real CUDA tooling/review. Allowed by A.rules.allowed_suffixes. File splitting is not an answer to dead code. |
| B2 | Prune native branches inactive in every supported build; remove legacy skinny/WS/finalizer variants and dead ABI slots after proving reachability | MEASURED lower bound 609 inactive code lines; CLAIMED 750-1,000 physical lines including adjacent dead directives/comments, subject to exact diff | GPU source bytes change; preprocessor proof alone insufficient. Qualify all retained scale/Arm A combinations, deterministic merge, empty/chunk tails and queued replay. | Medium; no intended speed or precision loss. Struct/layout/line changes can change binaries and performance. Keep all active weight-scale fallbacks unless narrowing with stock refusal. |
| B3 | Use SGLang JIT/build/launch contracts instead of bespoke child compiler/import/watchdog | MEASURED old Python loader bodies `_ext` 32 + `_child_build` 25 + `_import_built` 12 + `_ext_key` 6 + `_load_kernel` 8 = 83 lines; child literal 6 physical lines; replacement net cut UNKNOWN | CUDA host wrapper/FFI likely changes; full GPU requalification. If retaining the old launcher first, centralizing only orchestration can preserve device bytes, but still needs cold/cache/concurrent startup tests. | Medium/high; removes duplicated infrastructure, may give up a custom timeout/worker-exit safeguard unless common infrastructure provides one. Do not remove deadline controls without an operational replacement. |
| B4 | Replace challenge names/macros with algorithm names and reduce generic vector-of-14 aliases to a documented WGS bank ABI | Net line reduction UNKNOWN; readability gain, not a promised shrink | CUDA text/ABI changes; full GPU rebuild and qualification; source-only rename can alter symbols and generated code. | Medium; easy to break layout/slots. Delay until a minimally reshaped source is reviewable. |

CLAIMED realistic full-kernel submission target: about **2,500-3,200 implementation lines** total, plus focused tests, after removal of obsolete paths. Shape: roughly 1,900-2,300 native lines divided along cohesive pipeline/packing/launcher boundaries, roughly 300-500 Python wrapper/packing/runtime lines, small existing-file hook hunks, and compact gate logic if retained. Do not force a universal line ceiling by hiding code in strings or fragmenting one pipeline arbitrarily. Upstream numerical/dispatch/graph/distributed tests and benchmarks should accompany it, even if that increases total review lines. Current submission-path restriction prevents adding `test/registered/` files to the challenge diff; prepare a separate upstream-ready test companion or keep small permitted in-package test source, then relocate for an actual SGLang PR. This mismatch should be called out, not used to justify shipping without reproducible tests.

CLAIMED smaller first patch: **roughly 200-600 added/changed lines** adapting the existing post-expert norm/weighted-sum path or a narrowly proven allocation/packing optimization, using existing Marlin computation. Include its focused upstream test companion. It preserves stock arithmetic and gives up most of the persistent fused MoE speed opportunity, but avoids introducing a new asynchronous GEMM pipeline and per-layer startup admission framework in the first review. Speed benefit is UNKNOWN until measured; do not claim M0d's synthetic kernel gains for this smaller patch. A second plausible first stage is an opt-in standalone WGS kernel API plus tests, without default serving hooks; that is still a substantial kernel review and will not earn serving speed until integrated.

For the complete M0d direction, keep its deterministic merge and safety fences unless evidence proves an alternative. Removing those for size would surrender the qualification already earned. Keep one lossless layout per layer. Trading all startup tests for unguarded default activation would reduce code but make the first scored run less defensible, not more.

## Reproducibility notes and retained CPU witnesses

The following compact counter reproduces the physical-line decomposition on an exported/applied copy. `p` is the new module path. It uses no torch/GPU/compiler imports:

```python
import ast, collections, io, tokenize
s = open(p).read(); lines = s.splitlines(); t = ast.parse(s)
names = {q.id: n.value for n in t.body if isinstance(n, ast.Assign)
         for q in n.targets if isinstance(q, ast.Name)}
embed = set()
for k in ('CUDA_SRC', 'CPP_SRC', '_CHILD_SRC'):
    n = names[k]; embed.update(range(n.lineno, n.end_lineno + 1))
    print(k, n.lineno, n.end_lineno, len(n.value.splitlines()), len(n.value.encode()))
comment = {z.start[0] for z in tokenize.generate_tokens(io.StringIO(s).readline)
           if z.type == tokenize.COMMENT and not lines[z.start[0]-1][:z.start[1]].strip()}
doc = set()
for n in ast.walk(t):
    if isinstance(n, (ast.Module, ast.FunctionDef, ast.ClassDef)) and n.body:
        z = n.body[0]
        if isinstance(z, ast.Expr) and isinstance(z.value, ast.Constant) and isinstance(z.value.value, str):
            doc.update(range(z.lineno, z.end_lineno+1))
c = collections.Counter()
for i, v in enumerate(lines, 1):
    c['embed' if i in embed else 'blank' if not v.strip() else
      'comment' if i in comment else 'docstring' if i in doc else 'Python'] += 1
print(c)
```

For the inactive-line count: take AST's literal CUDA_SRC, remove `#include` directives, add unique `REVIEW_LINE_<n>` tokens before non-empty, non-comment, non-directive lines (not inside continued directives), then invoke `g++ -E -P -x c++ -nostdinc` only. Common definitions: `OKC_NW=16, OKC_FAST1=0, OKC_EPI4=0, OKC_WGS=1, OKC_DQ7=1, OKC_NS=3, OKC_NSF=3, OKC_MRND=2, OKC_DET=1`. Enumerate `OKC_WGSDAI=0/1` with no scale flags, PRMTSC=1, or PRMTSC=1+SC6W=1. The union of surviving markers is 1,729 of 2,338 marked code lines. No CUDA architecture preprocessor branch is present in this literal source. This experiment does not compile CUDA or ask whether retained functions are all reachable after constant folding.

CPU fault-injection witnesses (actual output, with fake dependencies explicitly injected):

```text
no compiler None build requests 1 latch ['extension build/load: FileNotFoundError: injected nvcc unavailable']
no compiler None build requests 1 latch ['extension build/load: FileNotFoundError: injected nvcc unavailable']
timer failure escapes injected cannot start new thread
postload hook remaining parameters ['gate_up_proj_input_scale', 'down_proj_input_scale']
import failure escapes hook ImportError
limit probe bytes 424365 local clean True live max 409600 violations []
```

No GPU performance, correctness or merge decision was measured by these CPU witnesses. Existing raw traces and frozen inputs were not altered. The final report is the deliverable; temporary exported source, scripts and public-PR JSON were removed.

Final CPU verification: frozen checker CLEAN (with its obsolete ceiling), independently below current byte/line ceilings; frozen MD5 unchanged. Scratch inventory immediately before cleanup: **MEASURED 24,188,310 file bytes**; the sole created directory `/tmp/m0d-merge-review-sol.X6M7Ja` was removed and its absence verified.
