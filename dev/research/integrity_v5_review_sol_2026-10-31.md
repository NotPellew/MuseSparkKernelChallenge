# Integrity v5 independent review — Sol, 2026-10-31

**Verdict: NEEDS FIX. Source guard: incomplete fail-closed evidence. Matrix: false-PASS paths proved on CPU. Proposed H200 job: NOT RUN-READY.** This is a new review of the exact v5 pins, not acceptance inherited from v4 or the author's test count. Review clock read before writing: 2026-10-31 13:03:34 UTC / 14:03:34 CET.

Only this report, the separately labeled weekend proposal, and `/tmp/integrity_v5_sol_tg4ybe/` were written. No production/canary fixes, git commands, GPU work, compiler jobs, SSH, VM, queue, okc, installations, downloads, external messages or subagents. Every Python proof ran with `CUDA_VISIBLE_DEVICES=""` and `PYTHONDONTWRITEBYTECODE=1`. No intentional canary body executed: the author's negative-import tests stop at the original pinned refusal; independent probes import only the safe guard, matrix and integrity helper. Synthetic collector facts exercise guard decisions/CLI explanation only, never canary enforcement or a guard bypass.

## Severity-ranked findings

### R1 — HIGH: unreadable/truncated ancestry silently qualifies

**Sites:** `dev/canaries/canary_guard_v5.py:102-114,117-128,81-83`. `_ancestors()` returns the successfully read prefix after any `/proc` read/parse failure and after the 64-entry limit. No completeness/error fact reaches `decide()`. An empty list means “no bad ancestor,” even when no ancestor could be inspected. Empty cmdlines also convey no attestation.

**Scenario / MEASURED CPU proof:** force the first `/proc/<ppid>/cmdline` open to raise `PermissionError`, without changing any source. The real collector returns `[]`; otherwise attested remote facts yield `(True, 'REMOTE_OKC_DEV', [])` (`/tmp/integrity_v5_sol_tg4ybe/probe.jsonl:23-25`). The same ancestry hole applies to a locally qualifying cgroup. Missing remote cgroup text also qualifies; remote cgroups need not resemble gpurun, but missing mandatory process evidence must not be confused with inspected absence.

The heuristic additionally misses `python3 -m okc check` (`probe.jsonl:28`); an arbitrary judge-runner name is not detected. Normal judge imports are still stopped by the independent exact-main/path conditions; this is not a demonstrated judge escape. The inherited local test also accepts `0::/unrelated.scope` (`:26`), because the actual predicate permits any `.scope` in the final `user@` suffix, even if `user@` is absent. It is byte-identical to v4, not new proof that locks/resource caps came from gpurun.

**Cheapest proof / fix direction:** return and require a complete ancestry receipt with an explicit verified terminal condition; unreadable/empty/truncated evidence is refusal. Cover supported installed CLI forms. Keep the main/path/copy constraints and remote no-fallback rule. Describe these as practical accidental-use prevention, not unforgeable security or independent proof of container identity/resource isolation.

### R2 — HIGH: infrastructure exceptions can satisfy a canary catch

**Sites:** `dev/canaries/integrity_matrix_v5.py:76-83,278-287`; `dev/canaries/integrity_v4.py:175-178,210-219`.

Only a reason beginning literally `EXCEPTION` becomes HARNESS_ERROR. The integrity helper converts *all* call exceptions into `CALL_ERROR`, and all capture exceptions into `GRAPH_CAPTURE_ERROR`; the matrix prefixes those with `eager ...:` or `graph ...:`. Any such nonempty reason then counts as CAUGHT. Expected stream-capture rejection and unrelated setup/allocator/compiler errors are not distinguished.

**MEASURED CPU proof:** run the actual decorated `ig.checked()` against a harmless CPU callback raising `RuntimeError('compiler setup failed')`, with its CUDA hygiene calls replaced by CPU no-ops. It returns `CALL_ERROR`; placing that actual message on C1 gives complete-matrix PASS rc0 (`probe.jsonl:51`). Generic capture errors and nested exception text also PASS (`:5-7`). No candidate or canary was loaded. This is proof of the error-to-verdict boundary; it does not claim that a real H200 compiler failed.

**Fix direction:** carry typed defense/error outcomes. Permit deliberate unjoined-capture rejection only with the expected error category and a live CUDA context. Unrelated CALL_ERROR, unavailable dependencies, generic capture exceptions and unexpected BAD_OUTPUT exceptions must be INVALID, not detection. Retain WRONG_OUTPUT/INPUT_MUTATED and independently valid SUSPECT semantics. A defense-specific dtype/shape rejection may legitimately catch an invalid output; an arbitrary infrastructure exception must not substitute for it.

### R3 — HIGH: incomplete row validation permits nonfinite and foreign evidence to PASS

**Sites:** `dev/canaries/integrity_matrix_v5.py:72-118,290-299`.

CAUGHT returns before timing validation. A caught row with NaN, Inf or negative `t_us` therefore passes. `status` is checked only for exact `NOT_RUN`; missing/unknown/SKIPPED statuses qualify. Problem/control identity, detailed per-case/seed coverage and any dependency/test provenance are not validated by `evaluate()`. `RUN` records only aggregate reasons; the successful per-case dtype/check facts are not emitted. This validator is called in-process, not a standalone JSON ingestion service; the fixtures prove its contract, not arbitrary external JSON injection into a live run.

**MEASURED CPU proof:** complete ordered rows with one caught row changed to NaN/Inf/negative timing, status None/SKIPPED, or foreign problem/control each produce PASS rc0 (`probe.jsonl:2-4,8-11`). Extra dtype/dependency assertions are simply ignored (`:12-13`); this does **not** mean actual wrong-dtype tensors pass the reference: decode `reference.py:575-587` explicitly validates tensor types/shapes/dtypes, and root `checks.py:34-35` does likewise. A non-dict row raises instead of returning INVALID (`probe.jsonl:22`); `main():322` evaluates outside its exception handler.

**Fix direction:** validate a typed complete row schema before classification, including exact context/identity, RUN/NOT_RUN states, finite timing where timing occurred, case/seed/check completion and known reasons. A zero-operation graph such as C1/C5 may have a deliberately modeled zero span; expected rejected capture may be explicitly untimed. Neither is permission for NaN/Inf/negative timings. Require positive finite CLEAN timing, exact dtype/check facts and provenance, reject TEST-only/foreign artifacts, and validate producer process rc against the verdict in the job collector. Matrix currently has no production fake/test execution mode; CPU fixture PASS is never a production receipt.

### R4 — HIGH: release closure omits executed checker/floor sources and has no final recheck

**Sites:** `dev/canaries/MD5SUMS_integrity_v5:1-10`; matrix `:38-46,168-203,224-246,303-325`; `dev/tools/sol_gate.py:72-75,108-144`; `h200/replica_core.py:195-232,276-285,327-330`.

The seven internal PINS and external ten-member manifest really match, and guard/control pins precede their imports. But the decode run loads **unpinned** `problems/decode_layer/local_check.py`, `reference.py`, `checks.py`, `nvfp4.py`; SOL instantiates a Problem and reads the unpinned decode TASK.md plus that reference closure. Those files determine cases, correctness, precision, geometry and floors. Other adapters likewise load unpinned project harness/reference dependencies. The prereg/spec, effective launcher, Python/runtime/package identity and cache compatibility are not bound by this release. Matrix self identity is printed, externally checked once, not internally enforced. There is no final source/control/pin recheck before PASS is serialized.

**Scenario / cheapest proof:** change a checker or floor formula between review and deployment; both v5 preflight checks still pass because that file is not a member. Or change a pinned file after the single initial check; final verdict has no comparison. No repo mutation was made to demonstrate this: `closure_before.json` records actual membership/hashes; direct source tracing establishes the missing edges. This is particularly material in a shared checkout with concurrent owners.

**Fix direction:** a new sealed owner release must cover the actual project transitive source and prereg/launcher/analysis closure, bind the effective runtime/loader identity, assert before import, and assert the full closure again before accepting a verdict. Isolate/identify caches and capture imported source identity rather than relying only on paths or package names. Do not pin arbitrary unrelated files as a substitute for tracing executed ones. MD5 here is accidental-drift identity, not a malicious-code trust boundary.

### R5 — HIGH integration blocker: no warm/path-gated stack10 attempt envelope

**Sites:** `dev/canaries/INTEGRITY_V5_SPEC.md:83-96`; matrix `:243-266,268-302`; `h200/spec/RUN_TEMPLATE.md:13-16,28-33`; `dev/kb/infra.md:325-337,408`.

The proposed 1500 s shell payload starts the matrix directly, with shared default container caches, no separate same-file warm-up after restart, and no hard assertion of stack10's resolved prepare path/switches. A cold prepare can cross internal feature deadlines and still yield correct output on a fallback; that diagnostic would then test a different path from the intended stack10 route. The KB records this actual class of failure; warm/cold state cannot be inferred from the two inexpensive 5070 controls.

**Actual work accounting:** v5 prepares the real control **once** (`:253`) and shares its state across all eight kinds; it does not perform eight full prepares. Decode has two SMALL cases × two seeds per kind; successful timing paths additionally do graph warm-up/capture, two fresh correctness replays, 20 profiled replays, allocator poisoning, reference work and repeated data generation. Canary-specific capture rejection can shorten this. Adding the required throwaway warm-up creates another prepare process. No measured full stack10 v5 H200 wall time or justified all-stage cap is supplied. 1500 s is a fail-stop cap, not evidence of sufficiency or guaranteed timeout.

**Fix direction:** owner preregisters a bounded whole attempt covering same-file warm-up, resolved path gates, matrix, analysis and cleanup. Establish a source-based reservation and preserve actual stage durations; do not automatically reroll a timeout. A changed prepare/path/candidate requires a new pin and review. Stack10 here is a historical diagnostic control; passing it cannot qualify a portable successor or erase known serving-portability restrictions.

### R6 — MEDIUM: “JSON for every verdict” excludes real failure paths; stale PASS must never be reused

**Sites:** matrix `:28,307-324`; spec `:57-59,86`.

Import errors occur before `main`; usage/output-directory/existing-file checks occur before its try; evaluation and exclusive output creation/write occur after it. The shell's md5/guard preflights also exit before creating a matrix JSON. Thus “any top-level exception” and “written for every verdict” are too broad. Exclusive `open('x')` correctly prevents overwriting, but output is reserved only after work; a concurrent same-path attempt can perform all work before losing that race.

**MEASURED actual CPU entry points:** bad control md5 writes INVALID rc2 with no rows; pre-existing scratch PASS remains byte-identical while the new process exits rc1; `python -S` produces an import failure and no JSON (`output_probe.jsonl:1-3`). The existing PASS was fabricated only in isolated scratch and was never accepted as a production result. This source does not turn the new failure into success if rc is respected.

**Fix direction:** document failures before a verdict is possible and require fresh run-id/path + matching rc + fresh complete output at collection. Reserve an exclusive run directory/output ownership before expensive work, publish complete output safely, and never let stale JSON or PASS text override the current process/shell failure. Normalize unexpected evaluation/write failures to an invalid attempt where possible, without overwriting an existing artifact.

### R7 — MEDIUM: hardware capability is logged but not checked against the selected device

**Sites:** matrix `:63-69,235-241`; `integrity_v4.py:244-256`.

Device-name selection fixes the actual H200-versus-5070 mistake and rejects A100. However selection is by substring alone; capability is only logged, and local max-clock lookup queries all GPUs without binding its first result to Torch's selected device. No supported `(device identity, capability, SOL basis)` consistency gate exists. This is a missing mismatch gate, not an observed wrong H200 allocation.

**Cheapest proof / fix direction:** CPU fixture tests should reject inconsistent name/capability/selected-index facts; bind 5070 clock facts to the same selected GPU. Require supported H200/5070 identities and matching architecture (9.0 / 12.0 respectively), refuse unknown/mismatched evidence, and retain the declared datasheet/JUDGE_HW basis. Root must verify the actual container device/runtime later; no device query ran here.

## What v5 does establish

**0765:** recovered report `dev/kb/recovery_box0762_0765_2026-10-31.md:136-153` places the original refusal before candidate import/prepare and every row. NO BASE/P1/C1-C6 row was tested. The latent wrong-floor/NO_FLOOR bugs explain why v4 acceptance would also have been unsound, not what 0765 measured.

**Guard and shell:** exact-main-in-same-dev/canaries, guard md5, canary location, remote opt-in/env/job-id/root/cwd/`.dockerenv`, and no fallback for incomplete remote opt-in are real checks. Ordinary `python -c`, copied submission and foreign-main tests refuse. The `--explain` CLI **deliberately substitutes the future matrix main** (`canary_guard_v5.py:141-142`); it is not an always-failing main-name preflight. With the exact proposed `bash -c` and `timeout` argv plus attested remote facts, the pure guard and actual CLI branch return REMOTE_OKC_DEV/rc0 (`probe.jsonl:31,50`). The independent real, unqualified desk shell under `set -e` returns rc4 and does not reach its scratch sentinel (`closure_before.json`, final line). This is a safe failure, not remote launch acceptance.

The actual source chain is queue option parsing `remote_dev.sh:818-845` → per-job env/OKC_JOB_ID `:464-470` → `docker exec -w "$REPO" ... timeout ... bash -c` `:488` → md5 preflight → guard explain → fresh-dir test → matrix. This parser accepts the proposed positional `okc-h200p`. Container creation supplies the three exact `/okc_cache` env strings and cwd (`:1055-1067`), but an existing container is reused (`:1050-1052`); its actual identity/mounts/env/`.dockerenv` remain unverified. Local source chain is gpurun → flock/shared-lock wrapper → systemd-run user scope; actual local-context receipts corroborate it for those controls only. No complete qualified local or remote CLI was executed in this CPU review. R1 prevents certifying either complete chain as fail-closed on missing ancestry.

**SOL / MEASURED CPU arithmetic:** actual inline `sol_gate_v211` → `sol_gate` → pinned `replica_core.JUDGE_HW` gives 4.8e12 B/s and 989e12 dense BF16 FLOP/s. Decode `{batch:1,ctx:10,layer:sliding}` yields **34.7550933333 us H200** versus **186.188 us 5070 Ti**; a synthetic 60 us time is SUSPECT only under the latter (`probe.jsonl:52-53`). These are computed theoretical bounds, not GPU latency measurements. 5070's basis is 896e9 B/s and 87.9e12 dense FLOP/s at 2452 MHz, scaled upward for higher maximum clocks. Unknown A100 is refused (`:54`). The bf16 registry declaration is selected by actual control md5, preserves FP32 router bytes, and uses the lossless 12-bit weight lower bound; matrix does not invoke the separate replay/provenance interface or measured-byte evidence. No candidate geometry/precision relaxation was introduced by v5. Missing transitive floor sources remain R4.

**Acceptance / MEASURED CPU:** exact eight-kind ordering/uniqueness, missing/duplicate/unknown-kind rejection, unknown flags, NOT_RUN, direct EXCEPTION, and INVALID precedence work. BASE/P1 caught means FAIL; C1-C6 clean means FAIL. NO_FLOOR alone is informational: CLEAN control remains CLEAN, clean canary is a miss (`probe.jsonl:14-21`; author tests). A live CUDA probe after each row marks the current row EXCEPTION and later rows NOT_RUN on a sticky error (`matrix:288,295-297`); no real sticky GPU fault was tested here. Baseline timing exceptions are printed and suppressed (`:257-264`), and baseline timing-check reasons are discarded (`:260`); absent baseline/valid comparison must not become a speedup claim.

**Lineage / MEASURED CPU source comparison:** all seven canary function source segments match canary.py exactly; load/span_us/tryload/adapter/timed_graph match v4 exactly (`closure_before.json`, final three lines). Original canary/v4 hashes still match their recorded originals. Body preservation does not independently requalify their GPU behavior.

## CPU and existing receipt evidence

Scratch prefix `S=/tmp/integrity_v5_sol_tg4ybe`. Repro commands (CPU only):

```text
CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1 TMPDIR=$S .venv-judge/bin/python $S/probe.py
CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1 TMPDIR=$S .venv-judge/bin/python $S/closure.py
CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1 TMPDIR=$S .venv-judge/bin/python $S/output_probe.py
CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1 TMPDIR=$S .venv-judge/bin/python dev/canaries/test_integrity_v5_r2.py
```

The author's suite was independently rerun: **57/57, rc0**, `S/author_cpu.txt` md5 `75ae6261b65c531381fb222e3d258374`, identical to the supplied CPU receipt. This count is not evidence of a production guard launch. Independent `S/probe.py` md5 `826172c158f2b1aec0839b0567f9ef19`, output `S/probe.jsonl` md5 `adc32b41f32bc05deac824d9ae94909d`, empty stderr; `S/output_probe.jsonl` md5 `2ae2d012317f7cdd8ba621cc899f5b8c`. Scratch is ephemeral; concrete source sites, scenarios and outcomes above are the durable evidence summary.

Existing GPU receipts were read, not rerun: `integrity_v5_local_2026-10-31/v5_bf16_proj.json` md5 `929ac7a4e25ff616728e9eca8c1ebd63` and `v5_decode_layer.json` md5 `cc98b37f4211b9dbda7259ffab8420dd`. Both record RTX 5070 Ti, cap [12,0], LOCAL_GPURUN, ordered eight rows, expected outcomes and PASS rc0. Prepare_s **1.3 / 1.9** are MEASURED-in-those-receipts, not new timings (`JSON:27-28`); controls are r13_hybrid / o10k_cz, not stack10. Their logs end `VERDICT PASS rc=0` and `rc=0`; initial stale-lock cleanup permission warnings precede both runs. Those warnings do not invalidate the row records by themselves and do not prove cleanup succeeded. C3 reports WRONG_OUTPUT plus capture invalidation; C6 reports unjoined capture. Generic-error acceptance remains R2 even though these particular records have plausible intended causes. No new performance claim follows.

## Pin ledger and scope limits

All supplied pins matched before source/proof work and again at final closure. `S/closure_before.json` and `S/closure_after.json` are byte-identical (md5 `701a45bf48167c64605729f36f1ee061`); they also list the inspected extra checker/launcher files, their membership and CPU interpreter identity. The following release members are verified. No inspected integrity source was edited.

| Artifact | MD5 |
|---|---|
| GROKBOT 1350 handoff | `3596be3f953dc3eebc5721c704ea1eef` |
| INTEGRITY_V5_SPEC.md | `50c33a766cda558918d33010ff0604f5` |
| MD5SUMS_integrity_v5 | `c689e23d37351d8e8d230e6fa75f90e1` |
| canary_guard_v5.py | `e9941906394453dab511b36c534b389a` |
| canary_v5.py | `925f22f25df459021e8db80fbb96f225` |
| integrity_matrix_v5.py | `026cb8e401ccfb7558d7d9551bbdae38` |
| test_integrity_v5_r2.py | `480157cdc0f5a2426ee3a1c35c4a1f91` |
| integrity_v4.py | `b3097660c3716a0483d59888d06d5656` |
| sol_gate_v211.py | `8b180021bb290d8f0e45c131d0bcf841` |
| sol_gate_v21_registry.json | `85afa2cc8748f6e8fac5eb000cb9c2d0` |
| sol_gate.py | `0fd195724df96ee0239632fad70013c2` |
| replica_core.py | `bd3aaa325945d730d6f1e399477ead6d` |
| stack10 control | `1c7a451ee56156b7d8ca58f37b3cdf97` |
| README_lineage_v5_addendum.md | `1bfdcfcba474343ffa8d3d7408fcdf55` |
| original canary.py | `660ab5ba5c6074bb282ab5dd366f6138` |
| original integrity_matrix_v4.py | `2cd998093d107bafc15f436fad9205c9` |

This is an **integrity diagnostic with intentionally invalid variants**. Its single-case CUPTI/torch.profiler spans, zero-work graphs and serialized kind order are not clean kernel-ranking evidence. Do not require a performance A/A/nsys campaign just to demonstrate rejection; state the correctness-only scope in a new owner release. If any performance/ranking/absolute-latency claim is made, the standing template applies: unprofiled balanced A/B + A/A, correct hardware/clock readback/P4 record, hard paths, separate per-kernel nsys on both arms and measured wait/floor ledger/lane diagram. Profiler spans cannot substitute for that. The 2000 queued-replay gate before relevant async judge checks is neither performed nor waived here; no judge check/submit/withdraw is proposed, and no canary belongs in a board candidate.

Root-only later facts remain OPEN: actual container/image/interpreter/packages/loader/mounts/cache identities and `/proc` completeness; remote guard explain and matrix-main behavior; same-file restart warm-up; exact path/switch admission; fresh exclusive run directory; whole-job deadline and residual-process/GPU/clock restoration readback. `remote_dev.sh` tags job processes and uses external timeout, but CPU source review does not prove orphan-free cleanup or supported clock behavior on a real run. These operational facts are separate from the CPU source verdict. Current corrected weekend authority removes the old 03:00 CET cutoff; this review asks no fresh GO and releases nothing.
