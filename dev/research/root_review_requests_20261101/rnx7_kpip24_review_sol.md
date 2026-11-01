# Independent exact release review: RNX6 warm/cold v7 and KPIP v2.4

Review completed 2026-11-01, following UTC clock readback `2026-11-01T02:22:01Z`. Reviewer: Sol; work performed directly, zero children.

| Scoped target | Verdict | Authorized interpretation |
|---|---|---|
| WARM: J1b v7 | **CLEAR** | One bounded root-owned correctness/contact run under the existing operational envelope. |
| COLD: J3 v7 | **CLEAR** | One bounded root-owned cold correctness/contact run through the new wrapper. |
| KPIP v2.4 | **CLEAR** | One bounded root-owned reduced counter-collection attempt with the explicit command below. |

No operational false-acceptance blocker found in these deltas. CPU-clean plus this independent delta review and owner/root intake satisfies the supplied TEST_FIRST release criterion. A second vendor, full historical suite, shared-runner cleanup, or polish is not a prerequisite. These verdicts do not authorize this reviewer to operate anything.

## Independence and execution boundary

Read TASK.md, root AGENTS.md, applicable ancestor/scoped AGENTS locations (no additional scoped file present), TEST_FIRST_H200_20261031.md, POST_H200_TESTFIRST_20261101.md, actual failed receipts, and release sources/preregs. Did not read `dev/research/reviews_20261101/*`, Grok's answer, or prior peer review contents. Historical review files listed in manifests were hashed only. This initial report is to be sealed with MD5 and SHA256 in the owned scratch directory before any optional comparison. No comparison was needed.

All executable CPU probes used the actual `dev/gpurun`, with `OKC_NOLOCK=1 OKC_MEM=1G OKC_SKIP_STALE_LOCK_CLEANUP=1 MAX_JOBS=1 PYTHONDONTWRITEBYTECODE=1`. TMPDIR was the private mode-0700 directory `rnx7_kpip24_review_sol_scratch/.cache/disk_tmp` under this report's directory; `.cache/` is ignored by the existing root ignore rule. No actual GPU, native compiler, torch/numpy import, device enumeration, Docker, ncu, SSH, VM, queue, okc, Git, installation, download, or network operation occurred. Fake torch/SGLang module objects were used only to exercise preflight control flow. No actual library dlopen was used for KPIP tests; the existing wrapper's stdlib libc/prctl containment helper was exercised with harmless fake shell jobs.

Writes were confined to this report and `rnx7_kpip24_review_sol_scratch/`. All old seals/results and other agents' files were preserved. The supplied reviewed/live-tested host independent timer, whole-container teardown, and FIFO envelope remains the operational boundary; this focused review neither replaces nor requalifies it.

## Exact pins and source identity boundary

The following are **MEASURED**, before and after the CPU probe campaign. Full MD5/SHA256 inventories are in scratch `closure_before.json` and `closure_after.json`: 129 unique files across 10 recursively checked manifests; zero manifest mismatches and zero changed files.

| Manifest | Exact MD5 | Entries |
|---|---|---:|
| `dev/research/portable_jobs_2026-10-31/j1b_v7/MD5SUMS` | `43005ef74e290830cbb9b4b9ec50cf7f` | 6 |
| `dev/research/portable_jobs_2026-10-31/j3_cold_v7/MD5SUMS` | `5ac445c045daa44a34a0a71940201d68` | 6 |
| `dev/research/kperm3_imad_prof_2026-10-31/v2_4/MD5SUMS` | `a029b7796a5e175a917375fa5d2bd08b` | 81 |

RNX6 identity anchors, also unchanged before/after:

- `problems/decode_layer/stack/stack10r/cand_stack10rnx6w.py`: `57576f4278b7f570239cd0f2631bf603`.
- `problems/decode_layer/stack/stack10r/cand_stack10rnx6.py`: `339a1ebc314805682291d96ea8ec5d68`; diagnostic/nonqualifying, no promotion.
- `j1b_v6/j1b_driver_v5.py`: `a6ebaa4b0ece32e49560ba9995357fed`; `gate_v5.py`: `c87243d90bcb256ba2e93dddac13b38b`; `j1b_lib.sh`: `1056d8df2679b5bb1409eeef8083a2f7`.
- Warm expectations: rnx6w `06e7846525bc55f608e67d0fb55f684d`, rnx6 `253fd4a6413cb33b4b708215d9322a40`.
- Cold gate and both expectations are byte-identical to j3_cold_v6: `45b47a604dde3482387778095776495f`, `75bc752ed5f89f2180161bd13db7cad5`, `4a42efd9b5c6d040874e681a71c14c59`.
- New shared wrapper: `d4cb710e4197a21320daea86ff6054b7`; its pinned existing launcher remains `b99d7eb73536804e2844ad6baf9c07ca`.

KPIP v2.4 supervisor and analyzer were directly byte-compared against the actual v2.3 copies: identical (`04d88e00c6d5c209450021dee11c346b`, `bcdd376b2cc251a70bdd8aeb6aa82242`). The v2.4 driver is `32b0e42c6b3966cd301cad205949f899`. All old driver functions except main have identical ASTs; removing the added prewarm block makes main's AST identical too. Thus mapping collection/comparison, arm computation, output checking, capture, events, and metrics/launch policy remain in the inherited scope. The large CUDA candidates and historical gate implementation were not re-reviewed wholesale after identity verification.

## Findings, ordered by severity

**Blocking findings: none** for these exact commands under the stated root envelope. The following are fail-closed runtime unknowns or entry advisories, not source blockers:

1. **Runtime unknown — WARM cache/environment match.** `dev/research/portable_jobs_2026-10-31/j1b_v7/j1b_job.sh:47` reads the cache's unique nvcc prefix; lines 51–57 require an absolute executable prefix and, when CUDA_HOME is inherited, identical realpaths before re-spelling it. A different physical toolkit, missing/ambiguous cache prefix, or a still-cold/unknown preflight rejects the run. Cheapest CPU proof: the alias, mismatch, missing/nonunique/relative-prefix, and preflight failure probes in `independent_cpu.log:29` onward. Direction: retain the real H200 failure as INVALID and diagnose prospectively if the actual environment still differs; no forced warm state or shared-runner edit is needed for this release. Actual H200 readlink/nvcc SHA equivalence was not established locally. The root's existing physical CUDA13.0/toolchain preflight remains necessary; blindly unsetting CUDA_HOME or choosing another compiler would exceed this review.

2. **Runtime unknown — KPIP first-contact mapping/capture.** `dev/research/kperm3_imad_prof_2026-10-31/v2_4/prof_drv_v2.py:158` prewarms the exact injection-directory host library and system PTX-JIT soname; unexpected added mappings fail. At lines 497–505 a failed prewarm writes its failure manifest, prints KPIP_PREWARM_FAIL, and exits 5. H200 may still expose missing dependencies, a new mapping, unavailable metrics, or capture failure; these are INVALID learning outcomes. Cheapest CPU proof: supplied CPU9 plus independent missing-library tests and real stdlib hashing of ordinary fake mapped files. Direction: inspect the actual receipt and make a newly sealed prospective fix if needed; never add an acceptance exception or rescue the old result.

3. **Entry advisory — explicit KPIP OUT and cold routing remain mandatory.** `dev/research/kperm3_imad_prof_2026-10-31/v2_4/kpip_supervisor.py:297` retains the inherited v23-named default; `dev/research/portable_jobs_2026-10-31/j1b_v7/j1b_run_v7.py:103` defaults to the warm job. Omitting OUT or the cold job/tag/deadline would run outside the requested exact entry. Cheapest CPU proof: the KPIP fake-exec entry test confirms explicit OUT/seal/reduced forwarding; the J3-tag wrapper fake PASS and cold tag guards also pass. Direction: use the exact entries below. The supplied root plan already does so; no package change is requested.

## Why the repairs preserve the gates

**WARM.** Actual fetched `rnx6-warm-v6_packet/rnx6w/gate.log:2` and `rnx6/gate.log:2` both say `INVALID R precondition: receipt sgl_jit 'cold', want 'warm'`. The source repair changes CUDA_HOME spelling only after physical alias checking, exports that spelling for downstream steps, and probes a private copy of the cache before candidate work. Preflight's crash-on-JIT flag is active for all three probes (`sgl_warm_preflight_v7.py:37`), and cold/setup/error paths return 3, not warm. Probe tuples match both candidates exactly. Its result never populates or overwrites the candidate receipt. The actual driver remains v6, warm gate calls remain mandatory, `gate_v5.py:589` still requires the candidate's own warm receipt, and `gate_v5.py:927` still invalidates any SGLang build in warm mode. A preflight success therefore cannot rescue a cold candidate or a real build. The precise SGLang cache-key explanation in the prereg is an owner CLAIM, consistent with the observed cold receipts; this review tests the prospective control flow without importing SGLang or claiming a real warm-cache reproduction.

**Shared wrapper/COLD.** The actual cold host packet failed at FileExistsError on `/okc_cache/tmp/j1b_run_v5_89.joblog` before OUT existed. New wrapper lines 114–127 use real atomic mkdtemp with PID/UUID/random suffix, then real O_EXCL creation inside a private directory. Two executions of those exact AST statements with the same forced PID 89 and UUID produced distinct 0700 directories and logs. Existing explicit J1B_RUN_LOG remains O_EXCL and preserves its bytes on collision. New J1B_V7_WRAPPED is added alongside the inherited deadline environment; signal latching, subreaper containment, job/receipt return-code handling, sidecar, and bounded publication code are retained. Real wrapper probes with harmless jobs cover J1B/J3 success, collision, timeout, and TERM with invalid sidecar. COLD changes only entry/version/default OUT and wrapper requirement; its empty-cache preparation and cold gate remain unchanged.

**KPIP.** The fetched first-arm manifest's binary mapping set adds exactly libnvperf_host.so from the ncu injection directory and `/usr/lib/x86_64-linux-gnu/libnvidia-ptxjitcompiler.so.580.173.02`. The new prewarm runs before the hashed BASELINE and outside profiling; it requires exactly one injection, loads the host via that injection's absolute directory, resolves one versioned system PTX-JIT mapping, and rejects any additional new path. It changes no profiled work/output, arm, metric, launch count, or acceptance guard. The normal BASELINE collector at `prof_drv_v2.py:507` hashes these actual file-backed objects and checks identity/problems; prewarm's path-only observation is not substituted for that receipt. Subsequent mid and post receipt checks still reject added/removed objects, inode/identity changes, and changed binary hashes. The independent synthetic-map tests exercised the real collector and comparator against ordinary owned files, including late additions, byte changes, replacement inodes, and removal. System-directory acceptance was redirected to the owned fake directory only inside that test module; production constants/source were untouched. Unchanged supervisor lines 469–504 reject nonzero/timeout/no-done failures for each mandatory arm, and lines 566–610 recheck seals and publish the joint terminal outcome. KPIP_PREWARM_FAIL cannot become RAW_COLLECTED merely because a report file exists.

## Bounded root entries and acceptance limits

WARM: `python3 dev/research/portable_jobs_2026-10-31/j1b_v7/j1b_run_v7.py`, tag J1B/unset, wrapper deadline 2400 s, inner 2280 s, root outer cap 2460 s. Set a fresh J1B_OUT; use the reviewed warm cache source. Preserve inherited same-toolkit CUDA_HOME for W1 to validate and re-spell.

COLD: `J1B_RUN_JOB=dev/research/portable_jobs_2026-10-31/j3_cold_v7/j3_job.sh J1B_RUN_TAG=J3 J1B_RUN_DEADLINE_S=3600 python3 dev/research/portable_jobs_2026-10-31/j1b_v7/j1b_run_v7.py`, fresh J3_OUT; inner 3480 s, root outer cap 3660 s. Do not start j3_job directly or through the old wrapper.

KPIP root inner command, explicit fresh OUT:

```bash
timeout --signal=TERM --kill-after=5s 1800s env -u ARMS -u LAUNCHES -u DEADLINE_S -u ARM_TIMEOUT -u KPIP_FLUSH_MB KPIP_V24_SEAL=a029b7796a5e175a917375fa5d2bd08b OUT=h200/results/kpip_v24_attempt1 bash dev/research/kperm3_imad_prof_2026-10-31/v2_4/run_prof_v24.sh
```

Root HOST 1800 s cutoff/whole-container teardown remains stronger than inner finalization. Reduced scope remains the three mandatory arms B_rnx4w_kperm3, B_L5wF, B_L6F; indices 3/5/11, three launches, 512 MiB flush. RAW_COLLECTED requires joint outer/inner rc0, terminal true RAW_COLLECTED JSON, matching VERDICT and final stdout/status artifacts, unchanged closure, and root stopped-container receipts. A printed success, intermediate analyzer result, missing output, timeout, or failed host envelope is insufficient. RNX6 FAIL remains a numerical/path outcome distinct from INVALID; wrapper rc0 alone is not candidate PASS.

One attempt per exact scoped entry, fresh directories, no retries or same-seal rerolls, no reinterpretation of the old failures. Root owns current price strictly below $2/GPU-h, per-hour start limit, FIFO, timer/teardown, fetch/stop and no idle VM. Standing GO covers the whole weekend at needed times; old Monday 03:00/07:00 expiry rules are superseded. Monday evening CET is a planning target, not an expiry. There is no timing-speed, adoption, serving, scored submission, or ALLOWED_BASES promotion here.

## Executed CPU evidence and reproducible commands

**MEASURED:** independent_cpu.log ends `INDEPENDENT_CPU PASS 41 checks`; independent_results.json records each assertion and relevant evidence. entry_guard_cpu.log ends `ENTRY_GUARD_CPU PASS 4 checks`; entry_guard_results.json records exact forwarding/rejection. kpip_supplied_cpu9.log ends `PREWARM_CPU PASS 9 cases`. Total: 45 independent checks plus 9 supplied fake cases, all passing. This is bounded source/CPU evidence, not hardware qualification.

Common command prefix from repository root:

```bash
env OKC_NOLOCK=1 OKC_MEM=1G OKC_SKIP_STALE_LOCK_CLEANUP=1 MAX_JOBS=1 PYTHONDONTWRITEBYTECODE=1 TMPDIR="$PWD/dev/research/root_review_requests_20261101/rnx7_kpip24_review_sol_scratch/.cache/disk_tmp" dev/gpurun timeout --signal=TERM --kill-after=3s
```

Executed suffixes (logs in owned scratch):

```text
60s python3 dev/research/root_review_requests_20261101/rnx7_kpip24_review_sol_scratch/closure_probe.py before
30s python3 dev/research/kperm3_imad_prof_2026-10-31/v2_4/tests_v24/test_prewarm_cpu.py
90s python3 dev/research/root_review_requests_20261101/rnx7_kpip24_review_sol_scratch/independent_cpu.py
30s python3 dev/research/root_review_requests_20261101/rnx7_kpip24_review_sol_scratch/entry_guard_cpu.py
60s python3 dev/research/root_review_requests_20261101/rnx7_kpip24_review_sol_scratch/closure_probe.py after
```

The supplied RNX8 self-test was inspected, not executed: it performs Git discovery and its non-warm preflight can import real torch. Independent probes replace only shell cwd discovery, stop the tested W1/W2 prefix before hook-control/candidate execution, and execute the unchanged preflight with explicitly fake modules. Separate launch-guard probes return before library/source execution. Full source seals were checked despite this safe test adaptation. No unshare/PID-namespace reproduction, real H200 alias/cache warmness, driver execution, numerical/path gate run, actual ncu injection, capture, metrics, or GPU stress was performed. Those runtime unknowns may honestly produce INVALID on first contact.
