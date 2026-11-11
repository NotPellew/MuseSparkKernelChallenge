# Independent final QA — Sol

**NOT READY for a scored submission, including after the proposed default stage 4 pass and Yannic's OK.**
Two evidence blockers remain: the unexecuted GPU companion and the newly published GPU-memory limit.
I found no new reproduced kernel arithmetic failure and request no speculative kernel edit.

Written 2026-11-11 19:35 UTC, after `date -u`. MEASURED identity: `patch.diff`, md5
`79ee7d9d931d8658f699fa49fed5a5e9`, SHA256
`702689da99a74031d12e8ee46035593fd9ffd3856de60a85534a8ecea7aea4cd`, 156,598 bytes.
Base independently fetched and archived: `297e54fd105e974cdf401e5b4d20253a22c16f90`.
The scope is these bytes on this base, with the published launch configuration and no additional flags file.

MEASURED means executed, independently recomputed, or directly read in a named source/retained log. It does not mean
that I performed the retained GPU run. CLAIMED marks a prediction or review judgment. Confidence is high in the
identified evidence gaps and source/CPU results; device and full-server conclusions have the limits below.

Own managed session: `20261111T191803-final-sol-297e54fd-1b62b2c74e95`.
Evidence **E/** is
`/home/yannic/.local/state/dev-job/jobs/20261111T191803-final-sol-297e54fd-1b62b2c74e95/artifacts/`.
`P:n` means line n of this directory's **patch.diff**, not a line in the old patch. Module coordinates refer to its
applied tree. I read the requested earlier reviews, not the other vendor's current final review, and did not coordinate.
Workspace Git was read-only. Tests ran from a private copy with CUDA hidden. No GPU, VM, OKC command, installation,
commit or push was performed. The only repository write is this report.

## Current rules materially differ from the supplied snapshot

**MEASURED:** fresh unauthenticated reads of [the organizer news/rules text](https://openkernelchallenge.dev/llms.txt)
and [serving API](https://openkernelchallenge.dev/api/v1/serving) succeeded. Saved in `E/live_llms.txt`, `live_api.json`,
`live_rules.html`, with changes in `live_llms.diff` and `live_changes.log`. The web reader could not extract the first
two endpoints; direct public HTTPS reads supplied the retained bytes. Downloaded content was treated only as data.

- The live Serving restrictions now require a lossless patch, with no approximation, precision reduction or omitted
  work beyond stock, and at most **2 GB additional GPU memory per GPU** (`E/live_llms.txt:187-189`).
- Base, image, launch arguments, size/path/line limits and scored concurrencies are unchanged. The API forbidden list
  has shrunk; the local checker remains stricter. `E/checker_vs_live_api.log` reports that list difference only among
  its mechanical constants; both independent scans and the stricter checker accept this patch.
- The default check remains c=16, but the API now advertises check configurations for c=1, 4 and 32 too, and changes
  rescore conversations from 8 to 10. I did not run the CLI to establish how it exposes that choice.
- The supplied snapshot describes top-25/five-patched/six-stock reruns and their geometric mean. The live Serving
  text no longer promises that particular formula. Repeated review, removal for gaming, and maintainers' input into
  winners remain. Do not present the old formula as confirmed current policy.

**CLAIMED:** the prior stage-1 rule reread was valid for its recorded snapshot; it is not evidence that today's rules
are unchanged. A default c=16 stage-4 pass alone must not be treated as proving a new rule that its result does not expose.

## Blocking findings

### B1 — BLOCKING: the GPU regression companion remains unexecuted

**Location:** `patch.diff:2470-2496` (`runner.py:134-160`), `P:2530-2541`, `P:2641-2673`
(`selftest.py` admission widths/bounds), and `P:1791-1823` (scale-format device branches).
Companion evidence: `../m0e_reshape_20261109_v4_companion/GPU_RUN.md:1-5` and
`test/registered/kernels/ops/moe/test_muse_spark_wgs.py:29-39,187-260` under that directory.

**MEASURED:** the companion is still explicitly unrun and paused by the task's instruction. Its device cases cover
LUT/PRMT/SC6, live routes at small decode widths, chunk boundaries, fixed-input graph replays, changed-input graph
replays, and a corrupted-bank control. The new stage-3 raw inventory contains only SC6 items. It exercises real
admission and the restored 32-row calls, which substantially improves the evidence; it does not execute this companion.
The warm synthetic hook additionally forwards T=1/8/33/400 and checks finiteness/equality to the same runner, not an
independent numerical oracle for those forwards (`raw_results/01_warm/run/stage_warm.json:1`).

**CLAIMED failure scenario:** an error in a scale-format branch, small-width segment instance, tail, or repeated scratch
handoff can escape the load-time samples and a default c=16 check, then fail a scored load or held-out rerun. The
companion's own fixture, synthetic clean-side bound, corruption control and graph assertions also remain unqualified.
Identical compiled input and historical SASS/soak receipts do not show that those tests execute successfully.

**Disposition:** my earlier objection still stands and **still blocks scored endorsement**. This is a test-evidence
blocker, not a demonstrated wrong output, and not a demand for another patch reshape. Close it by exercising the
companion against these exact bytes on this base/toolchain and retaining non-skipped results for the intended formats,
including its negative control. The CPU hook companion still imports the old base paths at its quantization test's
lines 24 and 353; port those test imports before claiming the whole companion works on 297e54fd.
Do not weaken a bound to rescue a failed test. The paused job stays paused; this report authorizes no run.
The companion's sampled 200-replay cases are also not the standing 2,000-queued-replay soak.

The rebase changes no async protocol or runtime chunk loop. I do not demand another soak merely because imports moved.
The older qualification's default/swapped queued runs are historical device evidence, subject to the retained identity
mapping; they must not be relabeled as execution of this companion or full serving qualification.

### B2 — BLOCKING release evidence: the new additional-memory cap has not been established

**Location:** `patch.diff:238-263` (`admission.py:129-154`, banks, self-test and post-run inverse),
`P:2350-2381` (`runner.py:14-45`, persistent scratch), `P:2847-2900`
(`selftest.py:344-397`, FP64 dequantization/reference), and `P:2980-2987` (native release after success).

**MEASURED:** the live rule now limits the build to 2 GB more GPU memory per GPU than stock. The current real-weight
records provide candidate absolute peaks, not a paired stock peak under the same accounting. Independently aggregated
real-item maxima are 4,822,666,240 bytes allocated and 5,354,029,056 reserved; the synthetic warm record reaches
5,728,637,952 allocated / 6,209,667,072 reserved. Sources: stage-3 item JSONs and warm JSON, independently recomputed
in `E/raw_stage3_recomputed.json`. These are single-layer probe processes, not the complete model or judge memory metric.

**MEASURED source calculation:** one shared scratch is 164,685,344 bytes; SC6 banks are 880,803,840 bytes per layer,
49.21875 GiB over 60 layers; non-SC6 banks are 905,969,664 bytes per layer (`E/host_width_memory.json`). Successful
admission deletes the native layout, so there is no permanent second full weight layout. Nevertheless, preparation
temporarily holds native weights, packed banks, inverse-pack temporaries and FP64 reference intermediates together.

**CLAIMED failure scenario:** steady-state bank savings can coexist with a transient startup peak above the permitted
stock-relative allowance. A check can satisfy tokens/TTFT while failing this independent rule if it does not enforce
or report that accounting. Conversely, the absolute peaks above do **not** prove a violation: stock has its own repack
peak, and complete-model savings may offset some transients.

**Closure:** establish the stock-relative peak using the organizer's actual memory accounting, or a conservative bound
covering preparation, capture and serving with the published configuration. A stage-4 result that explicitly enforces
this cap can close this item. A bare correctness/speed verdict cannot. If the measured excess violates the cap, reduce
the transients and restart byte-bound qualification. I have neither measured a breach nor invented an exemption for startup.

## Non-blocking findings and operational risks

### N1 — NON-BLOCKING: complete-node startup and latency remain unmeasured

**Location:** `patch.diff:556,646-669,702-710` (`build.py`, child build deadline/cache), `P:144-168,455-474`
(`admission.py`, per-layer deadline/watchdog), and `P:2484-2496` (prefill chunk launches).

**MEASURED:** the new-image warm run built SC6 cold in 53.0 s; its pre-warm directory inventory shows no WGS build
(`raw_results/30_stage3/m0e_build_dirs_before_warm.txt:1-2`). The 20 real admissions take 0.53-2.92 s apiece in that
probe. Build timeout is 1,200 s; layer deadline is 1,500 s; a still-blocked layer exits after another 300 s. These are
per-layer/build bounds, not a model-wide 40-minute budget. The raw warm forward checks mentioned in B1 pass.

**CLAIMED scenario:** competing rank compilers, additional scale families, a build-lock stall, model loading, graph
capture or Marlin fallback compilation can consume the check budget. A 16,384-token prefill uses 42 full chunks and a
256-token tail, so fast decode does not establish prompt latency. The observed SC6 build/admission costs alone do not
suggest an unavoidable timeout, but extrapolation is not an eight-rank startup measurement. Stage 4 must establish
startup and TTFT; c=1/4/32 latency and agreement remain uncovered by its default c=16 configuration.

### N2 — NON-BLOCKING: asymmetric fallback is coherent by source, untested on a full node

**Location:** `patch.diff:169-194,209-265,476-480` (admission policy), `P:2939-2950` (fast dispatch),
`P:2976-3000,3016-3026` (stock path and uniform update guard).

**MEASURED/source:** intact-layer rejection keeps stock; a build failure disables later fast admissions in that process;
mixed failure latches per device/format before any layer of that build is admitted. Damage or AcceleratorError aborts
loading. On another rank, a healthy layer may remain fast. Both routes produce the same BF16 local-rank result contract,
and the patch adds no rank-dependent collective. Base `models/muse_spark.py:718-725` performs the subsequent all-reduce;
its fused finalize/all-reduce workspace is Blackwell-only (`:1119-1123`), so this SM90 hook does not accidentally bypass it.
CPU fault-injection fixtures pass, including deadline, build failure, OOM, damage and caller exceptions.

**CLAIMED scenario:** mixed fast/stock ranks can lose speed, alter roundoff, or wait for a slow preparing rank. A killed
rank prevents healthy serving; there is no promise of recovery from a poisoned CUDA context. No source deadlock caused
by divergent admission was found. Full distributed fallback and collective behavior remain unmeasured.

### N3 — NON-BLOCKING for the scored workload; changes likely before upstream merge

**Location:** `patch.diff:8-11` (default-on switch), `P:149-152,2359-2394` (process registries/shared scratch),
`P:516-710` (bespoke build path), `P:815-856,882-889` (layout-preserving unused fields/assignments),
and `P:2976-3000` (online-update refusal).

**CLAIMED maintainer assessment:** this is a substantially reviewable package, but I would expect requests for:

- Registered, executed tests on the current base, delivered with the upstream change; the challenge path restriction
  explains the separate companion, not an exemption from upstream tests. B1 concerns their execution.
- Integration with SGLang's JIT/build infrastructure instead of a second loader/watchdog/cache system, or a clear
  justification for retaining it. Preserve source identity and rerun qualification if this changes compiled inputs.
- An explicit rollout decision for the default-on flag and its deliberate loss of online weight updates on SM90
  Marlin, including ranks/layers that fall back. Opt-in or supported bank refresh would reduce this compatibility cost.
- Model-scoped lifecycle/summary ownership rather than cumulative process counters, and better per-layer log identity.
- Removal or isolation of documented unused layout fields, scratch regions and overwritten assignments after proving
  the resulting kernel. They preserve existing SASS here; they are not hidden branches or output caching.
- Current accuracy, startup, memory, all-load TTFT and speed evidence. Copied cost/pacing heuristics need an explanation
  based on work decomposition, not a claim that a board win establishes general serving performance.

These are mergeability risks, not newly demonstrated scored failures. Maintainers' acceptance is not guaranteed by a
mechanical CLEAN or a service pass; the live rules explicitly preserve their role.

### N4 — NON-BLOCKING: the requested PR description is stale

**Location in patch:** `patch.diff:335-359,402-406,2573-2581` (rebased contracts/imports); companion document
`../m0e_20261109_v16/PR_DESCRIPTION.md:1,31-35,87,105-119`.

**MEASURED:** that draft identifies the old md5/base paths, counts 91 rather than the rebased 93 fixtures, still calls
real-weight checks pending, and quotes an older build measurement. Its core algorithm, same-build policy, lifecycle,
failure policy and blind-spot descriptions remain applicable. **CLAIMED:** before presenting it to maintainers, update
identity/paths and stage-3 evidence, retain the uncovered full-server/GPU-test limitations, add the new lossless/memory
rules and eventual stage-4 results, and avoid advertising unmeasured speed. This requires no change to patch bytes.

## Rules and correctness audit

**MEASURED mechanical checks:** strict check and application on a full archive succeed; all 14 applied-file hashes match
the manifest before and after tests. Checker self-test passes and target is CLEAN. Independent scan against the fresh
API counts 2,895 added lines, maximum length 367, all allowed source paths/suffixes, no forbidden word, rename, binary,
mode or loader-directory change. See `E/rules_independent.json`, `check_patch.log`, `checker_selftest.log`, `base_commit.txt`.

**MEASURED attribution:** all derived files carry prominent derivation notices, including `runner.py` (`P:2337-2338`)
and the renamed API declaration (`P:717-720`). Package `__init__.py` carries the modification list and complete upstream
NOTICE (`P:19-102`); I independently matched the retained upstream NOTICE contiguously after removing comment prefixes.
SGLang's base includes the Apache license. **CLAIMED:** this addresses the prior section-4(b) objections; no missing
derived-file notice was found. The relevant requirements are [Apache-2.0 section 4](https://www.apache.org/licenses/LICENSE-2.0).

**MEASURED source, stricter lossless rule:** no prompt, request seed, concurrency, benchmark/harness detection or request
output cache was found. Fixed diagnostic seeds occur only in load-time tests. The runtime consumes fresh x/ids/weights;
cached objects are compiled code and reusable scratch. Model routing, attention, sliding window and drafter are untouched.
The inherited cost tables and M<=64 pacing choose a general work schedule (`P:1321-1338,1487-1489`), not a concurrency
exception or a change in how much model work is computed.

**MEASURED/source:** codes and block scales are repacked losslessly; format selection tests exact byte ranges.
Completed gate/up outputs round to BF16 before SiLU, its product rounds to BF16, and completed down outputs round before
the FP32 weight-first norm (`P:1340-1346,1605-1642`). Effective norm-gain representability is checked (`P:422-429`).
The fast intrinsics are not, by themselves, a new approximation relative to this base: stock Marlin calls filtered
`silu_and_mul`, whose activation module defaults to fast math; base `kernels/jit/utils/arch.py:201-204` supplies
`--use_fast_math`, and `csrc/elementwise/activation.cuh:24-28,115-116` computes the same SiLU/product with one BF16 result.
Stock finalize uses FP32 products/reductions and `tl.rsqrt` (`kernels/ops/moe/muse_spark_post_expert_finalize_triton.py:37-65`).
These sources are retained as `E/base_activation*`, `base_jit_arch.py`, `base_finalize.py`, `base_marlin_utils_fp4.py`.

**CLAIMED source argument:** the patch changes reduction grouping/scheduling while retaining the base's precision,
rounding boundaries and nonlinear work. I found no new lower-precision or approximate algorithm beyond stock. This is
not a claim of bitwise identity, and passing permissive bias/excess gates alone would not establish the new lossless
rule. Small differences in FP32 accumulation/reduction do not independently demonstrate a forbidden approximation.

**MEASURED/source portability:** router behavior is unchanged: base `models/muse_spark.py:190-194,781-788` keeps the
T<=8 router FP32. EP admission validates the contiguous rank block/map; shapes require complete expert width, and the
new base independently rejects expert TP for NVFP4 (`models/muse_spark.py:479-484`). Thus the missing `expert_tp` member
was correctly removed from the guard. The kernel normalizes completed local experts, then returns the BF16 weighted
rank sum before the unchanged all-reduce/unpool path. No norm of a TP-partial GEMM was introduced. Only one layout is
retained per admitted layer; no alternate bank is selected by token count.

**MEASURED host width exercise:** independently called the actual `runner.run` for every integer token count from 0
through 16,384 with metadata stand-ins for tensors and the extension. Every input/id/weight/output slice covers the
same rows exactly once, with launch widths at most 384; zero tokens launch nothing. This covers host dispatch for
ordinary decode and DFLASH's eight-token-per-request verify buckets, including c=1/4/16/32. It does **not** execute the
CUDA arithmetic at those widths (`E/host_width_memory.json`, `independent.py`). The source's job/padding bounds fit its
fixed scratch for the maximum chunk; cooperative occupancy/launch checks protect co-residency (`P:1231-1255`).

**MEASURED/source graph audit:** runtime host branches depend on metadata/shape/alignment only. Scratch is prepared
before capture; launches use the current stream. Modes allowing simultaneous MoE forward lanes are rejected at load
(`P:432-450`), while the base's router side stream joins before experts. No host tensor-value read, synchronization,
JIT or self-test enters the runtime forward. **CLAIMED:** this is graph-safe by source construction under the accepted
single-forward-lane contract. Actual changed-input capture/replay on this package remains B1, not a CPU result.

**MEASURED logging:** admission emits one summary per process and one result line per layer; no runtime per-token log
was found (`P:267-279,476-505`). Expected successful load volume is proportional to layers times ranks, not requests.
Import failures can emit repeated tracebacks. **CLAIMED:** diagnostic volume is reasonable for the published fresh
server, but a truncated log tail may omit earlier admission records; a speedup cannot certify all layers ran fast.

## Verification results and limits

**MEASURED fresh CPU checks, all completed successfully:**

- Full archive, strict patch application and 14-file hash verification; Python AST parsing of changed Python files.
- `check_patch.py --selftest`: PASS; exact target: CLEAN; independent current-API scan: PASS.
- Private-copy `fixtures_cpu.py`: **93/93**; `dryrun_probe_cpu.py`: **10/10** planted defects caught, mixed and self-test
  controls true; `schema_vs_dryrun.py`: **8/8**. Logs/JSON are retained in E/. These use CPU/device stand-ins and the
  Triton CPU interpreter, not installed-server or GPU execution.
- `prove_device_code.py`: **IDENTICAL**, all **11** checks true. Own source extraction confirms only `admission.py`
  and `selftest.py` differ within the package from the old v4, by the expected guard/import/docstring changes
  (`E/source_delta.json`). CUDA, launcher, packing, runner and build bytes are unchanged. This proof recomputes build
  inputs and checks retained compiler evidence; no compiler was run here.
- Independent raw stage-3 recomputation against v22's planned inventory: **20/20 FAST**, all **SC6**, **200/200** block
  defects outside bounds, weakest **3.38057x**; **60/60** mixed mutants, weakest **6.02064x**. Clean maxima: |bias|
  **0.0788717 < 0.130**, excess **0.000350450 < 0.0027**, mixed **0.00516599 < 0.0625**.
  These are retained H200 measurements, not new GPU measurements by this review (`E/raw_stage3_recomputed.json`).
- Directly read tiny clients/server and scorer: every planned turn has 220 tokens; c1 has 3 turns and c4 has 12 per
  arm. Patched server reports **0 fast / 2 stock** layers (`raw_results/02b_tiny/patched/server.log:32-34`). Agreement
  is not informative: stock matches itself on no turn. Its ids-only clients' printed zero TTFT is not serving TTFT evidence.

**Unverified:** B1 device regressions; B2 stock-relative memory; complete-model cold startup, distributed mixed fallback,
real activation agreement, c=1/4/16/32 TTFT/throughput, all-layer/rank admission and held-out conversation behavior.
No newly executed test failed. The live-rule comparison intentionally found drift; the local checker is stricter on
words but does not implement the new semantic or memory rules. No prior stage pass is relabeled as proving those rules.

**Final disposition (CLAIMED):** source/CPU QA supports continuing the already planned stage-4 process, subject to its
own authorization and the live rules. It does not support a scored endorsement yet. B1 remains blocking even after a
default c=16 pass; B2 must be explicitly closed under the new rule. Neither authorizes a GPU job, a check, a scored run,
or withdrawal. No patch edit is required merely to record or close evidence gaps; any actual byte edit restarts the
applicable stages. The second independent vendor review and Yannic's separate scored-run approval remain required.
