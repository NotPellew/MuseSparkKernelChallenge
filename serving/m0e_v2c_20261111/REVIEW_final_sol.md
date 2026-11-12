# Independent final QA — Sol

**CLAIMED verdict: NOT READY for a scored submission, even after a generic default stage-4 pass and Yannic's OK.**
The missing GPU regression companion and incomplete stock-relative memory evidence still block my endorsement.
The new config-only update policy closes the earlier rank-local-policy defects; I found no new reproduced kernel
arithmetic failure or healthy-H200 admission/assertion defect. These are evidence blockers, not measured violations.

Written **2026-11-12 07:33:32 UTC** after `date -u`. **MEASURED identity:** `patch.diff` md5
`75f5bab8c5508f7b3e2645d2ce5fa42a`, SHA256
`80aed9bc6405861e52c239e4ea340cb0d899c8b0c1b896ae477dffc31409f8c8`, **155,628 B**.
Base: `297e54fd105e974cdf401e5b4d20253a22c16f90`; image:
`lmsysorg/sglang@sha256:f832b5c39559c9caa900b22ad37c76fcce66470676855c42052102c537812f1f`.
Scope: these bytes with the published launch configuration; no flags file supplied.

MEASURED means executed here, independently recomputed, or directly inspected in a named source/retained record.
Retained H200 results were **not** run by this reviewer. CLAIMED marks an inference or review judgment.
`P:n` means **this directory's patch.diff:n**, not an older patch's line. `S:path:n` means stock under
`python/sglang/` at the exact base, retained in **E/stock_297e54fd/**.
**E/** = `/home/yannic/.local/state/dev-job/jobs/20261112T071623-m0e-v2c-final-sol-4a8ecc7c82c9/artifacts/`.
Tests used one independent managed dev-job, private copies and hidden CUDA. No GPU, VM, nvcc, okc command,
workspace Git mutation or coordination with the other current final reviewer. The only repository write is this report.

## Blocking findings and the two earlier objections

### B1 — BLOCKING: the device regression companion is still unexecuted

**Locations:** `patch.diff:2421-2447` (runtime chunk/scratch handoff), `P:2477-2494,2593-2624`
(sampled load-time widths), `P:1718-1775` (scale-format device branches).
Companion: `../m0e_reshape_20261109_v4_companion/GPU_RUN.md:1-5` and its
`test/registered/kernels/ops/moe/test_muse_spark_wgs.py:29-39,187-260`.

**MEASURED:** GPU_RUN still says unrun; the KB records the job paused until after stage 4. The v23 retained real-item
inventory selects **SC6 throughout**. Admission exercises its restored small-width split path, but that is not execution
of the companion's live decode-width/route-count matrix, LUT/PRMT paths, fixed- and changed-input graph replays,
chunk tails and corrupted-bank control. The hook's recorded forwards compare to the same runner and check finiteness;
they are not an independent numerical oracle at those widths. The synthetic warm arm explicitly relaxes numerical
bounds for its throwaway layer; it does not qualify the companion's synthetic clean-side bounds either.

**CLAIMED failure scenario:** a format-specific decode error or width-dependent scratch/stream-K handoff error can
escape these startup samples and a c=16 server check, then fail a scored load or a held-out rerun. A default stage-4
pass also does not establish that the proposed regression test itself passes, especially its clean-side and corruption
assertions. Compiled-input identity preserves earlier evidence; it cannot turn an unrun test into a pass.

**Disposition:** the earlier companion objection **still stands and is blocking**. Close it with retained non-skipped
device results against these bytes/current base/toolchain, including the intended formats and negative control.
The CPU quantization companion also still imports old paths at its lines **24 and 353**; port those external-test
imports before claiming a current-base companion pass. No candidate edit is requested merely to reshape the code.
The paused job remains paused; this review authorizes no device work. Its regression replays are not the standing
queued-replay soak. I do not demand a new soak solely for these host/comment changes: the async protocol and runner
are unchanged, and inherited soak evidence remains historical evidence subject to its identity mapping.

### B2 — BLOCKING release evidence: steady savings do not establish the complete +2 GB rule

**Locations:** `patch.diff:180-216` (banks and admission checks coexist with native weights), `P:2315-2343`
(persistent shared scratch), `P:2799-2854` (FP64 dequantization/reference temporaries), `P:2944-2949`
(native release only after admission succeeds).

**MEASURED source arithmetic**, independently recomputed in **E/aggregate.json**:

| Tensor accounting per GPU | Bytes |
|---|---:|
| Stock codes + block scales per layer | 905,969,664 |
| SC6 bank per layer | 880,803,840 |
| Shared scratch, once per device | 164,685,344 |
| Known steady delta, assuming all sixty layers fast/SC6 | **−1,344,764,896** |
| Known steady delta, sixty fast layers without SC6 savings | **+165,184,544** |

The last two rows are **CLAIMED deployment extrapolations of MEASURED size arithmetic**, conservatively including
small per-layer extras and ignoring saved Marlin workspaces. The SC6 row assumes all layers select SC6; sampled real
items are not an inventory of every layer/rank. No permanent second full expert layout was found.

**MEASURED retained v23 absolute peaks:** the real-item records reach **4,822,666,240 B allocated /
5,354,029,056 B reserved**; the synthetic warm throwaway reaches **5,728,637,952 / 6,209,667,072 B**.
Sources: `h200/results/m0e_20261111T232344Z/raw_results/20_part_b/run/items/*.json:1` and
`01_warm/run/stage_warm.json:1`, independently aggregated in E. They include probe/oracle/defect work and are not
a full-model startup memory A/B. There is no matching stock peak under the organizer's accounting.

**The two audits are not two independent full-cap confirmations.** The earlier Sol audit explicitly says complete
peak accounting is UNKNOWN (`../m0e_rebase_297e54fd_20261110/AUDIT_rules20261111_sol.md:56-73`). The Opus audit's
whole-run conclusion relies on post-capture KV sizing and explicitly leaves a load-phase-accounting caveat
(`AUDIT_rules20261111_opus.md:158-178`). I agree with their known steady-tensor arithmetic.
**MEASURED source:** stock resizes KV from free memory after capture and a headroom target
(`S:srt/model_executor/model_runner_components/kv_pool_runtime.py:60-77,141-157`).
**CLAIMED:** that explains why steady use can converge, but is not a bound on allocator/graph/module/context effects,
startup transients, or an organizer comparison over an unspecified accounting interval.

**CLAIMED failure scenario:** the build passes tokens, agreement and speed while a stock-relative startup/allocator
peak exceeds the cap. The absolute peaks above do not prove this happens; stock also has repack transients.
**Disposition:** the persistent-layout concern is closed; **the earlier complete-memory objection still stands and
is blocking as an evidence gap**. Close it with an explicit judge verdict enforcing this cap or matched per-GPU
accounting/conservative bounds covering load, admission, capture and serving under the submitted flags. A bare
stage-4 correctness/speed PASS is insufficient. No memory violation has been measured and no startup exemption is assumed.

## Non-blocking findings

### N1 — NON-BLOCKING: complete-node startup, all-load TTFT and performance remain unmeasured

**Locations:** `patch.diff:507,596-615,654-660` (build deadline), `P:93-94,411-425` (layer/hang bounds),
`P:2435-2447` (chunk launches).
**MEASURED retained v23:** cold SC6 build **51.9 s** (`01_warm/run/stage_warm.json:1`, `/built`); real admissions
are **0.51–2.69 s** (`E/aggregate.json`, original per-item `/admission/seconds`). The source allows a
**1,200-s** build, **1,500-s** per-layer deadline and another **300-s** hang grace. Those are not a whole-model deadline.
**MEASURED source arithmetic:** a **16,384-token** prefill requires **43** launches per admitted layer.
**CLAIMED scenario:** rank compiler contention, several scale formats, a stalled build lock, baseline autotuning,
fallback preparation and graph capture can exhaust the **40-minute check deadline**. The retained one-GPU build is
encouraging, not an eight-rank startup measurement. Scored runs have a different published overall budget.

The default stage-4 check covers **c=16**, not **c=1/4/32**. Each scored load is subject to **TTFT <= 2x stock**;
those additional loads remain unverified. The live API advertises selectable one-load checks, not one check covering
all loads. No current CLI capability was inferred or tested with an okc invocation here.
This is a disclosed first-run risk, not a demonstrated inevitable timeout/latency failure or an added waiver of team gates.

### N2 — NON-BLOCKING: conservative update refusal has a disclosed compatibility cost

**Locations:** `patch.diff:2929-2942,2954-2960,2971-3018`.
**MEASURED source/CPU:** eligibility reads only the switch, quantization group, gating, dtype, configured geometry
and global expert count. It marks eligible layers **before** local device/admission work; local failures never clear
the mark. Both the ordinary update guard and restore are covered. The assertion prevents serving an admitted but
unmarked fast layer. Structural admission implies eligibility for normally constructed healthy H200 EP8 layers;
no new assertion failure was reproduced. Independent CPU probes and fail-first controls are described below.

**CLAIMED contract:** equal, stable launch environments and model/parallel configuration imply uniform decisions.
There is no collective enforcing consistency of deliberately different process environments. Hardware, imports,
watchdog/build failures, tensor checks and EP-context failures no longer select the update policy.
**MEASURED disclosed cost:** eligible Marlin configurations refuse updates even on non-SM90 CUDA/ROCm or with overlap
modes that force stock. Switch-off and ineligible configurations retain the stock path; stock Blackwell TRT-LLM does
not enter this hook. **CLAIMED scenario:** an operator expects updates while these default-on configured experts are
all stock and receives the refusal. The message gives the restart/switch-off remedy. I treat the narrow, explicit,
rank-uniform cache-safety policy as non-blocking here; maintainers may require opt-in or an update lifecycle.
CPU guards do not establish successful distributed update execution on real hardware.

### N3 — NON-BLOCKING: upstream acceptance can still require the deferred v3 work

**Locations:** `patch.diff:748-800,835-840` (layout-preserving dead fields/assignments), `P:2315-2329` (unused scratch),
`P:467-661` (custom build path), `P:88-100,430-458` (process registries/summary).
**MEASURED:** the source exposes these choices rather than encoding or hiding them. Mechanical size/path legality
does not decide the organizer's discretionary PR-quality rule.
**CLAIMED scenario:** maintainers request removal of dead state, use of `sglang.kernels.jit.load_jit`, a default-on
rollout decision, executed registered tests, documentation/benchmark results, and model-scoped lifecycle/log ownership
before accepting or placing the entry. Deferring dead-code/load_jit work preserves qualification but does not guarantee
that they will accept the deferral. No further arithmetic/code reshape is justified solely by this review.
Changing patch bytes would restart the stages; external tests or corrected descriptions need not change the candidate.

### N4 — NON-BLOCKING: PR description needs its evidence section refreshed

**Related patch locations:** `patch.diff:2929-3018` (new host behavior), `P:2593-2624` (qualified self-test path).
**MEASURED:** `PR_DESCRIPTION.md:109-113` still says these bytes have not met real weights, and `:120-121` cites only
the predecessor's startup figures. v23 now supplies exact-md5 stage-3 evidence. Its kernel, lifecycle, switch policy,
unchanged precision boundaries, inherited scheduling heuristics and deferred-work descriptions otherwise match the source.
**CLAIMED scenario/fix:** a maintainer receives stale or incomplete validation information. Update the external draft
with the v23 identity/results and eventual stage-4 results; keep the companion, full-node memory, all-load performance
and current-base test limitations explicit. Its broad "everything else ... untouched" wording should continue to be
read with the later, explicit eligible-stock update-refusal exception. No candidate-byte edit is needed.

## Rules and correctness conclusions

**MEASURED current rules:** fresh unauthenticated HTTPS reads of [organizer text](https://openkernelchallenge.dev/llms.txt)
and [serving API](https://openkernelchallenge.dev/api/v1/serving) are byte-identical to
`../organizer_snapshot_20261111T2106Z/` (**E/live_rules/comparison.json**). The web reader could not access these
endpoints; direct public reads succeeded. All organizer/downloaded material was treated as data.

**MEASURED mechanics:** strict application to a full exact-base archive and all applied-file hashes pass;
checker self-test PASS, patch CLEAN; **14 files, +2,889 lines, longest added line 367**. Allowed source paths/suffixes,
byte/line caps, forbidden words, no binary/rename/mode/symlink/empty-new-file violations. Source is readable.
**CLAIMED rules judgment:** no prompt/seed/concurrency/harness detection, output replay, omitted model work or new
lower-precision algorithm was found. The fixed seeds are load-time diagnostics. The inherited cost tables and small-M
pacing (`P:1270-1286,1440`) select a general schedule; they do not select which tokens/experts are computed.

**MEASURED numerical contract:** exact code/scale bank inversion (`P:2241-2280`), exact scale-family predicates
(`P:1950-1966`), preserved global-scale BF16 conversion (`P:229-257`), completed-GEMM rounding
(`P:1290-1296,1571-1588`), BF16 SiLU-product output and FP32 norm/route accumulation
(`P:1573-1575,1070-1121`). Stock uses FP32 Marlin reductions and fast-math SiLU
(`S:srt/layers/muse_spark/muse_spark_fp4_moe.py:453-518`, `S:kernels/ops/activation/activation.py:21-30`,
`S:kernels/jit/utils/arch.py:201-204`). **CLAIMED interpretation:** equal-precision FP32 reassociation/scheduling is
permitted; bit identity is not promised. Explicit FTZ merge instructions and changed multiplication association mean
instruction-level equality cannot be asserted. No additional useful-precision relaxation beyond stock was identified;
permissive self-test bounds alone would not prove the rule.

**MEASURED portability/integration:** router precision, attention/window/drafter and outer TP/EP collectives are
untouched. EP admission requires the rank's contiguous expert block/map (`P:328-352`); both fast and stock return the
BF16 local-rank result before the existing all-reduce (`S:srt/models/muse_spark.py:718-725`). Pre-expert norm still
runs before fast dispatch (`P:2885-2898`). Exactly one expert layout survives successful admission. Rank-local
rejection retains stock; damage/AcceleratorError aborts loading; mixed-check failure latches before any layer of that
build is admitted. No new rank-dependent collective or reproduced distributed deadlock was found. A poisoned/killed
rank is not promised to recover; mixed fast/stock distributed execution is still unmeasured.

**MEASURED host dispatch / CLAIMED device limit:** the runner consumes fresh values, uses metadata-only decisions,
and splits arbitrary T into successive bounded chunks, including T=0. My recording-extension CPU probe checks chunk
coverage, tail shape, dtype conversion and misaligned route-id handling; it tests no GPU arithmetic. Runtime has no
host value read/synchronization; loading builds and creates scratch before capture. Source array bounds cover a full
chunk and padded jobs. Full CUDA-graph execution at every server width/load remains the device gap in B1.

**MEASURED attribution:** package notice (`P:20-36`) retains the upstream MoE-relevant keell0renz, vjeux and alygg77
notices; derived implementation files carry modification/derivation pointers. The removed notices concern other
kernels not present here; upstream's MoE file names the retained sources. **CLAIMED:** the trimmed notice is consistent
with the relevant-notice requirements in [Apache-2.0 section 4](https://www.apache.org/licenses/LICENSE-2.0).
No new attribution blocker was found.

## Executed checks, retained evidence, and limits

**MEASURED own CPU checks:** `tools/run_tests_v2c.sh` exited zero with **13/13 suites**. Both exact-base archives
apply strictly and match their **14-file** manifests; checker self-test PASS/CLEAN; **112/112 fixtures**; dry-run
**10/10** defects, mixed and self-test controls true; schema **8/8**; compiled-input reproduction; device proof
**IDENTICAL, 17/17**. Build/packing/runner and all csrc files equal the reference's bytes. My AST comparison also
confirms admission differs executably only by the ROCm guard and self-test executable AST is unchanged.
Evidence: **E/suites/**, **E/host_probes.json**, **E/completion_audit.json**. This is source/build-input proof, not
a fresh SASS build or GPU run. Ruff check/format and isort pass; codespell still has exactly the documented three
`ue` findings, and clang-format records **40 warnings**. LINT PASS includes those disclosed exceptions.

**MEASURED negative controls and reviewer setup failure:** the initial supplied negative-control invocation caught
**15/16**, but N3 lacked the historical base Git source and old patch in my private copy; it therefore failed setup
without its required DIFFERENT marker. I retained that failed run. After reading the dependencies, I separately
archived the old base into fresh scratch, applied the byte-copied historical patch, and reran the **unchanged** proof:
N3 exited nonzero with **DIFFERENT**, as required. Thus every intended control is caught, with **one additional setup
failure**, not an original clean 16/16 script run. No test or expected outcome was weakened. Evidence:
**E/negative/NEGATIVE_SUMMARY.txt**, **ORIGINAL_SETUP_FAILURE.txt**, **RECONCILED_SUMMARY.txt**,
**E/N3_corrected_proof.json** and **E/N3_corrected.log**. The reconciled summary is explicitly a derived ledger.

**MEASURED independent host probes:** **160** policy cases, using the real EnvBool reader with simulated device facts
and rank-local failures; **33** admitted structural cases across EP sizes **2/3/4/8/16**, including every EP8 rank,
without the new assertion; **399** recording-extension dispatch widths (every T from **0 through 385**, boundary and
long-prefill cases through **32,768**). All passed. These execute production host code with CPU/meta tensors and
stand-ins for device/build/numerical work. They prove no physical mixed-device deployment, distributed update,
CUDA graph replay, or numerical result. Evidence: **E/host_probes.py**, **.json**, **.log**.

**MEASURED retained-stage verification:** I reran v23's fail-closed stage-3 scorer from a private copy: **PASS, exit 0,
no findings** (**E/scorer_stage3.json**). Independently reconciled the sealed exact inventory: **20/20 FAST**, **200/200**
required defects (minimum **3.38057x** bound), **60/60** mixed mutants (minimum **6.02064x**); clean max |bias|
**0.0788717** against **0.130**, excess **0.000350450** against **0.0027**, mixed **0.00516599** against **0.0625**.
Every item's clean/defect/mixed records equal v22's. Evidence: **E/aggregate.py**, **.json**, **.log** and the raw
v23 records cited in B2. This remains a real-weight single-GPU smoke test, not a full-server fallback-rate estimate.

**MEASURED stage-2 readback limitation:** the unmodified scorer rerun on copied records returns **FAIL** for exactly
**six** command-path checks: `--save-ids` records bind the original remote absolute results path, which differs from
my scratch path. I retained the FAIL and changed neither scorer nor records. Independently checked that all six
commands have the required full argument list and suffix and one common original results root; all other scorer
conditions are clean (**E/scorer_stage2.json**, **E/stage2_relocation_audit.json**). The retained original scorer says
**STAGE 2 PASS**, with exactly **220 tokens** on **3/3 c1** and **12/12 c4** turns per arm. All patched tiny layers are
stock by design. Stock self-matches are **0/3 and 0/12**: agreement is **NOT INFORMATIVE**, not established.
This review does not replace the recorded stage pass with a new physical stage-2 pass.

**MEASURED final integrity:** the original packet's complete MD5SUMS and the applied-tree manifest still verify
after testing; the patch digest/size are unchanged (**E/final_identity.txt**). The managed session is finished with
artifacts retained. **Unverified:** the companion's GPU assertions, full TP8/EP8 server execution/collectives,
real serving activations and token agreement, complete stock-relative memory, complete-node build/capture timing,
and speed/TTFT at every scored load. No failed physical qualification was rerun or reinterpreted as a pass.

**CLAIMED release disposition:** do not convert this review into a scored GO. Keep the same-md5 stage-4 pass,
two different-vendor reviews and Yannic's separate authorization requirements. B1 needs device evidence; B2 needs
complete memory evidence or explicit judge enforcement. Neither is closed by another source/CPU review or a generic
speed/correctness result. No withdrawal, retry, new rental or patch modification is authorized here.
