# XP2 independent scoped review — Sol

Reviewed 2026-10-31 UTC. Scope: `xp2_softmax_pair/`, its KB entry, the external P4 consumer, and the relevant local queue/parser source. Read root TASK.md/AGENTS.md and attention_decode TASK.md/AGENTS.md. No GPU access, real compiler, SSH, VM/queue/okc operation, git operation, implementation, or base/candidate edit. Only this review and isolated CPU scratch were written.

## Two verdicts

1. **BOUNDED FIRST WARM NUMERICAL HARDWARE ATTEMPT: RUN-READY at the pins below, using the warm-only scope/command below.** This clears one build of MINB=2 and one bounded `--mode warm` process, including its throwaway graph checks. It does **not** clear `xp2_job.sh`, measurement blocks, profiler jobs, or scientific conclusions. I found no source indexing, shared-memory ownership, state-chain, or graph-route defect that requires holding this first attempt. A warm failure is diagnostic INVALID and must stop; in particular, the claimed mathematical error bound is unsound, so a numerical rejection need not mean the kernel is incorrect. No hardware behavior has been verified by this review.
2. **FULL CONTROLLED TIMING / SCIENTIFIC CLAIM: NOT READY.** The current job can return success after its required nsys pass fails; headline eligibility and NEUTRAL semantics violate the intended claim boundary; the advertised worst-case numerical bound has a concrete counterexample; finite/count validation and release closure need repair. These findings do not justify delaying the bounded warm attempt.

This is a consumer-only causal diagnostic. Full serving/J2 release qualification, official attention/decode correctness, QK integration, all serving buckets, and candidate/board qualification are outside both verdicts.

## Exact reviewed pins

`MD5SUMS` itself: **110536fd76d8436d509c7445d4f0d83a**. All eleven entries passed `md5sum -c MD5SUMS` from the package directory before review. The requested prereg pin matches exactly.

```text
114f0a2eaa7874d0d70dfe9f318f8b8d  XP2_PREREG.md
94fb9fdd92633249f11eaa8b138835c6  xp2_analyze.py
ac2f0355f16f4b6354e161ec4c70f456  xp2_build.py
0d2185ef73c8af6fd34c3b67f71f7b45  xp2_nsys_report.py
b47e656ef61bfe2a37b50ab68f993daa  xp2_ref.py
d50531a52fee49187fd0cd7b0741dd3d  xp2_run.py
65303db3b6fe3949f1401c9a1394ce3b  xp2_util.py
93cf60b50774d9d3a6353ef075053b67  xp2_kernels.cu
f066fd3d4df04900cd69aed5abd703ab  xp2_job.sh
8dc95872e4516a47def998d87e8b8e14  preflight_local.sh
252b4cfa8d1c04f33915322cc080315a  test_xp2_local.py
```

Additional inspected files: KB **b94ef532dc362a533142d8310d3541c4**; external `dev/research/timing_table/tools/p4_validity.py` **d6ec8217f18e1d4a36edb2b3df0031a1**. P4 is not part of the package's seal (finding F7). The manifest is not self-authenticating: the root invocation must assert its exact hash, as below.

## Findings, severity and cheapest fixes

### F1 — P1, timing blocker: a failed/missing mandatory profiler pass still permits PAIR_GAIN and exit 0

- **Locations:** `xp2_job.sh:44-56`; `xp2_analyze.py:54-169,174-175`; prereg `:69-71`.
- The shell saves `NS`, prints it after analysis, and exits only with `RA`. The analyzer never requires `nsys_kernels.json`, its sequence PASS, all expected cells, or the profiled process's loaded-so hash. Merely writing INVALID into the profiler report does not invalidate the main verdict.
- **CPU boundary proof:** the exact copied job shell, with CPU stubs replacing all device/compiler/profiler commands, received profiler rc=9, then the real analyzer printed PAIR_GAIN, and the job returned **0**. Separately, both a missing nsys result and an explicit `sequence_check: FAIL` result yielded PAIR_GAIN with no invalid reasons. Logs: `/tmp/xp2_review_sol.ZPOoyl/job_failure_proof.log`, `boundary_proofs.log`.
- **Cheapest fix:** require successful profile/stats/report stages and complete expected coverage before analysis; require sequence PASS and the same loaded-so identity in analysis; normalize failure to INVALID/3. Keep the separate profiler out of clean timing. This is timing-only.

### F2 — P1 for mathematical/scientific claims, not a warm safety blocker: the error bound is not a worst-case bound

- **Locations:** `xp2_ref.py:42-48`; prereg `:35-46`; kernel `:149-154,263`.
- BF16 has seven explicit fraction bits: RN unit roundoff is **2^-8**, not the **2^-9** assigned to each of P rounding and final output rounding. Adding first-order terms also needs appropriate denominator/compound-error treatment; the assumed tensor-core accumulation budget is not proved here.
- **Actual lane-model counterexample, no hardware approximation needed:** K=128; all V=1.5 (exact BF16); all logits `float32(log(float32(0.5019532)))`, except key 0 of slot 0 at logit 0, for every query. Exact output and cond are 1.5. Both G1 and G2 produce **1.5078125**. Error/cond = **0.00520833**, above `tau(128)=0.0039539337`; `check_against_ref` rejects all 512 elements, max error/bound **1.31725358**. See `boundary_proofs.py` and log.
- The shipped cases have useful teeth, but passing them cannot validate the derivation. On the **actual warm seeds**, the CPU maximum is **0.99896883** of the threshold (NB1 G1 random/B), so an additional hardware rounding step could also cause a false rejection. Do not change the threshold after seeing hardware data to recover that run.
- **Cheapest fix for a later scientific version:** correct/derive the bound, add the midpoint adversary, and reseal before data; alternatively explicitly describe the present threshold as a fixed diagnostic acceptance screen, with no universal guarantee. The present warm-only attempt may retain it and stop honestly on failure.

### F3 — P1, scientific blocker: “no resolved gain/loss” is classified as equivalence and used to close the mapping

- **Locations:** `xp2_analyze.py:138-167`; prereg `:74-79`; KB `:34` (REVISIT/NEUTRAL consequence).
- NEUTRAL means any CI that does not clear either directional threshold, regardless of its width. Thus NEUTRAL does not establish an effect smaller than 2%.
- **CPU proof:** balanced paired ratios alternating 0.8/1.2 in both blocks, with exact A/A=1, give a 95% CI **[0.8,1.2]** in every cell and **PAIR_NEUTRAL**. The KB's proposed “worth <2%” closure would be unsupported.
- **Cheapest fix:** reserve equivalence language for intervals wholly inside the band; otherwise use an unresolved/inconclusive label, or retain the old label but remove the equivalence/closure claims. The fixed-seed per-round bootstrap is a within-block uncertainty estimate; two process blocks on one GPU do not prove cross-run/node generality. No re-roll or post-data rule change.

### F4 — P1, scientific blocker: headline cells are not explicitly restricted to NB1/2, and zero eligible cells becomes NEUTRAL

- **Locations:** `xp2_analyze.py:97-107,155-167`; `test_xp2_local.py:102-104`; prereg `:63-64,75-76`; `xp2_run.py:36-40,78-91`.
- The analyzer selects every NB with an empty reasons list, rather than the fixed `(1,2)` set. The SASS gate can mark a changed compiler's NB4/8 “isolated.” Conversely, losing isolation for both NB1 and NB2 does not invalidate the intended four-cell experiment.
- **CPU proof:** leave NB1/2 neutral, mark NB4 isolated, and give only NB4 a 10% gain: verdict **PAIR_GAIN**, `gain_cells=['NB4/short','NB4/long']`. Mark every NB confounded: **PAIR_NEUTRAL**, no eligible cells. The latter incorrect behavior is explicitly asserted by a current unit test.
- **Cheapest fix:** fixed headline NB1/2 filter and mandatory four-cell eligibility; missing isolation is INVALID/incomplete, not neutral. NB4/8 remain informational even if their counters happen to match. Equal opcode counts alone also do not prove absence of spill/rematerialization differences.

### F5 — P2, timing blocker under the advertised validation contract: positive infinity and wrong sample counts are accepted

- **Locations:** `xp2_analyze.py:115-122`; prereg `:68,71`; `test_xp2_local.py:65-67`.
- `x > 0 and x == x` rejects NaN but accepts +inf. The analyzer requires only equal lengths >=20, not the preregistered 200 rounds, nor the exact four-arm key set. It checks only nonempty/error-free numerical rows, not expected case coverage.
- **CPU proof:** inserting +inf into one raw sample of a 60-round fixture preserves **PAIR_GAIN**, invalid reasons empty. The ordinary 60-round fixture is also accepted. Producer code currently emits 200 on success, which reduces accidental exposure but does not satisfy the stated consumer gate.
- **Cheapest fix:** finite positive values, exact arm/cell/sample coverage, expected numerical/graph case coverage, and consistent declared counts before statistics. Return INVALID/3 for malformed/incomplete receipts. No extra GPU work needed.

### F6 — P2, completion/budget blocker for the full chain: 20-minute claim and 25-minute completion assurance are false

- **Locations:** prereg `:90-93`; `xp2_job.sh:20-21,27-53`.
- Declared child caps sum to **2,640 s = 44 min**: build 600 + warm 480 + static 120 + two timing blocks 960 + profiler/stats/report 480. Hardware receipts, P4 analysis and final analysis add uncapped work. The job has no internal 20-minute total deadline.
- The queue's 25-minute timeout is a real **outer truncation bound**, not evidence that every declared stage can finish. Local source `h200/remote_dev.sh:488` invokes GNU timeout with TERM and a 10 s kill grace; timed-out work must be reported incomplete/INVALID, not interpreted scientifically.
- **Cheapest fix:** either shorten/rebudget the chain under an explicit total cap, or have the root obtain the actual required budget and issue a newly sealed prereg. This does not block warm-only: one 300 s build + one 480 s warm, separately bounded, fits the proposed 15-minute outer limit. No second natural-register build is needed to execute the first warm.

### F7 — P2, timing release closure: external P4 is unpinned and not tied to the clean timing interval

- **Locations:** `MD5SUMS:1-11`; prereg `:70,100`; `xp2_job.sh:38-42`; `xp2_run.py:401-420`; external `p4_validity.py:36-58`.
- The job executes the external P4 script without a hash assertion. The inspected current hash is given above; another agent can change it without invalidating the package seal.
- The logger surrounds the whole process, including module/static setup, eager numerical chains, graph validation and overhead calibration. P4 discards timestamps and has no clean-loop start/end input. Its >=10 busy samples may therefore come from outside the actual clean timing interval. A fabricated 12-sample pre-timing log is VALID even though it says nothing about a later timing window. The current whole-process log is useful, but its coverage cannot be reconstructed from the raw timing file, which has no timing-window markers.
- An INVALID/INSUFFICIENT P4 status is eventually rejected by the analyzer, but the shell ignores the pipeline failure and continues the next timing/profile work (`set -uo pipefail`, no checked status at line 42). This is not the advertised immediate fail-stop.
- **Cheapest fix:** seal/check the external dependency; write clean-region boundaries and validate coverage in that interval; record/gate the root's supported clock-lock readback; stop before subsequent stages when P4 is non-VALID. Use each block's clock for its own floors (analysis currently uses the last VALID block's value for both). No P4 certificate is required for the unscored warm-only numerical attempt.

### F8 — P2, timing interpretation: the “empty graph” contains a real kernel

- **Locations:** `xp2_util.py:125-133`; `xp2_run.py:305-306,325-335`; prereg `:69`.
- The overhead graph executes `_tmp.add_(1)`. Its event time includes a scalar-add kernel, not just fixed replay cost. Subtracting that quantity from both arms shifts absolute time and amplifies a ratio; the measured before/after overheads are recorded but drift is not gated. This is common code copied into XP2, not an XP2 arithmetic/indexing bug.
- **Cheapest fix:** accurately name/calibrate the control, retain gross samples, and demonstrate that the directional result survives the overhead choice/drift. If claiming actual empty-graph cost, measure that quantity. First warm can run unchanged: its timings are discarded.

## What was verified, and the remaining limits

**Kernel/source-to-model review:**

- Source score layout `srow=(wg*8*NB+nb*8+g)*72+2t`, with keys `16kb+2t+{0,1}` and `16kb+8+2t+{0,1}`, covers each query's 64 keys once (`xp2_kernels.cu:80-86,119-129`). CPU enumeration independently checked coverage for all four NB values.
- Shared slots are disjoint: score ring starts at zero; V starts at `2*S_SLOT`. Total dynamic shared bytes are **23,040** for NB1 and **55,296** for NB2/4/8. Score float2 addresses are 8-byte aligned; V row stride 144 B keeps every ldmatrix row address 16-byte aligned and in bounds. One block barrier follows all staging; shared contents stay immutable during the consumer (`:281-298`). No async copies/mbarrier/split-K atomics are introduced here.
- `ldmatrix.x4.trans` supplies stored V blocks at `(key,d)` offsets `(0,0),(0,8),(8,0),(8,8)`, producing A register order `row=g+8*(r&1), key=2t+j+8*(r>>1)` for V-transpose. B owns query `g`, keys `2t+j` / `2t+j+8`. C owns `(d,q)=(g+8*(i>>1),2t+(i&1))`. The source and model agree on this swap-AB mapping (`:61-68,171-180`; ref `:159-242`). This is source/model reasoning, not execution of ldmatrix on hardware.
- Max/l are held by four-lane query quads; alpha routing sources `8*t` / `8*t+4` correctly address queries `2*t` / `2*t+1` in C. Quad l reduction and epilogue use the same routing. Independent enumeration finds exactly one writer for every `(q,d)` output (`:159-167,249-270`).
- G1 consumes both slots sequentially; G2 uses their joint max and both PV contributions; an odd trailing tile consumes slot 0 once. State layout is `NB*18` FP32 words per thread (m,l,16 accumulator values); eager chains ping-pong distinct global states, and finalize reduces a copy of l, so stored partial l remains valid. Reps reset except an optional first-rep input state (`:98-116,234-246,301-310`; runner `:240-246`). Within-tile partial-key masking is absent by design; these “tails” are odd whole tiles, not real attention key masks.
- P is RN BF16, l remains unrounded FP32 p, PV accumulates into FP32, and completed output is BF16 after division. Build flags contain no fast-math/prec-div override. G1/G2 differ in P rounding scale and accumulation order; they are not bit-equivalent and cannot claim unchanged SGLang summation bits. Prereg `:88` should say this explicitly; `:45-46` already acknowledges it correctly.
- The CPU model uses exact exp2 rather than hardware ex2.approx.ftz, FP64 dot + one FP32 cast per modeled MMA rather than actual tensor-core accumulation, and separate FP32 multiply/add for l (`ref:310,330`) where CUDA uses `fmaf` (`kernel:194,215`). Thus it is a useful indexing/algorithm model, not a hardware-bit oracle or a numerical proof.

**Driver/control review:**

- Loaded MINB, 16 arm identities, occupancy/resources, kernel-written `(NB,G,TAG)` stamps, all-CTA/equal-group-warp consistency and actual output BF16/finite checks are present. The deterministic cross-CTA identity gate is appropriate here: there are no atomics. G1 versus G2 is compared by a bound, not bit identity.
- Buffer allocation occurs during eager use before graph capture; ctypes launch passes the current PyTorch stream, static shapes/pointers and seven tensor pointers with the correct ABI. The eagerly loaded entry point, its error check and the captured route are exercised by warm. `nvcc --shared` has no explicit shared-cudart selection; the local preflight builds cubins only. Static-cudart/runtime interoperability and successful real graph capture remain hardware warm gates, not CPU-established facts. This is a reason to run the bounded warm, not to demand a full timing release first.
- SASS is dumped from the same path passed to CDLL, MINB is checked from the loaded library, and warm/measure SO hashes are compared. Current isolation checks are counter/resource checks, not an instruction-identity proof. A same-count operand mutation passes `sass_gate`; A/A “byte-identical” is also literally too strong because TAG changes the metadata immediate. Normalize and compare compute bodies if asserting machine-code identity. Likewise, whole-kernel histogram delta is STATIC; it is not automatically the pair-loop dynamic instruction delta merely because tail/init/epilogue source text matches. Avoid assigning causal issue-time to it without checking the actual loop bodies.
- The checksum is a per-thread **sum** of BF16 bit patterns, not proof that every repetition produced the same elements. `[0x3fc0,0x3fc0]` and `[0x3fc1,0x3fbf]` have the same sum. Treat it as an extra diagnostic, alongside the eager-chain checks and final graph output, not an exhaustive replay/race proof.
- There are two fresh timing processes. CPU enumeration verified that, in each 200-round block, every arm occupies every order position **50 times**, and G1 precedes G2 **100 times** and follows it **100 times**. Separate symbols/graphs/output buffers exist for A/A. The fixed ring data is an intentional synthetic workload, not fresh real serving requests; the 256 short repetitions reset state but reuse the same input ring.
- The separate profiler source schedules all **16 arms × 2 shapes × 6 reps = 192** launches, in alternating forward/reverse order. It covers both headline arms for every headline cell. The trace checker matches kernel order to the generated schedule. It does not independently require the expected full schedule, validate finite trace durations/stream identities, or prove that the preceding non-pair kernel is the entire flush. The lane SVG displays only NB1/long and places arms on artificial lanes although the capture uses one stream. Label that as a per-arm summary, or render the actual stream timeline before claiming the standing lane-diagram deliverable. Missing/failed profiler evidence is handled incorrectly as F1 describes.
- The cold flush really reads a 256 MiB tensor before each event-timed graph replay; it lies outside the measured events. Clean passes are unprofiled. Nsys durations are kept apart from verdict timing. Absolute issue/MUFU/tensor floors are analytic CLAIMED quantities, not measured stall causes. Keep that distinction in reports.
- Fresh-dir refusal and per-step timeout/fail paths exist. Under a queue outer timeout, treat missing final files as incomplete, and confirm the job's children/logger have terminated before subsequent box work. The existing cleanup TERM-signals the active timeout and logger, but does not wait/escalate itself; the outer queue kill grace supplies the hard stop. None of this is serving/J2 qualification.

## CPU evidence and reproduction

Scratch: `/tmp/xp2_review_sol.ZPOoyl/` (disposable, outside checkout). Exact package copy was used so Python caches and synthetic receipts never landed in shared source. All CPU jobs completed, exit 0. No preflight shell was run because it invokes a real compiler.

- **MEASURED CPU:** all **16 existing tests** pass. FP64 identity worst error/cond **2.75e-15**; model 96 cases max error/bound **0.943**; **1,452/153,600** BF16 outputs differ across groupings (**0.95%**), max difference/cond **0.00573**; all six injected bugs caught. These reproduce the stated tests, not the validity of the bound.
- **MEASURED CPU, additional:** 96 eager-chain cases plus 8 short-graph cases at the driver's actual seeds pass the present threshold; maximum **0.99896883**. Four long-graph models (NB1/2 × G1/G2) pass with ratios **0.167/0.167/0.180/0.180**. NB4/8 on the same Q64 inputs partition the same independent query arithmetic; they were not separately run for the long model. Actual `tau(65536)` is **0.0205231**, not the prereg's rounded 0.0195 (`:44`).
- **MEASURED CPU:** boundary mutations and exact-shell failure plumbing produced the F1–F5 results above. Their scripts and logs remain in scratch, with all device/compiler commands explicitly stubbed.

Re-run CPU-only evidence with the repository's existing interpreter:

```bash
.venv-judge/bin/python -I -B -m unittest discover \
  -s /tmp/xp2_review_sol.ZPOoyl/package -p 'test_xp2_*.py' -v
.venv-judge/bin/python -I -B /tmp/xp2_review_sol.ZPOoyl/check_live_seed.py
.venv-judge/bin/python -I -B /tmp/xp2_review_sol.ZPOoyl/long_graph.py
# boundary_proofs.py creates named fresh scratch fixtures; use a fresh scratch copy to repeat it.
```

## Cleared root scope and exact warm-only command

The stale builder example names `okc-h200`; the root uses **`--host okc-h200p`**. The payload does not hardcode a host, so this documentation/queue-line correction is **not a package blocker**. Root retains its existing box price/start/clock/ownership gates; this review neither starts a VM nor grants extra spend or attempts.

The following is a concrete **warm-only** scope. It deliberately never calls the full job shell, MINB=1 build, `measure`, `nsys`, P4, or analyzer. One build (300 s) plus one warm process (480 s), each with 10 s kill grace, and a 15-minute outer deadline; no retry. `warm_timing.json` is throwaway, unqualified timing. Fresh result path refusal prevents reuse. Reassert the exact manifest and prereg hashes both before queueing and inside the eventual payload; preserve all logs on failure.

```bash
X=dev/research/h200_explore_2026-10-31/xp2_softmax_pair
(cd "$X" && test "$(md5sum MD5SUMS | cut -d ' ' -f1)" = 110536fd76d8436d509c7445d4f0d83a \
  && test "$(md5sum XP2_PREREG.md | cut -d ' ' -f1)" = 114f0a2eaa7874d0d70dfe9f318f8b8d \
  && md5sum MD5SUMS XP2_PREREG.md && md5sum -c MD5SUMS) || exit 3

bash h200/remote_dev.sh queue --host okc-h200p \
  --label xp2-warm-only --timeout 15m -- \
  env OUT=h200/results/xp2_warm_review114f0a2e_attempt1 bash -c '
set -uo pipefail
X=dev/research/h200_explore_2026-10-31/xp2_softmax_pair
fail() { echo "XP2_WARM INVALID $*"; exit 3; }
test ! -e "$OUT" || fail "results path already exists"
mkdir -p "$OUT" || fail "mkdir"
test "$(md5sum "$X/MD5SUMS" | cut -d " " -f1)" = 110536fd76d8436d509c7445d4f0d83a || fail "manifest pin"
test "$(md5sum "$X/XP2_PREREG.md" | cut -d " " -f1)" = 114f0a2eaa7874d0d70dfe9f318f8b8d || fail "prereg pin"
(cd "$X" && md5sum -c MD5SUMS) || fail "package pins"
cp "$X/MD5SUMS" "$OUT/MD5SUMS.pinned" || fail "pin receipt"
md5sum "$X/MD5SUMS" "$X/XP2_PREREG.md"
timeout -k 10 300 python3 "$X/xp2_build.py" "$OUT" 2 > "$OUT/build2.log" 2>&1 || fail "build2; see log"
timeout -k 10 480 python3 "$X/xp2_run.py" --mode warm \
  --so "$OUT/xp2_minb2.so" --out "$OUT" > "$OUT/warm.log" 2>&1 || fail "warm; see log"
test "$(md5sum "$X/MD5SUMS" | cut -d " " -f1)" = 110536fd76d8436d509c7445d4f0d83a || fail "post-warm manifest pin"
(cd "$X" && md5sum -c --quiet MD5SUMS) || fail "post-warm pins"
echo "XP2_WARM PASS numerical-screen-only; no timing or scientific verdict"
'
```

This command is provided for root execution, **not executed by this reviewer**. Warm PASS means the fixed screens and real captured launch route ran on that hardware. It does not repair F2 or qualify PAIR_GAIN/LOSS/NEUTRAL. Any package repair must get a new seal and review; do not alter the reviewed bytes in place and then reuse this clearance.

## Final integrity check

All eleven package MD5 entries and the manifest, KB and external P4 hashes were rechecked after CPU work and review drafting; unchanged. No shared package/KB/base/candidate file was edited. Final check evidence is recorded below before handback.

Final check at **2026-10-31T14:10:09Z UTC**: eleven manifest entries OK; manifest `110536fd76d8436d509c7445d4f0d83a`, prereg `114f0a2eaa7874d0d70dfe9f318f8b8d`, KB `b94ef532dc362a533142d8310d3541c4`, external P4 `d6ec8217f18e1d4a36edb2b3df0031a1` unchanged. Both supplied Bash blocks passed syntax-only `bash -n`; no queued command was executed.
