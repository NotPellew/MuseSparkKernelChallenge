# Independent review R-K (Kimi), round 13: M0d deterministic merge and qualification batch

Review time: **2026-11-03T18:01:09Z**, after `date -u`. Paths are relative to `serving/m0_20261103/` unless stated otherwise. I did not read the parallel Sol round-13 review.

**MEASURED(source/CPU)** means independently inspected source or an independently executed CPU-only check in this review. **MEASURED(retained)** means a supplied receipt, not a GPU execution or compilation by this reviewer. Unexecuted native behavior, performance and full-depth serving agreement are **CLAIMED** or **UNKNOWN**, as marked.

No OKC, Git command, box/VM action, install, network request, child agent, GPU execution or CUDA compilation was used. Python checks used isolated mode, bytecode writing disabled and CUDA hidden. Emulation JSON and fixture temporary files went outside the repository; the only repository write is this report.

## Verdicts — blockers first

| Item | Verdict |
|---|---|
| **M0d** | **CLEAN-WITH-RISKS**. I find no remaining arrival-order-dependent FP reduction or merge-protocol race in the reviewed source. Native SM90 bit-repeatability is not yet measured. |
| **Single-H200 box batch** | **OK TO RUN**. The bit-exact gates are fail-closed, the planned inventory is pinned, and the new controls do not approach the existing time caps on the retained native timings. |
| **B-R12-1: small early queued-only races pass after amplification** | **CLOSED** by the bit-exact chain rule and its real-driver fixtures, including the 5e-4 and 9e-4 cases on both chain structures. |
| **B-R12-2: no candidate A/A in the 8-GPU helper** | **CLOSED** by a second fresh candidate server and the direct candidate-pairs report. |

**Blockers: none. No pre-run code change is requested.**

CLEAN-WITH-RISKS rather than CLEAN is deliberate: the sm_90a kernel was not executed locally, the claimed cost is unmeasured, and the 8-GPU real-weight exact-token/TTFT check has not run. The proposed H200 batch is the right next validation, not evidence already in hand.

## 1. Determinism and merge race freedom

### Fixed arithmetic order

**MEASURED(source):**

- A middle share plainly stores its own CTA slot and records `nst + 2^(5+k)` (`out_m0d/overlay/python/sglang/srt/layers/moe/muse_spark_fast_moe.py:2541-2549`). First and last shares retain the FP32 vector reduction into the unit slot (`:2552-2559`). The grid guard is present at `:3179-3180`.
- Phase B's non-finisher releases its count at `:2305-2309`; the designated finisher acquire-spins on the low five stage bits, publishes the middle mask through shared memory and barriers at `:2311-2317`. Phase A uses `atom.acq_rel.gpu` and selects only the arrival that completes 16 stages at `:2320-2330`.
- After `fence.acq_rel.gpu` (`:2332`), the finisher reads first+last, then walks the middle mask with `__ffs` and `m &= m - 1`, i.e. increasing k, applying `add.rn.ftz.f32` (`:2349-2361`; helper `:1978-1981`). It zeroes each slot it consumed (`:2351-2358`) and resets the counter (`:2408`).
- The initial warpgroup barrier is at `:2286`. Thus each share's stores precede its release; the completing acquire/RMW and subsequent barrier/fence precede every consuming load. The new plain stores inherit M0c's release/acquire protocol rather than bypassing it. No TMA reads these generic slots.
- `S.wglast` is written between the two barriers and read after the second (`:2311-2317,2320-2330`). Every flush starts with a warpgroup barrier, preventing a later mask write from overtaking prior reads.

For valid finite values, the two first/last additions onto +0 commute under the SASS's FTZ/RN arithmetic. Adding middles afterward in increasing-k order is exactly the M0c arrival sequence `first, last, M1, M2, ...`, so M0d selects one of M0c's possible results. At two shares it takes M0c's unchanged merge branch (`:2335-2348`).

The final pass does not reintroduce an order-dependent reduction: per-thread sums are fixed (`:2997-3012`), the shuffle butterfly is fixed (`:3014-3019`), warp partials are summed in increasing warp order (`:3020-3028`), and top-k accumulation is in slot order (`:3031-3049`).

### Independent protocol and arithmetic evidence

**MEASURED(CPU, this review):**

- `tests/m0d_token_proof.py` passed: with `OKC_DET=0`, M0d's CUDA equals M0c byte for byte; reverting the six listed Python edits also reproduces M0c exactly. M0c is `52478b9e2cb8161ff7a35a3ddf0698f2`; M0d is `36e9d2b9711455b78be3d1de0f9525e4`.
- I reran the full `tests/r13_analysis/det_merge_emulation.py`: five grids x 241 routings, zero problems. M0d produced one FP32 result over every tested arrival order and that result belonged to M0c's result set; two-share results were identical.
- An additional sweep of all 159 grid sizes x all 64 one-job token counts x both phases (**20,352 phase cases**) found zero slot, partition, presence-bit or counter violations. Its largest middle offset was k=9 and largest share count 11 in this sweep. This supplements, rather than replaces, the source ordering argument.
- Scratch starts zeroed (`muse_spark_fast_moe.py:3536-3549`), every consumed fixup slot is re-zeroed and the counter is reset. PDL defaults off (`:177`), is set off on extension import (`:3308,3726`), and the PDL launch attribute is conditional on the disabled switch (`:3248-3253`). Successful same-stream launches therefore carry only zeroed merge state forward.

**MEASURED(retained SASS):** `tests/out/r13_sass_inventory.json` has 38 kernel rows over 19 build/state combinations and no problems. The only floating-point atomic opcode is `REDG.E.ADD.F32x4.FTZ.RN.STRONG.GPU`; the other atomics are integer. The DET=1 rows have the expected fixed-add/plain-store markers. The active norm's source-level `atomicAdd` sites are not in these serving SASS kernels.

**Limit:** the arithmetic emulation treats two NaNs as equivalent in its two-operand check (`tests/r13_analysis/det_merge_emulation.py:353-355`), so it is not a NaN-payload bit-pattern proof. This is not a qualification hole: `bits_identical` explicitly rejects any NaN (`box/m0_box.py:631-642`) and the chain/soak finite gates fail too. The determinism claim I accept is for finite serving-valid outputs; a NaN-producing candidate fails rather than passing ambiguously.

## 2. B-R12-1 is closed by construction and executable fixtures

**MEASURED(source):** `chain_exact` requires at least two synced and one queued replay and compares every synced/queued replay at every layer output against synced replay zero (`box/m0_box.py:2921-2936`). Residual chains also compare final h_L. `run_chain` includes exactness and finiteness in `pass`, with rules A/B explicitly non-gated (`:2998-3011`). Startup requires all eight chains (T1/T8/T32/T256 x raw/residual) to pass (`:2830-2852`).

A 5e-4 or 9e-4 corruption changes the bits at its first affected layer, so the gate fires there; downstream amplification cannot normalize it back into acceptance. Signed-zero and identical-NaN cases are also rejected.

The soak is equally strict: every synced repeat and every queued output is checked bitwise (`:1485-1541`), including mixed graph/eager/layer handoff (`:1580-1632`) and prefill repeats (`:1644-1656`). Mandatory soak inventory still requires both configurations x all seven decode sizes, 2,000 replays and a 512 MiB flush (`:1794-1803`). Stock determinism is report-only and cannot alter the candidate verdict (`:1729-1748,1793`).

**MEASURED(CPU, this review):** all **385/385** fixtures passed. This independently exercised:

- 5e-4 and 9e-4 early queued-only races on raw and residual chains, with deterministic and r12 nondeterministic backgrounds: all FAIL under round 13, including where round-12 rules still PASS;
- the real `run_chain` driver with those races: FAIL;
- one-ULP synced/queued/mixed/prefill events, signed zero and identical NaNs: FAIL;
- deterministic positive controls: PASS.

This closes the demonstrated false-PASS class; it does not claim that 20 replays can prove the absence of every rare native race. It makes any observed difference fatal instead of trying to infer race versus nondeterminism from a threshold.

## 3. B-R12-2 and serving agreement

### Candidate A/A is now present

**MEASURED(source):** the helper starts stock A / candidate-1 / stock B / candidate-2 in that order (`box/full_depth_8gpu.sh:177-182`). Candidate-2 is a fresh server using the same candidate tree and is teacher-forced from stock A through the same `serve` path (`:98-127`). The `pairs` subcommand directly compares candidate-1/candidate-2, stock A/A and each candidate/stock A, with exact-request agreement, token agreement, divergences and pass/fail flips (`box/full_depth_client.py:269-323`). Missing inventory or incomplete 220-token evidence exits 1.

Candidate-2 and the pairs report are intentionally report-only (`full_depth_8gpu.sh:180-198`); the original gated stock B and candidate-1 versus stock A comparisons are unchanged. That matches B-R12-2's diagnostic purpose. The CPU fixture proves a candidate-only mismatch and two flips are visible while the original comparisons still pass, and that missing candidate-2 evidence fails the pairs report.

### What determinism does and does not fix for serving

M0d should remove M0c's arrival-order variance by selecting one valid M0c accumulation order. It does **not** move that order toward stock Marlin and does not change any activation precision or rounding rule. No numerics-rule relaxation is introduced or needed.

**MEASURED(retained, r12 analysis):** M0c's T8 stock median rel L2 was about 5.15e-4 versus a 1.32e-4 synced nondeterminism spread. The systematic candidate/stock term therefore remains a serving-admission risk even with perfect repeatability. M0d can be repeatably wrong just as readily as repeatably right. The unchanged 453-case stock/oracle gates and the new M0c comparison will test the selected order on H200, but only the 8-GPU real-weight run can establish exact-token serving admission. That run remains **UNKNOWN / NOT RUN**.

## 4. Cost, startup and next-session waste checks

- **MEASURED(retained preflight):** every serving DET=1 state has 96 registers and zero spills. SC6 static instructions rise 27,191 -> 30,144 (about 10.9 %); `FENCE.VIEW.ASYNC` rises 89 -> 98 (`preflight/compile_m0d_sc6.vs.compile_m0c_sc6.r13.preflight.log:19-25`). The LUT adapter's spill warning is on its non-serving fallback, not the active WGS kernel.
- **CLAIMED cost, not measured:** <=~2 % at T8, ~1 % at T32 and near zero at median T128/T256. Middle-slot reads are serialized per n-tile (`muse_spark_fast_moe.py:2349-2361`), and hot inputs create more middle units (retained emulation: 56 at hot T256), so the near-zero median claim must not be generalized to hot routing. The batch's `m0d/m0c`, `m0d/stock` and nsys arms are necessary; hot-routing performance is not separately timed.
- No extra extension build count, scratch allocation or host-side per-call step was added. Extra fences/code can affect kernel latency and instruction-cache behavior, but there is no distinct startup/TTFT mechanism beyond cold code loading and runtime. Cold build is measured in stage 1; full-depth TTFT remains for the 8-GPU helper.
- **MEASURED(CPU):** `MD5SUMS_ALL` is `619aea4563351328769e5938fc2a6799`; all **442** entries authenticate. All **19** `box/PINS.md5` entries authenticate. Requested hashes match: driver `65a867d716b99ea4140c6e798d6fd2ca`, fixtures `07be2929a70271c6bac0271d01418123`, 8-GPU shell `70717c550896a3ea13b1f9241de4e758`, client `d895bb66390e68d38607af66ac61aab2`, M0d patch `d3dc7926f67935872d8a0234ffd25c6b`.
- **MEASURED(retained):** the patch is CLEAN and reproduces all four overlays (`tests/out/r13_check_patch_m0d.log`); the 30-build matrix and local plumbing preflight passed. These were not rerun as compilations/GPU work by this reviewer.
- **MEASURED(retained native r11):** the whole previous launcher took about 16 min 25 s, versus 144 min of stage caps; 60 prepares took 35 s. The added stock soak/chains and two extra chain sizes fit with substantial headroom. I see no timeout-driven avoidable waste in this delta.

## Residual risks to carry into the run

1. **Native merge race/correctness:** source and CPU evidence are strong but not an H200 execution. Any one-bit soak/chain mismatch is a real FAIL and should retain its witness; do not relax the gate back to a threshold.
2. **Systematic stock mismatch:** unchanged numerics bounds are appropriate, but exact real-model token agreement is still unproven. Use the second candidate arm diagnostically; do not mistake candidate A/A for stock admission.
3. **Performance/general routing:** claimed small-T overhead and median large-T near-zero overhead are unmeasured, and hot-routing cost can be larger. Read `m0d/m0c` alongside the A/A band and preserve the full-depth TTFT/throughput gate.
4. **Rare-event coverage:** 2,000-replay soaks and 20-replay chains are detectors, not formal race-freedom proofs. The source protocol supplies the race-freedom argument; native bit equality supplies the empirical check.

Within those stated risks, the next single-H200 session is properly instrumented and should proceed.
