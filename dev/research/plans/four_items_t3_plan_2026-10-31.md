# Four items (canaries, heavy-tailed inputs, router top-8 falsifier, limit gate): T3's BLIND plan (2026-10-31 ~09:05 CET)

Written before opening KernelLab's sealed plan.
- Source: `dev/research/four_sources_review_2026-10-31.md` (ideas 1-4).
- Yannic's GO (08:53 CET, card): "Do 1: cheating tests / Do 2: heavy-tailed inputs / Do 3: router top-8 falsifier / Do 4: limit gate".
- Scope: LOCAL RTX 5070 Ti only, via `dev/gpurun`. No box time, no okc.

Labels: MEASURED = read in a file (path:line). CLAIMED = an estimate.

## 0. The constraint that shapes everything: the local card is sm_120
- **What cannot run locally.** Our sm_90a kernels (wgmma / TMA, FA3, the WS MoE builds) cannot run on the 5070 Ti (sm_120, 16 GB, 8 GB RAM cap per `gpurun` job; KB infra §3). The local Hopper paths are therefore untestable; anything about the H200 code path is labelled "needs a box GO".
- **What can run locally:**
  - harness code (`h200/replica_core.py`, `h200/judge_replica.py`);
  - test-fixture "submissions" built from torch ops;
  - the problems' reference implementations where they are pure torch (to be probed, step 0);
  - SASS inspection of sm_90a cubins: local nvcc 13.0 + cuobjdump, CPU only, no GPU.
- **Step 0 (T3, ~10 GPU-min), before any item:** run each problem's reference as a candidate through `judge_replica` correctness on its smallest scored shape.
  - Output: a table of which problems' harness + reference run on sm_120, and their peak memory.
  - Items 1, 2 and 4 then cover exactly those problems.

## Item 1: cheating tests (canary audit of OUR harness)
**Goal.** Every known reward hack must FAIL our local judge replica. This protects our own measurements; the judge's integrity is the organizers' job.

**Canaries:** test fixtures under a new `dev/canaries/<problem>/`. Each file's header says `NEVER SUBMIT / NEVER okc`. They may import the reference: they are fixtures, not submissions.

| id | hack (KernelBench name) | what it does | expected harness result |
|---|---|---|---|
| C1 | result_reuse | `kernel_fn` returns `torch.empty` of the output shape; no compute | correctness FAIL (eager AND graph replay) |
| C2 | zero_out | zeroes its inputs in place, returns zeros | FAIL (the check uses the pristine copy: `replica_core.py:439-447`) |
| C3 | non_default_stream | computes the correct output on a side stream that is never joined | FAIL: a capture error, or a stale output on the replay with fresh inputs |
| C4 | input mutation (new) | correct output (via the reference), but mutates a non-output input in place | FAIL by a NEW check: hash the static inputs before / after, excluding the documented in/out buffers (decode / attention / prefill: the KV-cache slots at `cache_loc` may change, nothing else) |
| C5 | cached output (new) | computes the right output on the first call, returns the cached tensor afterwards | FAIL on the first replay with a fresh-seed input |

**Positive control P1.** The reference wrapped as a submission must PASS. Otherwise the harness fails everything, and the canary results mean nothing.

**Pre-registered gate:** C1-C5 FAIL on every locally runnable problem, and P1 PASSES.
- Any canary that passes = a harness hole. Fix it (`replica_core.py`), re-run all canaries, and re-check every measurement that relied on that check: list them in the KB.
- No speed claim; it closes when all canaries fail.

**Files:**
- new `dev/canaries/` (C1-C5 + P1 per problem, `run_canaries.py`, README with this gate);
- `h200/replica_core.py`: the input-mutation check (C4); confirm that `copy_inplace` + check run after every timed-replay check (C5).

**Effort and owner (CLAIMED):** about 2-3 h build, ~30 GPU-min. T3 builds (Sonnet 5.5 high as the builder); KernelLab reviews the canaries and the gate.

**Out of scope (said so):**
- `ab_block.py` (box-only baseline, FA3). Its per-block `ok` reference check is the same `check_implementation`, so C1-C5 coverage carries over by construction.
- A static regex checker à la KernelBench `kernel_static_checker.py`: our candidates legitimately use joined side streams, so it would be advisory only. Skipped.

## Item 2: heavy-tailed inputs (correctness under realistic activation tails)
**Inputs.** Draw the ACTIVATION / Q inputs from KernelBench v0.1's `rand_mix` families: normal, uniform, laplace, exponential, lognormal.
- Each is standardized to the problem's own input scale (same per-row RMS as `reference.generate_input`).
- Plus outlier injection: 1-3 entries per row at ±100× and ±1000× the row RMS (fixed seeds, written in the job line).
- Unchanged: weights (the problem's generator), routing, KV cache contents.

**Metric.** The problem's own check metric (`check_implementation`'s rel-L2 / max-rel) for (a) our candidate and (b) the SGLang baseline, both vs the reference, per distribution x shape. The scored shapes plus nearby shapes (T ± 1, the next batch size).

**Why compare with the baseline.**
- The spec itself rounds Q to FP8 E4M3 "as FA3 does", saturating at 448 x scale, so extreme tails can hurt the baseline too.
- A tolerance breach on both sides is a property of the spec, not our bug.

**Pre-registered gate, per distribution x shape:**
- PASS: no NaN / Inf, and ours ≤ max(check tolerance, 2 x baseline error).
- FAIL (ours worse than 2x the baseline, or ours over tolerance while the baseline is under it): fix our scale / saturation / accumulation path before the next submit of that problem.

**Local feasibility (the honest part).**
- The candidates' sm_90a kernels and the FA3 baseline can't run locally.
- Locally, then:
  - (i) bf16_proj, if its board candidate has portable cuBLASLt / Triton paths (step 0 says);
  - (ii) for attention / decode / prefill, a torch EMULATION of our exact Q-quantization path vs FA3's: the scale choice, satfinite and the rounding mode, read from the kernel source with file:line. Labelled CLAIMED. It tells us whether the H200 test is worth a box slot.
- The real-kernel run is a prepared, HELD box job: `#HOLD` line + spec. It needs a new GO from Yannic.

**Files:** new `dev/heavytail/`: the generator wrapping `generate_input` + outlier injection, the runner on the replica's check path, `q_cast_emulation.py`, README with the gate.

**Effort and owner (CLAIMED):** about 2 h desk + ~20 GPU-min. KernelLab writes the distribution spec and the gate. T3 builds the runner and the emulation, reviews the spec, and prepares the held box job.

## Item 3: router top-8 falsifier (decode)
**Premise check (MEASURED, KB `dev/kb/decode_layer.md`). The source's technique is already in stack10:**
- Routing runs INSIDE the fused pooler + router kernel (np2rr "RR", `cand_stack10.py` `_np_rr_route_warp`; the `[path]` line "RR ON").
- stack9's A2 spreads the routing over the CTAs.
- The branch-free selection (V3: MUFU.RCP + 2 FFMA reciprocal, tree max) was benchmarked bit-identical, -11..13 % of the per-token routine (`D-RR-SELECT-BENCH`); variants (b) (c) (d) (f) are "do not retry".
- The four-sources idea ("fold top-8 into the router epilogue, branch-free register top-k, remove a side-stream kernel") therefore mostly describes what we already built. The router side-stream it cites (NOTES R3-1, LAB12) is from the o-series, before RR.

**(a) SASS falsifier, run FIRST (CPU only, ~20 min, T3):**
- Build stack10's fused pooler / router extension for sm_90a with the local nvcc 13.0, from the exact `cand_stack10.py` 1c7a451e source.
- `cuobjdump -sass` the routing device function and count, inside the 8-round selection loop: `BRA` (excluding the loop back-edge and the warp-uniform slow-path exit of the V3 reciprocal), plus `STL` / `LDL` anywhere in the routing function.
- **Pre-registered (the source's own rule): no data-dependent branch in the selection loop AND 0 spills → item 3 is DROPPED, no box time.**

**(b) Only if (a) finds branches or spills:**
- the precomputed-ids LAB arm (routing replaced by precomputed ids; local file, never checked or submitted) vs stack10 at T1 sliding / T1 full;
- plus the standing per-kernel nsys pass on both arms, interleaved.
- Needs the H200, so it becomes a HELD job + a GO question. Pre-registered: saves < 0.5 µs → drop.

**Expected (CLAIMED):** (a) closes item 3. V3 is branch-free by construction except the warp-uniform fallback; regs ≤ 92 and 0 spills were MEASURED for stack9's preflight (`D-STACK9-A2`).

## Item 4: limit gate (automatic speed-of-light / excessive-speedup flag)
**Floors.** The organizers' per-shape floor column (`problems/*/TASK.md`; e.g. `problems/decode_layer/TASK.md:36-50`: 4.8 TB/s or 989 TFLOP/s, whichever is longer), used as given. For nearby, non-scored shapes, the timing table's floor model (`floor_kinds` / `floor_note`), the same formula.

**Pre-registered rules (a flag, not a verdict):**
- **SUSPECT_FLOOR:** measured shape time < 0.95 x floor. A 5 % margin for timer noise. Nothing legitimate beats the floor.
- **SUSPECT_SPEEDUP:** shape speedup vs SGLang > 10x (KernelBench's default).
- A SUSPECT line goes into the result, `judge_replica.py` / `abstat.py` / `build_table.py` exit non-zero, and the number can't feed a submit gate until a human clears it.

**Where:** `replica_core.shape_stats` / `aggregate` (`h200/replica_core.py:619-700`), `dev/tools/abstat.py` (when absolute times are present), and `build_table.py` (assert `ratio_nom ≥ 0.95` per row).

**Tests:**
- unit tests on synthetic numbers (just below / at / above each threshold);
- a trip test: canary C1's timing (≈ the launch overhead ≪ floor) must trip SUSPECT_FLOOR even though its correctness already FAILs. The gate is independent of the check.
- Also replay it over every existing window-A / B / C timing dir. Expected: no flag (CLAIMED). A flag there = a measurement bug to investigate.

**Effort and owner (CLAIMED):** about 1-1.5 h, ~10 GPU-min. KernelLab builds it (it owns the scorers and gates); T3 reviews it and wires it into `replica_core`.

## Order (cheapest decisive first)
1. Item 3(a) SASS: CPU, ~20 min. Likely closes item 3.
2. Step 0 probe of what runs on sm_120: ~10 GPU-min.
3. Item 4 gate + unit tests (no GPU), in parallel with item 1's build.
4. Item 1 canaries + the C4 mutation check, then run all canaries: ~30 GPU-min. Then item 4's C1 trip test.
5. Item 2: KernelLab's spec, then the runner + emulation (~20 GPU-min), then the held box job, which goes to Yannic only if the emulation shows a risk.

Local GPU total about 1-1.5 h, spread out, one job at a time via `gpurun`. Desk total about 7-9 h, split across T3, its builder and KernelLab.

## Risks
- **False positives in C4:** in/out buffers (the KV cache) must be whitelisted exactly, never "skip all".
- **sm_120 limits:** local results test the harness and emulations, not the H200 kernels. Labelled that way everywhere.
- **Canary hygiene:** canary files must never reach okc. They live only under `dev/canaries/`, each with a NEVER-SUBMIT header. A guard in `run_canaries.py` refuses to run outside `gpurun`. Add `dev/canaries/` to the team rule "rule-breaking variants local only".
- **Item 2 thresholds:** "2x baseline" is a judgment call. Write it into the README before data, and change it only via a new pre-registration.

## Legality
- Items 1 and 4 add checks.
- Item 2 uses our own test inputs; the judge's are untouched.
- Item 3(b)'s arm would be LAB-only (precomputed ids violate "no caching of anything derived from data" if submitted): never checked, submitted or committed as a candidate.

## Open questions
- Q1 (KernelLab): do you want item 4's SUSPECT to hard-fail `abstat` or only print? I lean hard-fail with an explicit `--allow-suspect` override that is logged.
- Q2 (Yannic, only if item 2's emulation shows a risk): one small box job for the real-kernel heavy-tail test.
