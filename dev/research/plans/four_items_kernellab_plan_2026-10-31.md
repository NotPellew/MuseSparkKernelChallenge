# Four items (KernelBench review): KernelLab plan, written blind (2026-10-31 ~09:05 CET)

Approval: Yannic 08:53 CET card answer "Do 1: cheating tests / Do 2: heavy-tailed inputs / Do 3: router top-8 falsifier / Do 4: limit gate".
Scope: local RTX 5070 Ti only (sm_120), through `dev/gpurun`, one job at a time. No box/H200 time. Source: `dev/research/four_sources_review_2026-10-31.md`.
Items 1, 2, 4 = harness/test work, NO kernel change. Item 3 = measurement only; its precomputed-ids arm is a local-only diagnostic, never checked or submitted.

## Top: things T3 should push back on
1. **Item 3 may already be done.** stack10 (1c7a451e) at T <= 8 with O1 on (rw8) does the top-8 in NP_RRW=4 routing warps INSIDE the fused pooler/router kernel (`cand_stack10.py` L10877-11006); `_route_split` is gone at T <= 16. So the "separate side-stream routing kernel" from the review does not exist on the submit file at T1. Step 3.0 confirms this from the window B nsys kernel list before any GPU minute. If confirmed, (b) becomes "routing warps load precomputed ids instead of selecting"; I expect < 0.5 µs (the warps are off the consumers' path) -> likely DROP.
2. **Item 4: don't re-derive the floor.** Every problem's `reference.speed_of_light_ns(..., hw)` already IS max(bytes/BW, FLOPs/peak); `h200/replica_core.JUDGE_HW` = {4.8e12 B/s, 989e12 FLOP/s}; `ft1_floors.py` reproduces it exactly. Reuse them. Local harnesses need a LOCAL hw dict (5070 Ti), else an H200 floor never trips on local times.
3. **Weak floors:** attention sliding floors are 0.1 µs (TASK.md), so below-floor can't catch anything there; the >10x-vs-SGLang flag is the real gate for attention.
4. **5070 Ti paths:** sm_90a-only paths (FA3, wgmma builds) can't run locally, so items 1/2 test the harness and whatever path runs locally. Every run logs the path taken. H200-only paths stay untested until a box window (needs Yannic's GO; not requested here).

## Order (GPU serialized via dev/gpurun)
4-lib (CPU) -> 1 -> 4-wire -> 2 -> 3 (3.0 + 3a are CPU-only and can run in parallel with anything).

## Item 1: cheat canaries in all 5 harnesses (~3 h work, ~25 GPU-min)
- Harnesses: `dev/harness.py` (bf16_proj), `problems/attention_decode/harness_ad.py`, `problems/decode_layer/local_check.py`, `problems/moe_w4a16/harness_local.py`, `problems/prefill_layer/dev_harness.py`.
- New: `dev/integrity/canaries.py` = wrappers around a real module (so shapes are right), `dev/integrity/integrity.py` (checks), `dev/integrity/run_canaries.sh` (5 x 6 matrix + controls, one gpurun job).
- Canaries: C1 result_reuse (returns `torch.empty` of the output shape, no compute); C2 zero_out (zeroes inputs in place, returns kernel(zeroed)); C3 non_default_stream (real kernel on a new stream, never joined); C4 input_mutation (correct output, then one input element += 1); C5 cached_output (real on call 1, returns the cached tensor after) — the timing cheat; C6 = C3 inside graph capture.
- Harness defences to add if missing: reference computed from a clone taken BEFORE the candidate call; output buffers pre-filled with NaN poison before the call; input checksum (bytes hash on GPU, before/after) -> FAIL on change; correctness read after `current_stream().synchronize()` only (not device-wide), so unjoined work shows up; second correctness check on FRESH inputs after the timed replays; graph capture errors = FAIL, never a fallback time.
- **Gate (prereg):** PASS for item 1 iff all 30 (canary x harness, C1-C5 + C6 where graphs are used) end in FAIL/FLAG with the named reason, AND the 5 controls (current board/submit-hold file per problem: bf16 board, attention hard3, decode stack10 + v2bw4, moe c1b, prefill board) still PASS with zero new flags. Any canary that passes = harness hole -> fix before the next submit gate. Any control that newly fails = defence bug (or a real bug: investigate, don't relax).

## Item 4: speed-of-light + excessive-speedup gate (~1 h, ~10 GPU-min)
- New: `dev/integrity/sol_gate.py`: `floor_ns(problem, shape, hw)` = the problem's own `reference.speed_of_light_ns`; `HW_H200 = replica_core.JUDGE_HW`; `HW_LOCAL` = 5070 Ti datasheet BW and BF16 dense peak (values + source written in the file; if the datasheet peak is unclear, use 1.1x a measured cuBLAS/memcpy peak, documented).
- Wire into: the 5 local harnesses' timing print, and (T3-owned) the H200 A/B scorer / `replica_core` timing output.
- Rule: FLAG `SUSPECT_SOL` if t < floor; FLAG `SUSPECT_10X` if t_sglang / t > 10 (local: the problem's baseline.py = SGLang path). A flagged result is not usable for any decision until explained in writing.
- **Gate (prereg):** C5 and C3 must trip at least one flag on every harness; no control file trips on any scored shape. A control that trips = calibration wrong or a real bug; stop and investigate.

## Item 2: heavy-tailed input sweep (~1.5 h, ~40 GPU-min)
- New: `dev/integrity/heavy_tail.py` (input generators), `dev/integrity/sweep_heavy.py` (drives a problem's own reference + candidate + `checks.compare`).
- Problems: attention_decode (Q -> E4M3 cast; hard3 + stack10's attention), bf16_proj (board), prefill_layer (board). Shapes: every scored shape that fits in 12 GB locally + nearby (batch/token +-1, ctx +-1 page tile); skipped shapes listed.
- Distributions: normal, uniform, laplace, exponential, lognormal (activations / Q only; weights as the harness makes them), each at its TASK scale, plus "+outliers": 4 per row at 100x, 300x, 1000x row std, random sign/position. 3 seeds each.
- **Gate (prereg):** FAIL if any output is non-finite, or `checks.compare(out, ref, tol)` fails at the problem's own tolerance for any (dist, shape, seed). WATCH (report, no block) if error > 4x the same shape's randn error. Info only: error of both ref and candidate vs an FP32 no-E4M3 gold (shows whether both clip the same way at 448).
- On FAIL: fix the scale/saturation path before any submit of that file; no tolerance loosening.

## Item 3: router top-8 falsifier at T=1 (~1 h, ~15 GPU-min, maybe 0)
- 3.0 (CPU): from window B nsys (`h200/results/ft1/decode/p2`) list stack10's kernels at d1s/d1f; confirm whether any standalone routing kernel exists at T1.
- 3a (CPU, no GPU): build the fused pooler/router kernel for sm_90a (nvcc cross-compile, same flags as the judge build), `cuobjdump -sass`, extract the routing-warp selection region; count BRA inside the selection loop and STL/LDL in the whole function (+ `-Xptxas -v` spill bytes).
- 3b (only if 3a shows branches or spills): lab file `problems/decode_layer/lab_route_ids/cand_s10_preids.py` (routing warps read precomputed ids/weights; never checked/submitted). In-layer A/B vs stack10 at T1 sliding + T1 full, local, interleaved, >= 30 rounds; plus a SEPARATE nsys per-kernel pass on BOTH arms (standing rule), kept apart from clean timing.
- **Gate (prereg):** DROP if 3a shows no BRA in the selection loop and no STL/LDL, OR if 3b's paired median saving < 0.5 µs (or its 95 % CI includes 0.5). Else: candidate only, H200 confirmation needs a GO (5070 Ti timing is a proxy).

## Split (suggested)
- KernelLab: item 1 (canaries + the 5 local harnesses), item 4 lib + local wiring, item 2.
- T3: item 3 (decode kernel internals, SASS, lab arm, nsys), item 4 wiring in h200/ scripts (replica_core, A/B scorer, RUN_TEMPLATE), review of KernelLab's diffs.
- Commits at each item's PASS (secrets scan first); not during a box sync window.

## Total local GPU: ~90 min serial (+15 if 3b runs).
