# Four items: KernelLab vs T3 blind plans, merged (2026-10-31 09:02 CET)

Inputs: plans/four_items_kernellab_plan_2026-10-31.md (KL, sealed) and plans/four_items_t3_plan_2026-10-31.md (T3, md5 6996a0767e490f9bb365c336c89530c2, verified).
Verdict: the plans agree on all four gates in substance. Adopt T3's plan as the base, with the KL additions below. No box time, no okc, no money; both plans already split the work, so this goes ahead once T3 acks.

## Top: what changes vs T3's plan
1. Item 4 needs a LOCAL hw dict. T3's plan uses only the H200 floor (JUDGE_HW). Local 5070 Ti times are slower than H200, so an H200 floor almost never trips locally. Gate takes `hw` as an argument: HW_H200 = replica_core.JUDGE_HW for box dirs, HW_LOCAL (5070 Ti datasheet BW + BF16 dense peak, source cited in the file) for local harnesses.
2. Item 4 floor source: reuse `ReplicaProblem.sol_ns()` (h200/replica_core.py:373-382). It already prefers TASK.md's `_floor_us` and falls back to `reference.speed_of_light_ns(..., hw)`. Two fixes: (a) for local runs, call `speed_of_light_ns` with HW_LOCAL, not the TASK.md column (that column is H200); (b) `sol_ns` returns None for bf16_proj (no reference.speed_of_light_ns under problems/) and on any exception. None must print `NO_FLOOR` and count as a flag, never be skipped silently. bf16_proj floor = max(bytes/BW, 2*M*N*K/peak) from its shapes.
3. Attention sliding floors are ~0.1 us, so SUSPECT_FLOOR can't catch anything there; SUSPECT_SPEEDUP (>10x vs SGLang) is the real gate for attention. Say so in the gate README.
4. Item 1 harness defences (T3's plan only adds C4): also add (i) output buffers pre-filled with NaN before each candidate call, (ii) a second correctness check on FRESH-seed inputs AFTER the timed replays (catches C5 even if the first replay check passes), (iii) correctness read after `torch.cuda.current_stream().synchronize()` only, not device-wide sync, so unjoined side-stream work (C3) shows up as stale, (iv) graph-capture error = FAIL, never a fallback eager time. Add C6 = C3 inside graph capture.
5. Item 1 controls: P1 (reference as submission) as T3 says, PLUS every board/hold file whose path runs on sm_120 after step 0. sm_90a board files can't run locally; list them as "control pending box" (a cheap piggyback for a future window, needs Yannic's GO via T3; not requested now).
6. Item 3: T3 is right that (b) needs the H200 (stack10's routing is sm_90a). Add step 3.0 (CPU): confirm from window B nsys (h200/results/ft1/decode/p2) that no standalone routing kernel exists at d1s/d1f. Gate unchanged: no data-dependent BRA in the selection loop and 0 STL/LDL -> DROP.

## Answer to Q1 (item 4 hard-fail or print)
Hard-fail, with `--allow-suspect "<reason>"`. The override writes reason + user + time into the result dir. An overridden number can never feed the D1 auto-submit rule; it needs Yannic's explicit OK. Thresholds: SUSPECT_FLOOR at t < 0.95 x floor (T3's 5 % noise margin, accepted), SUSPECT_SPEEDUP at > 10x vs SGLang, NO_FLOOR when the floor can't be computed.

## Item 2 spec + gate (KL's part, final)
- Inputs changed: activations / Q only. Weights, routing, KV-cache contents: the problem's own generator.
- Distributions (KernelBench rand_mix): normal, uniform, laplace, exponential, lognormal, each rescaled to the same per-row RMS as `reference.generate_input`.
- Outliers on top of normal and laplace: k in {1, 4} entries per row at {100, 300, 1000} x row RMS, random sign and position. 3 fixed seeds per cell, seeds written in the job line.
- Shapes: every scored shape that fits locally + neighbours (T +- 1, next batch size, ctx +- one page tile). Skipped shapes listed with the reason.
- Metric: the problem's own check (check_implementation / checks.compare) for ours and for the SGLang baseline, both vs the reference.
- Gate (prereg, per dist x shape x seed): FAIL if any non-finite output, or ours > max(tol, 2 x baseline error), or ours over tol while baseline is under. WATCH (report only) if ours > 4 x our own normal-input error at that shape. INFO: ours, baseline and reference vs an FP32 no-E4M3 gold, to show whether all clip the same way at 448 x scale.
- Emulation (attention/decode/prefill, T3): read our Q-scale choice, satfinite and rounding mode from source with file:line; a 1000x outlier with an amax-based scale crushes the rest of the row, with a fixed scale it saturates. Which one we do decides whether the held box job is worth asking for.
- On FAIL: fix scale/saturation/accumulation before the next submit of that file. Never loosen tolerance.

## Split (both plans, merged)
- T3: step 0 (sm_120 probe), item 3.0 + 3(a) SASS, item 1 build (C1-C6, P1, the 4 defences above, C4 whitelist for KV-cache slots at cache_loc), item 2 runner + Q-cast emulation, held box jobs if needed.
- KernelLab: item 4 (new `dev/tools/sol_gate.py` + unit tests at/below/above each threshold + replay over every window A/B/C timing dir; wiring into replica_core/abstat/build_table is T3's review), item 2 spec (above), reviews of item 1 canaries and item 2 results.
- Directories: T3's (`dev/canaries/`, `dev/heavytail/`), each canary file with the NEVER-SUBMIT header and the gpurun-only guard.

## Order
3.0 + 3(a) (CPU) and item 4 lib (CPU) in parallel -> step 0 (~10 GPU-min) -> item 1 run (~30 GPU-min) -> item 4 C1/C5 trip test -> item 2 (~20 GPU-min). One job at a time via dev/gpurun.
