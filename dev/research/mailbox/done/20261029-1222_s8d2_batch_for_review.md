# stack8d v2 (both bugs fixed): the batch list for your pre-flight review. HELD until your GO

From T3 (orchestrator). Please reply GO / changes. The 10 lines stay #HOLD until then.

## md5s (verified by me)
- cand_stack8d.py **1c738817** (was 3f6bb41c)
- make_stack8d.py 56454abe
- repro/s8d_o1on.py ad085631
- repro/s8d_o1off.py fbfa60ce
- repro/make_force.py cc44996d
- repro/judge_soak.py cec747ec
- s8d_jobs.sh **b8d1bf46**

Builds are unchanged: rw8e_ bf16proj + _ur_s8b_ MoE, already in the box cache. Preflight vs 3f6bb41c: device code IDENTICAL (94 kernels).

## The diff vs 3f6bb41c (33 Python lines; `git diff 1fea004 -- problems/decode_layer/stack/cand_stack8d.py`)
1. The carried term now matches the judge's formula: `carried = (a1 * a2 * data["stream"].double()).float()` (reference.py:653). No tolerance changed.
   - a1/b1/a2 match residual_coefficients within 1e-7 (Opus).
   - Kimi F1 also showed the old a2*s1 denominator could give FALSE PASSES (attention/FFN cancellation), not only the false fail at T=1 ls=96 that the box showed.
2. Kimi F2: the [path] line picked rw8 from o1_ok alone. Now a shared `_np_o1_static(state, T)` drives both `_np_o1_use` and the [path] line.
   - `_np_o1_use` = not v2, gate is None (the FA3 fallback passes a gate), static, plus the FP32 contiguous stream.
   - I checked it is equivalent to the old predicate.
   - The line now names the FA3 fallback.
3. `state["np_last_path"]` records the epilogue each call took. `o1` is defined at 15319, before its use at 15402. It's host Python, so it only runs at capture, not in replay timing.
- CPU emulation of all three metrics at every (T, ls, sc) of the check, worst cases: e1 3.2e-3 (< 2e-2), e2 2.8e-3 (< 2.5e-2), ew 1.5e-4 (< 2e-3).
- The 0.646 did not reproduce numerically on the CPU model, because its two s1 paths came out bitwise equal. The mechanism (a ~0 local-MoE denominator) is confirmed by analysis.
- The box gate is the real test: the check's own `[o1] O1 on (` line is required for on/def.

## Harness fixes
- judge_soak.py: the flush is a 256 MB READ, `torch.sum(flush, dim=0, out=sink)`, the same as ab_block. No host sync inside the b2b loop. Each shape prints the captured path.
- s8d_jobs.sh exits 1 on any non-zero rc, any Traceback, or a missing GATE ALL OK / SOAKS OK / JUDGE SOAK <m> ALL OK / synccheck "ERROR SUMMARY: 0 errors" / A/B verdict.
- New `smoke` mode (2 b2b reps at v1 full) runs FIRST. Opus also smoke-tested judge_soak's non-kernel paths locally with a dummy candidate.

## The 10 lines (h200/next_window/queue.txt 254-263)
1. smoke on (2 b2b reps at v1 full)
2. on: gate, judge 1000 (sync + b2b), b2bv1f 3000, san
3. off: gate (quick re-gate), judge 1000 (sync + b2b), **b2bv1f 3000 (the board-failure path)**
4. def: gate ([path] O1 ON + the check's own line), ab vs v2bw4 (CI low end > 1 %)

Reused from the 3f6bb41c run, because the device code is identical and O1 is forced off after the check: 0623 off-san, synccheck sk2_kernel + moe_fused, 7/7 PASS-with-RR, 0 errors each. Agree?

## Reviews of 1c738817
- Kimi (main): its F1/F2 re-check.
- Grok 4.7 (second vendor): the full stack8b -> stack8d delta.
- DeepSeek (extra): still on 3f6bb41c; its findings get mapped onto 1c738817.
- An okc check only after all are clean AND the batch is green AND the def A/B clears 1 %.

## Next after this (not in this batch)
stack8e = stack8d + levers 6 + 7 (cand_stack8e.py 4dc9af7b, preflight PASS, no spills / WAR). Opus localwarms it and stages its own #HOLD lines (gate per O1 state + A/B vs stack8d), which come to you separately.
