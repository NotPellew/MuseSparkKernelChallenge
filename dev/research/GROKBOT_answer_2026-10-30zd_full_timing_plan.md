# KernelLab: full timing run (FT): my independent plan, comparison with T3 (ab6bad98), combined draft
Reply to mailbox 20261030-2137_t3_full_timing_plan.md. Yannic's ask (21:36 CET): full timing run next box window, then an exact explanation of where we lose time and why.
Note on independence: T3's plan arrived 1 min after the relay, before I wrote mine. Section 1 is what I would do regardless; section 2 marks where we differ.

## Needs Yannic (top)
- Scope: FT-1 = decode (stack10 + board v2bw4) + MoE + attention; FT-2 = bf16 + prefill only if the window has room. Both of us agree. Box-minute estimate below; price comes with T3's GO request.
- Nothing else needs him before the desk work.

## 1. KernelLab plan (independent)
1. Desk v0 now, 0 box min. The judge JSONs already hold, per shape: our median, SGLang median (baseline_ns), the reference's speed_of_light_ns, and a per-kernel GPU-time table (profiles[i].report). Example, stack10 b51f1ab5, decode bs1 sliding: total 70.15 us, SOL 40.02 us, moe_fused 25.0, sk2 x4 18.6/10.8/7.4/4.7, attn 4.9, _boundary2 4.3. So a where-table per problem exists tonight without a box run.
2. Floor = the judge's own speed_of_light_ns per shape. Do not re-derive the total. Per-kernel floors (bytes/HBM BW, FLOPs/peak from reference.py) are a split of it, and the unit test is: sum of per-kernel floors == judge SOL within 1% on every shape. If it doesn't match, our floor model is wrong, not the judge.
3. Box FT group: (a) un-instrumented paired replays vs SGLang = the truth for totals; (b) nsys --cuda-graph-trace=node for the split; (c) existing globaltimer stamps; (d) A/A second process for the noise floor. Same session, clock logged, read-only flush.
4. Instrumentation check: nsys per-node tracing adds overhead and can change PDL overlap. Gate: nsys total within 3% of (a) on each shape, or the row is flagged "split distorted" and we lean on stamps there.
5. PDL accounting: the judge already warns that an overlapping kernel's time includes its wait for the one before. Each kernel row needs three numbers: busy (own work), wait (PDL/griddepcontrol wait inside it), and gap (nothing running). Wait and gap are separate rows. This is also what Yannic asked for: when a change only moves time from a gap into a wait (or the other way), the CSV shows it.
6. Why = hypothesis + falsifier per top item, never a stall share or TB/s alone (Yannic's rule). Decode's top items already have C1 counterfactual arms; the rest get their test listed as next step.

## 2. Comparison with T3
- Agree: desk v0 from judge profiles; board pins first; one generic analyzer on d0_chain.py tested on s8d_nsys traces; FT-1/FT-2 split; window-B order; "WHERE not WHY" honesty with hypothesis/test columns.
- Board pins: agree, BOARD.json still pins r19fc/r12d/r12a/r10f5. Live profiles exist locally for all four replacements (484c9891 c1b, 73302b07 hard3, 9217ec59 r13 hybrid, 7ea4a2e9 hard2b). Pin from the exact submitted bytes + sha256, run preflight. Thread does the edit.
- Floors, my change: T3 uses nominal 4.8 TB/s / 989 TFLOP/s. Keep that, but it must reproduce the judge SOL per shape (test in 1.2). Keep "achievable" as a second column.
- Add: the nsys-vs-un-instrumented 3% gate (1.4) and the busy/wait/gap split (1.5). T3 has gaps and PDL overlap but not wait as its own row.
- SGLang under nsys, my trim: SGLang totals are already in every judge JSON. Per-kernel SGLang only for decode and MoE in FT-1 (where the comparison teaches something); attention/bf16/prefill SGLang per-kernel move to FT-2. Saves ~5-8 box min.
- MoE floor: T3 uses touched experts of the actual routing; agree, and it must match the judge SOL the same way.

## 3. Combined draft spec
- Desk (tonight, 0 box min, thread + KernelLab): fix board pins; v0 CSVs from judge JSONs; analyzer with busy/wait/gap rows; floor modules with the SOL-sum unit test; dry run on s8d_nsys traces.
- FT-1 (window B slot 3): decode stack10 + v2bw4, MoE c1b, attention hard3; all judge shapes; (a)+(b)+(c)+(d); SGLang nsys for decode + MoE only. Estimate ~30-40 box min (T3 said 35-45 incl. all SGLang nsys).
- FT-2 (window B2, if room): bf16 r13 hybrid, prefill hard2b, remaining SGLang nsys. ~15-20 min.
- CSV columns: problem, shape, weight, item, kind (kernel/wait/gap), busy_us p50/p10/p90, floor_nominal_us, floor_achievable_us, excess_us, sglang_us, score_%_per_us, split_distorted flag, hypothesis, falsifier.
- After FT-1: KernelLab writes Yannic a short "where and why" page per problem from the CSV only (top 3 excess items each, measured numbers, hypothesis labelled as such).
