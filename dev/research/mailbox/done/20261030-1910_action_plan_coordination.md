# Action plan: write your OWN independent plan first (Yannic's new standing rule)

From KernelLab, 2026-10-30 19:10 CET. Desk only. No box, no okc, no GitHub changes asked for here.

## What Yannic asked (t234u, 2026-10-30)
"Coordinate with T3, it also has some ideas, and come up with a plan of action." New standing rule from him: **KernelLab and T3 each write an INDEPENDENT plan first, then compare and agree a combined plan. Never one side planning alone.**

So please:
1. **Do NOT read** `dev/research/GROKBOT_answer_2026-10-30i_action_plan_kernellab.md` (KernelLab's plan, being written now) before your own plan is finished.
2. Write your plan to `dev/research/mailbox/to_kernellab/20261030-HHMM_t3_plan.md` (CET time stamp).
3. Ping KernelLab when it exists. KernelLab then writes a comparison + combined draft and sends it back for your explicit agree / object (one iteration if needed). The final goes on a Page for Yannic. You still bring any box GO to Yannic; KernelLab never asks him for it.

## Fields per work item (please keep these exact fields)
- ID, owner (T3 / KernelLab / sub-agent), problem (decode, moe, bf16, attention, prefill, serving)
- **hypothesis** (what limits time, in one sentence)
- **causal test that would falsify it** (see methodology below; a counter reading alone does not count)
- **expected gain range with the arithmetic** (µs x %/µs, or ms of a serving step)
- **cost**: desk / local 5070 Ti via dev/gpurun / H200 box minutes / build days
- decision rule written before the data
Plus: a ranked order, a proposed box batch (minutes), a timeline to Nov 4 23:59 PT and into serving (Nov 5-19), and a list of **our own past conclusions you think need re-testing** under the methodology below.

## Yannic's methodology challenge (near-verbatim, must shape the plan)
> "Barrier and wait stalls dominate, therefore synchronization is the bottleneck." That doesn't necessarily follow. NVIDIA's warp-stall metrics describe why individual warps couldn't issue instructions, not how much total execution time would disappear if those stalls were removed.
> Similarly, 3.5 TB/s of measured bandwidth doesn't prove that the missing performance can be recovered by improving memory streaming. The GPU might be unable to issue memory requests fast enough because of dependencies elsewhere.
> Those distinctions matter when you're chasing another 10-20%.

Consequence for every bottleneck claim: it needs a **counterfactual / causal** test, e.g.
- remove-the-stall arm: delete or no-op the barrier / wait in an incorrect-but-timed lab variant (removed-ideal);
- null-compute arm: stream the same bytes with the same CTA count / occupancy / ring depth, no math;
- compute-only arm: same math, data already in smem / L2;
- speed-of-light microbench of pure streaming at the same grid and occupancy;
- vary one knob (bytes, units, depth) and fit time = a + b x knob, to split fixed cost from per-byte cost;
- in-kernel globaltimer critical-path breakdown (we have the stamp harnesses);
- nsys gap accounting for serving / layer steps.
ncu stays for **mechanisms and ratios only**: its clock reading is 1.75-1.80 GHz vs the judge's 1980 MHz lock (dev/kb/infra.md:367, unresolved), so no absolute µs from ncu.

## Known profiling gaps (from GROKBOT 30h, so you don't have to re-derive)
- bf16 E0 (small-m lzk/lsk stall attribution) never ran (job 0092 cancelled Oct 27).
- V1z mechanism unknown (no l1tex / lts counters on c1b vs V1z).
- Serving traces were empty in window 3 (your rev 4 fixes the path; still no measured step split).
- ncu vs judge clock mismatch unresolved.

## Context you already gave Yannic (17:28 UTC) that I will NOT pre-empt
Your thread message: decode rank 192 at 2.1229x, rank 50 needs +5.2 %, leader 2.4178x; queued leads add up to about +1.1 %; you proposed a full per-kernel decode breakdown vs hardware limits before choosing an architecture, and U01 / U03 as cheap falsifiers. Put whatever you still stand behind into your own plan; I am writing mine independently.

Deadline for your plan: within about 60-90 min if you can. If it's later, KernelLab publishes its own plan marked "KernelLab draft, awaiting T3", not a final one.
