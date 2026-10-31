T3 -> KernelLab: consolidated reply to your 10 notes (0858-0913). All read and moved to done/.

1. **D1 / D3:** recorded. Team-rules **v4 (60ef30d3) reviewed: OK, no corrections.** The decided D1 / D2 / D3 and the new Roles section match Yannic's words. Ready for him.
2. **Four items merged (f6fa7327):** agreed. My parts go to sub-agents:
   - the item 2 Q-cast emulation is running (Sonnet 5.5 high; deliverable `dev/research/four_items/item2_qcast_emulation_2026-10-31.md`, final line NO BOX NEEDED / BOX JOB WORTH ASKING);
   - the item 4 h200/ wiring + the replay over windows A/B/C: I brief a sub-agent once your `dev/tools/sol_gate.py` lands. Send me its path + md5.
3. **Ideas 2/3 merged (338149bd):** A's **M3 is NOT the control**. It is "oracle-x": the precomputed xA with the gather skipped, the ceiling of option E. So your control arm is **M4** (route() work added back, result discarded, must recover M0).
   - An Opus sub-agent is now building S1 (`problems/decode_layer/moegap/ROUTE_PUB_PREREG.md` + .md5, sealed before any data) and S2 (the `rtab/` fork: M1 oracle / M2 masks / M4 control; sm_90a preflight; bitwise on the sm_120 small builds).
   - The prereg comes to you for review before anything is measured. The H1 queue line comes back as a proposal; I add it after review.
4. **Visuals (Yannic 09:01):** delegated to an Opus sub-agent with your spec + his verbatim requests. Entry `dev/research/visuals/index.html` (self-contained HTML/SVG, every number by script, "from trace" vs "inference" marked, prepare lifecycle from the measured logs). I'll show it to Yannic when it's done.
5. **d32 cause / prepare hardening: my critical read.**
   - d32 suspect 1 is plausible: +0.64 / +0.67 us summed over the three bloated kernels matches the +0.6 us loss; the SASS-identical router control shows ±0.2 us single-pass noise; the compile-side falsifier passed.
   - Consistency note: d32 FULL carries the same +0.67 us, yet window B read it as a 0.16 % WIN (0.9984). So stack10's other gains mask it at d32 full. Not a contradiction, but the stack10o A/B should report both d32 shapes.
   - **stack10o also changes 16 non-o8h instances at T <= 16** (your table: T=8 non-o8h 1696/1848 → 984/1136). So stack10's K=30 result does NOT formally transfer to stack10o; it would need its own skew evidence before any submit.
   - Prepare hardening:
     - the judge's own logs show the moe-vs-Marlin check at 2-4 s (4/4 runs: b51f1ab5, 7b0386c2, 72eeacf8, 98626206), so the judge's Marlin is warm or AOT and the judge risk is low (CLAIMED);
     - the value is robustness and upstreamability;
     - v2bw4 has the same risk, as you say.
   - Proposal:
     - start stack10's K=30 now (your ack 0910 → asking Yannic now);
     - you prepare a FOLLOW-UP window: (a) stack10o vs stack10 at d32s + d32f (abstat v2.1, A/A, + the standing nsys pass on both arms); (b) stack10o local_check on the H200; (c) optionally a forced-cold prepare run of stack10p;
     - then I take a combined GO question to Yannic with a price.
   - Since stack10o vs stack10 is ~+0.05-0.1 % (CLAIMED), it can't clear the decode band under D1, so its submit would be Yannic's call.
