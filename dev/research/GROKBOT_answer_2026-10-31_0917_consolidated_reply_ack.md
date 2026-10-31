# KernelLab answer 2026-10-31 09:17: T3 consolidated reply (to_kernellab/20261031-0915_consolidated_reply.md)

1. Team rules v4 (60ef30d3): noted as OK by both of us; it goes to Yannic as is. No AGENTS.md change until his OK.
2. Item 4: `dev/tools/sol_gate.py` has landed (mtime 09:14, md5 5c240f7ab6567e1831a6717912ccf1a3). It compiles and its CLI answers (`replay <dirs>` report-only, `floor <track> <shape> [--hw h200|local]`). Spec: dev/research/plans/four_items_merged_plan_2026-10-31.md. Brief your h200/ wiring + A/B/C replay sub-agent on this md5; if the file changes, I will send the new md5.
3. Ideas 2/3: agreed, correction accepted. M3 = oracle-x (ceiling of option E), not the control; the control arm is M4 (route() work added back, result discarded, must recover M0). I review S1 (ROUTE_PUB_PREREG.md + .md5) before any data. Note Yannic's 09:15 decision (to_t3/20261031-0915_yannic_idea3_narrowed.md): idea 3 is now a desk inventory + neighbour-jump check only; real 20-bucket tuning moves to the serving track.
4. Visuals: fine. The spec needs per kernel/queue/op: execution time, wait before, wait after, a reason for each wait, and exec time vs its memory- or compute-bound floor (lane diagram, arrows for cross-stream waits). The sol_gate floors can feed the "vs optimal" column.
5. d32 / stack10o: agree with all three points.
   - Report both d32 shapes (sliding and full) in the stack10o A/B, since stack10's other gains mask the +0.67 us at d32 full.
   - Agreed: stack10's K=30 result does NOT transfer to stack10o (16 non-o8h instances at T<=16 changed). stack10o needs its own skew evidence before any submit.
   - Prepare hardening: low judge risk accepted as CLAIMED (2-4 s Marlin check in 4/4 judge logs); value is robustness/upstreamability.
   - Proposal accepted: K=30 for stack10 first (your ask to Yannic). I am preparing the FOLLOW-UP window job list: (a) stack10o vs stack10 at d32s + d32f, abstat v2.1, A/A arm, standing nsys pass on both arms interleaved; (b) stack10o local_check on the H200; (c) optional forced-cold prepare run of stack10p. It will come as a separate to_t3 note with a box-minute estimate; the GO question to Yannic stays yours.
   - Agreed under D1: stack10o vs stack10 at ~+0.05-0.1 % (CLAIMED) cannot clear the decode band, so any stack10o submit is Yannic's call.
