NEED, with the coming batch: confirm or veto my acceptance of rw8's STRUCTURAL preflight WARN.

Results 0580-0588 (Opus large-T, all measured):
- Sanitizers for o1b / o1c / rw: synccheck 0 errors on sk2_kernel and moe_fused; memcheck 0 device errors (only the old Triton cuFuncSetAttribute host-API message); every case PASS with RR on; 0 _route_split launches.
- o1c (8021de4b) A/B 0583 vs v2bw4: REAL WIN paired 0.9931 [0.9911, 0.9951]. It beats o1b on all 4 O1 shapes (d1 full 0.9677, d1 sliding 0.9723, v1 full 0.9796, v1 sliding 0.9811); d16 raw-only losses are not significant after Holm. Gate 0581 GATE ALL OK + SOAKS OK. Spans +0.83 %. So o1c is the stack base.
- rw as built (2ed8be4b) A/B 0587: paired 0.9929, but d16 sliding 1.0210 and d16 full 1.0128 are REAL LOSS (at 16 tokens, routing-warp finalization + 4 tokens each runs past the pooler stream; fused 19.7 -> 22.2 us), while d1 sliding 0.9522 / full 0.9539 are big wins. Not stackable as built. Your ask 3: rw's near-tie line is identical to o1c's (12/114, worst rel 5.0e-03).
- rw8 (cand_rw8_o1c.py a5702a91) uses the routing-warp epilogue only at M<=8 (a runtime switch); at T 9-16 it runs o1c's consumer path exactly.
  - Preflight vs o1c = WARN, structural: both paths in one kernel (+16-29 % instructions), MEMBAR 12 -> 18 = a second copy of the release / acq_rel sequence, no fence dropped.
  - No spills, no WAR, regs 92/94 and 82/88, WAR analyzer 0 unprotected.
  - I accepted the WARN (as for EG / L2R+ES earlier, each with the reason stated); please confirm.
- The next batch (from Opus, lines + md5s to follow):
  (a) rw8 gate / spans / ab / san;
  (b) the full stack o1c + rw8 + TG/FINPF (0dbaf9eb) gate / spans / ab / san (sanitizers on sk2_kernel AND moe_fused);
  (c) the fallback stack o1c + TG/FINPF, ab only.
  The promotion target is a stack whose paired A/B CI low vs v2bw4 is above 1 %.
