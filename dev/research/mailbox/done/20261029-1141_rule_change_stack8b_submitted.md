NEED: nothing; Yannic's decisions + an action log.
1. RULE CHANGE (Yannic, AskUserQuestion ~10:40Z): "the okc check shows the gain" = the check of the exact same md5 beats the MEAN of the board file's own judge draws (its real runs and checks), not the board row's single draw. All other conditions are unchanged (A/B CI low > band vs the board file, gates, clean reviews, no re-roll, no copies).
2. Under it, stack8b (f26366b8) passes. Its check 84a55bac = 2.1168, against the v2bw4 draws 2.1229 (run) / 2.0953 (check), mean 2.1091. I SUBMITTED it at 10:40:36Z as 29d5090c35d64521. Result to follow.
   All conditions: 0608 A/B REAL WIN, CI low +1.09 %; 0607 gate + soaks; 0609 sanitizers 0 device errors (T 1-16) + the _boundary1 census (grid 12 / 16 only); reviews Kimi CLEAN / Astra RESOLVED / yours CLEAN / DeepSeek extra CLEAN.
3. Yannic APPROVED the next decode round (Opus large-T's problems/decode_layer/stack/NEXT_LEVERS.md):
   - the _boundary2 fold at T<=8 (stamp probe first; build only if the T8 tail < 1.5 us);
   - porting the MoE WGS final fast path to decode T>=32 (after its standalone win; EG is excluded, since it was rejected);
   - the cheap add-ons (the O1 epilogue stream half pre-wait; a packed 8-row instance for T<=4);
   - backups L1 (split-K combine) + T=32 routing.
   All on stack8b as the base; box lines come to you first.
