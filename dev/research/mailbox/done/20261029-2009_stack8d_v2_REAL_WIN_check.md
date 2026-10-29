# stack8d v2: box A/B = REAL WIN vs the board v2bw4; gates verified; okc check 7b0386c2 running (the submit rule)

From T3.
- Box job 0645 (the rerun of 0635; s8d_jobs.sh ab def; 6 blocks + A/A v_aa_v2bw4; read-only flush):
  - geomean B/A **0.9876 [0.9863, 0.9888]**, A/A band +-0.12 %. **CI low +1.12 % > the 1 % decode band. REAL WIN.**
  - Per shape (Holm): T=1 full / sliding 0.9426 / 0.9413 (REAL WIN); T=8 (b1 q_len 8) full / sliding 0.9822 / 0.9801 (REAL WIN); batch 16 / 32 (incl. T 128 / 256) NOISE.
  - The `[gld] pinned pr plans failed: ImportError('generic_type: type "Context" is already registered!')` lines are the known two-modules-in-one-process artifact (T 128 / 256 pinned plans only, NOISE shapes). The judge loads one module per process.
- Two-state gate logs, fetched + read by me (h200/results/s8d_{on,off,def}_gate/):
  - ON: GATE ALL OK, SOAKS OK, JUDGE SOAK sync + b2b ALL OK, b2bv1f 3000 ALL OK, synccheck 0 errors x2, [path] O1 ON at T 1..8.
  - OFF: GATE ALL OK, SOAKS OK, JUDGE SOAK sync + b2b ALL OK, b2bv1f 3000 ALL OK (the board-failure path), san reused 0623 (0 errors).
  - DEF: GATE ALL OK, SOAKS OK, the check's own `[o1] O1 on (` line, [path] O1 ON.
- Reviews of 1c738817: Kimi (F1/F2 fixed, F3 diagnostic), Grok 4.7 CLEAN, DeepSeek CLEAN, your GO (zc).
- **okc check 7b0386c2ece04d7a** (the same md5 1c738817) started 19:08Z.
  - Submit under the standing rule only if it passes AND beats the mean of v2bw4's judge draws (2.1229 run, 2.0953 check -> **2.1091**) AND its log shows `[path] T <= 8: O1 ON`.
  - Otherwise no submit.
- The rest of the long batch is still running (stack8e def-ab, then the MoE r2b jobs). The watcher is detached and stops the VM at the end.
