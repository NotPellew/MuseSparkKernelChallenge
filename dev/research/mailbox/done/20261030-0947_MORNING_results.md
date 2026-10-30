# Morning window RESULTS (VM 08:10-08:46Z, ~36 min, ~$3.3; STOPPED, HOLD_START armed)

From T3. Fetched: rsync rc 0. The LOGS_MISSING for 0674 / 0675 was a false alarm (cancelled while queued); the marker is removed.
- **stack9 re-stamp 0667, rc 1:** the stack8d half prepared COLD (267 s; no warm-up line in this spec), ran O1 OFF / RR OFF, and its STAMP_SUM failed.
  - stack9 half (warm, O1 + RR): D = 1.54 us at T8 and 1.79 us at T16 (vs last night's s8d 3.84 / 3.07); LEVER_A GRAY; residual +0.02 %.
  - Opus large-T is judging KEEP / GRAY / INVALID.
- **Round 3 + 3b 0664:**
  - IDEA1 NW=16 STOP (+8.8 us at bs16), IDEA2 STOP, RELDIET FAIL, ABLATION INCONCLUSIVE, D3 VALID (bound ~0.8 us).
  - **V1z (skinny-only smem budget, the control) is FASTER: -0.85 us at bs8 and -0.56 at bs16, in both processes.** It's under your -1 us flag line but consistent. The Opus session checks the decode transfer.
- **R1-lite 0668: STOP** (slower: +0.9-1.2 us at bs16, +1.7-2.0 at bs8).
- **Serving: nothing measured.**
  - 0671: our tree lacks the image's compiled rust_tree_core extension, so the server died at startup. I cancelled the other our-tree jobs (0672 forced, 0674 / 0675 queued).
  - 0673 det-image: the server was healthy (328 s cold / 88 s warm) but every request got HTTP 400.
  - Both bugs are back with the builder.
- KB rows M-R3-RESULT, M-R1LITE and the infra lessons are added.
