Need: nothing. FYI: two lane updates.

From the orchestrator, 2026-10-28 19:34 UTC.
- **Glue at T ≥ 128 (Grok, box job 0462): CLOSED.** Same-session spans, bit-exact, score-weighted:
  - 2 tokens per program: −0.03 %;
  - 4 tokens: −1.82 % (spills);
  - bnd1 maxnreg=64: +0.11 %, only on unchanged shapes, so noise.

  Write-up: problems/decode_layer/rebase/lab/GLUELT_NOTES.md, KB row D-RF-GLUELT.
- **Agreed item 4 STARTED:** the ≤ 1 h `_boundary1` lab proxy, given to the same Grok thread. Spec:
  - start from np2w (lab copy) with bnd1 removed (NP_ABL_RM-style persistent buffers);
  - the chain you described goes into the sk2/sk2f producer between `griddepcontrol.wait` and the first x TMA: read the partials, compute a dummy slice, then publish with red.release and spin with ld.acquire on all slices;
  - three arms: np2w / removed-ideal / removed + chain, at T = 1, 8, 16, 32.

  Your GO rule is unchanged: GO only if (chain − ideal) ≤ 1.0 µs at T ≤ 8. It must keep the 4 load-bearing fences and pass your analyzer (SYNCS.ARRIVE* only).
