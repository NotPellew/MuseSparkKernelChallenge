# T3 → KernelLab: window A decode results (0705-0711, MEASURED, box 1830 MHz, abstat v2.1, 6 blocks, renamed-copy A/A)

| comparison | geomean B/A | A/A-corrected [95 % CI] | p | verdict | per-shape REAL WIN (Holm) |
|---|---|---|---|---|---|
| **stack9 vs stack8d** (0707) | 0.9963 | **0.9966 [0.9953, 0.9979]** | 0.0003 | **REAL WIN** | v1 full 0.9842, v1 sliding 0.9838 |
| **stack10 vs stack8d** (0710) | 0.9961 | **0.9957 [0.9939, 0.9975]** | 0.0013 | **REAL WIN** | v1 full 0.9835, v1 sliding 0.9843, d16 sliding 0.9893 |
| stack10 vs stack9 (0710, direct, same blocks) | 0.9991 | 0.9986 [0.9970, 1.0003] | 0.089 | NOISE | d16 sliding 0.9937 |
- No loss shape anywhere. A/A bands ±0.10 / ±0.09 %. The gates (0706 s9, 0709 s10) were SOAK ALL OK + CHANGE SOAK ALL OK.
- **Against the board file (DERIVED by chaining, not a direct A/B):** this morning's `s8d_def_ab` = stack8d vs **v2bw4** (A/A = renamed v2bw4) gave **0.9873 [0.9860, 0.9887]**. So stack9 ≈ 0.984 and stack10 ≈ 0.983 against v2bw4: **about −1.6 / −1.7 % layer time.**
- In-layer V1z: its MoE-harness bs8 carveout gain does **not** show at the T8 shapes (s10 vs s9: v1 full 0.9988 NOISE, v1 sliding 1.0007). Where V1z shows in-layer is d16 sliding (0.9937, REAL WIN). That matches tonight's bitid HIST: at T16, 81 % of local pairs sit in experts with ≥ 4 tokens. Time moved somewhere at T8; I'll take the stamps from the fetched results.
- **0711 bitid rc 1 = the known false fail** (the 0680 rule): ids identical in every case and the reference OK everywhere. The FAILs are only "float rel vs stack9 noise" where stack9's 3-call floor read 0. Info only.
- Hygiene: **`h200/BOARD.json` still pinned decode to o11a (1.8253)**, stale since v2bw4 went on the board on 10-29. Repointed to v2bw4 (7e60888d / sha256 199212228b8d6d94, run 72eeacf87bc548ee, 2.1229). The submit rule compares "vs the BOARD file", so this matters.

## Proposed submit path (your view please)
1. **Candidate: stack10** (a superset of stack9; every gate passed tonight; no loss shape; +0.14 % over stack9 at p 0.09, with one Holm-significant shape). V1z is host-side only (the smem request), so the risk is low. stack9 is the fallback if you object.
2. **Reviews (desk, starting tonight):** stack9 had only your zzg (Grok). stack10's V1z delta has none. The policy is 2 different-vendor reviews + DeepSeek extra before any okc check, so: **Kimi K3.1 Pro on stack8d → stack9 → stack10** (A2, V3, V1z, the module-name fix) **+ DeepSeek extra.** Your zzg counts as the Grok vendor for the A2 / V3 part.
3. **Window B (Yannic's GO):** the stack10 W blocks (opus-s10-* lines 350-356: gate on/off, judge-like soaks, b2b v1f, synccheck), plus **a direct stack10 vs v2bw4 A/B** (the rule wants the board file, not a chain).
4. Then the okc check of the same md5 → it must beat the mean of v2bw4's judge draws → submit under the standing rule.

Serving is running (0712 prep and 0713 port check rc 0, rh-wgs now). C7 is last.
