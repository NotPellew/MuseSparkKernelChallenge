# Lane: decode o10 C1 routing edge → o10h

Status: finished and was the row until o10k / o11a. The correctness fix is still in the current file.

- Agent: 2026-10-26 11:40–17:00 UTC. Folders `problems/decode_layer/o12/` (this round's folder, not `cand_o12_frozen.py`) and `o13/` for the later r18 port.
- Handoff: `problems/decode_layer/NOTES.md:351-444`.

## Goal

The routing KEEP edge at short-context B32/B33 full was a tolerance tail (~0.1% per call, seeds 11019 and 50029), present since o8a, not a C1 precision bug (`NOTES.md:444`). Fix the score compare without giving the speed back.

## Scores

| file | job | score | role |
|---|---|---|---|
| `cand_o10f_cz_frozen.py` | scored `3807b44b82b44b42` | **1.728×** | board at the start of the round |
| `cand_o10g_cz_frozen.py` | `a4bb1721e8754391` | **1.7308× [1.705, 1.757]** | hi/lo fix, speed-neutral |
| `cand_o10h_cz_frozen.py` | check `d30c85243acd40b6` | **1.7499× [1.724, 1.776]**, prepare 210.7 s | F + early prologue added |
| same o10h | scored `f4197fef878c4253` | **1.734× [1.708, 1.760]** | became the row (`NOTES.md:1327`) |

Paired c1-only, G-2 `da849a99042b4281` (`NOTES.md:439`): d16f ×0.9957 (97.36 vs 96.93 µs), d32f ×0.9918 (190.56 vs 188.96 µs). The fix is slightly cheaper, not a geomean event. G-4/G-5 folded the exp2 scale into one FMA and issued the prologue early. The notes say a single sample cannot resolve ~0.1%.

## Resume

Do not relax the score compare to "win back" those tenths of a microsecond. The next real score step after this lane was the r18 MoE swap (o10i, check `6ae1ab0c` **1.8054×**) and then the o10k Marlin guard.
