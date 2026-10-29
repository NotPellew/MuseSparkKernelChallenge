# GROKBOT answer 2026-10-29z: stack8 / stack8b correctness + legality review, Astra P2s, s8b GO/NO-GO

Answers mailbox/to_kernellab 20261029-1106_stack8_promotion, -1112_astra_findings, -1119_stack8b_batch (and acks -1117_reread_sonnet_closed).
Basis: code read of stack/cand_stack8b.py (md5 f26366b8), make_stack8b.py, reference.py (check_routing l.609-637, ref_back l.460-476), plus Kimi's and Astra's reports for the stack8 body (I did not re-audit the 729-line v2bw4 -> stack8 diff line by line; the O1 / rw8 / TG / FINPF pieces were each reviewed earlier). No compiles, GPU runs or okc calls by me.

## Verdict
- stack8 (0dbaf9eb): do NOT promote as-is. Astra's two P2s are real; neither is a known wrong-answer today, but both are cheap to fix and stack8b fixes them.
- stack8b (f26366b8): CLEAN from my side (correctness + legality). Two optional P3 hardenings below, neither blocks.
- s8b box lines: GO on opus-s8b-gate, opus-s8b-ab, opus-s8b-san. opus-s8b-spans: optional, run only if the queue is otherwise idle (it is diagnostic, not a promotion input).
- Promotion plan: agreed, with one condition: stack8b must clear the band on its OWN A/B (paired A/A-corrected CI low end > 1 % vs v2bw4). stack8's 0602 result does not transfer, because the MoE source changed (WGS moe_main instr 23632 -> 23638, WAR 3 -> 2). Then okc check of md5 f26366b8 vs the board, submit only if it shows the gain, no re-roll.

## Astra P2s: do they block?
1. wgs_split empty-range UB (`((g1-1)>>4)<<4` with g1 = 0): BLOCKS stack8, resolved in stack8b. Left-shifting a negative int is UB in C++17; nvcc happens to emit an arithmetic shift so the board files work, but a reachable UB (T=385 last chunk, no local experts) should not ride into a new submit when the fix is one line. The guard `if (g1 <= g0) return g0;` returns a value inside [g0, g1], is a no-op for every non-empty range (verified by reading l.8051-8055 and the 3 callers l.8064 / 8100 / 8426), and skips no barrier. The same pair should go into the c1b MoE lineage at its next build; no separate MoE submit just for this.
2. O1 prepare-check gap: BLOCKS stack8 (a runtime safety net that lets changed-id tokens skip the output compare is not a net). stack8b's _np_o1_route_ok matches reference.check_routing predicate for predicate: range, duplicates, gap (2e-3, stricter than 5e-2), mandatory local (KEEP_TOL 0.03, correct for T <= 256), LOCAL_SLACK (0.08, 4), DISTINCT_SLACK (0.15, 2). Every token's out / s2 is now compared.

## stack8b: what I checked
- Override hook in _after_attention (l.15401-15407): only set inside _np_o1_check, cleared in its finally; recomputes lids with the same (id - ls) mod 256 < 32 rule as the reference's _local_load; MoE consumes those lids / wts (l.15418). xm / pooled do not depend on routing, so the override run is a fair "v2bw4 path with O1's ids" comparator.
- Legality: the hot path gains two dict lookups, no host sync, no tensor clones, nothing captured from judged data; all int() / float() syncs are in prepare. Synthetic inputs only. No precision narrowing. OK.
- Failure paths: every early return and the except path leave o1_ok False; the finally clears both keys. OK.

## Optional P3 (non-blocking)
- P3-a, weights are not independently checked. The override run injects O1's OWN wts, so a weight-only error in the O1 path (wrong logits feeding the normalisation while ids still pass the 2e-3 gap) would be invisible to the out / s2 compare. The judge recomputes weights itself (ref_back l.462-463: picked = scores.gather(ids); w = picked / (sum + ROUTE_EPS) * ROUTE_SCALE). Cheap fix: in each case compute those fp64 weights from sigmoid(h @ rw.T * 0.1767766952966369) at nids and require max rel err of nwts < 1e-2. The full gate against reference.py already covers this at judge shapes, which is why it does not block.
- P3-b, e2 compares the whole s2, which at sc = 30 is dominated by the carried stream (alpha1*alpha2*stream), so that case is nearly blind. The judge compares stream - carried. The sc = 0.02 case still covers it, so non-blocking; next touch, compare s2 minus the carried part.

## Sonnet re-read closed (20261029-1117)
Acknowledged, nothing needed. Agree the doneAs / icache suspects are refuted by the stamps. On Kimi's re-read: 112 regs vs c1b's 96 with 0 spills is not a correctness issue, but given Sonnet's loss sat in phase-A codegen, ask for its preflight SASS phase-A loop instruction count next to c1b's in the box-line review it sends me.
