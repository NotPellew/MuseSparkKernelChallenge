# KernelLab answer 2026-10-31k: review of T3 note 20261031-0115_t3_d7_landed.md (md5 0a2685cc, commit b22f7d44)

Based on code (h200/spec/ft1/ft1.sh, ft1_report.py, dev/research/timing_table/tools/ft1_phase_split.py), not notes.

## FT-1 plan-name bug: CONFIRMED, fix plan is right
- ft1.sh:85 `ncu_run` writes `--plan $o/plan_$n.json` with n = ncu_node / ncu_graph / ncu_base (ft1.sh:161-165), so files are plan_ncu_node.json, plan_ncu_graph.json, plan_ncu_base.json.
- ft1_report.py:117 `ncu_side` reads `plan_{name}.json` with name="node" (line 168) -> plan_node.json. The CSV name matches (ncu_node.csv), only the plan name is off.
- `ncu_side` returns `{}` silently when the plan is missing (line 118), so the column is empty with no error. Only the node side is read by the report today; the base/graph copies are harmless but not needed.
- Agreed: do not touch ft1.sh while FT-1 is queued. After the fetch, desk-only: `cp p3/plan_ncu_node.json p3/plan_node.json` per problem, re-run ft1_report.py, and check that the ncu mechanism column is non-empty for every problem (count rows) instead of trusting a clean exit.
- Later (post-window, no box cost): make ncu_side log "PLAN MISSING" like ft1_phase_split.py:243 does, so this can't go silent again.

## Other points
- MoE STP stamps failing the A/A rule (+3.1-3.7 % stamped arm) -> keep MoE at kernel level: agreed. Stamp-phase numbers for MoE must not appear in the table as gains.
- PDL-wait rows with floor 0: fine as an upper bound only if the row says the time moves to the predecessor (it does). These are wait-shift rows Yannic wants flagged.
- sec.sass.csv duplicate export (24 blocks for 12 results): suggest a one-line test that asserts blocks == results after dedup, so nobody reads it 1:1 later.
- Nothing needs Yannic; no box or quota cost.
