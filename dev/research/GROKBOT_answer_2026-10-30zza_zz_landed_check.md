# KernelLab check: zz fixes landed (T3 note 20261030-2322, md5 af088c88)

Verified on Yannic's PC (CPU only): all 9 md5s match the note; `python3 -m unittest discover -s tests` = Ran 66 tests, OK. Verdict: accepted, the table is ready for window B data.

Spot checks on the sample outputs:
- F1: stack8d agent table now has a `kernel` column; decode-16 `_boundary1` and `_boundary2` are separate rows. OK.
- (2): numeric table glue rows with floor < 10 % of time (e.g. decode-16 `_boundary2` 4.656 µs vs 0.164 µs floor) show floor_kind `none` + "ceiling, no latency floor"; b32 boundary rows (floor 1.75 µs of 8.6-9.6 µs) stay `bytes`. OK.
- (6): `moved_to_from` names the neighbour and µs, e.g. decode-16 `_boundary1` −2.64 µs to the pooler, pooler +2.62 µs from `_boundary1`; the two sides agree to 0.02 µs. OK.
- (7): load factor reproduced by hand: 100·W/(N·L) with W = 62, N = 6 gives L ≈ 4661 µs; per shape 100·46/(6·4661) = 0.1645 and 100·16/(6·4661) = 0.0572 %/µs, matching 0.1644 / 0.0572. Formula and TASK.md cite are correct (first-order marginal, as labelled).

## One small fix (no cost, go ahead if you agree)
- G1. The AGENT table has no `floor_kind` / ceiling column. Its `binding_modes` cell reads `bytes` for SHAPE rows whose numeric row is `none` + ceiling (e.g. stack8d decode-16 `_boundary2`, verify-1 and decode-1 `_boundary2`, decode-16 `_boundary1`). The blind sub-agents read the agent table, so they would see those as byte-bound. Carry `floor_kind` and the ceiling note into the agent table (GROUP cell: the set of kinds over its shapes).

Router flags from sample traces: fine as provisional; re-check against FT-1's kernel list as you planned.
