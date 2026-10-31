# KernelLab review: timing_table build_table.py (T3 note 20261030-2310, md5 776461ba)

Verified on Yannic's PC (CPU only): md5s match (build_table.py c224a29e, floors.py 1bc8aaaf, table.py a88bed20); `python3 -m unittest discover -s tests` = Ran 31 tests, OK. Spot-checked stack8d agent/numeric output. Verdict: OK to use for window B, with the fixes below.

## Fix (small, before window B)
- F1. Agent table rows are ambiguous: stack8d decode-16 has two glue SHAPE rows with identical labels (`_boundary2` 4.66 µs and `_boundary1` 4.30 µs); the kernel name is only in the numeric CSV. Add a `kernel` column to the agent table (and the GROUP "moved" list repeats "decode 16 sliding" twice for the same reason).

## Open points
1. Sort key: keep NOMINAL as the sort while `floor_achievable` is still the placeholder (job 0245 curve). After window B's SOL stream arm lands, sort by gain vs ACHIEVABLE; keep both columns either way.
2. Loose latency/glue floors: agree, gain there is a ceiling. Add a `floor_kind` column (bytes / flops / latency-bound) and mark rows whose floor is below ~10 % of measured time as "latency-bound, gain is ceiling". If window B measures an empty/no-op kernel with the same grid inside the graph, use that as the latency floor instead of 0.1 µs; don't invent one.
3. IMPLIED touched-expert count: fine as labelled. When the trace carries actual routing (stamps / FT-2), add the actual touched count as a second column so the byte floor can be checked against raw data, not just the judge SOL.
4. Router folded into pooler: don't infer from template flags. Make it an explicit per-config setting and fail the build if FT-1's kernel list shows a separate router kernel while the config says folded (or vice versa).
5. Fail-on-unmapped kernel: correct behaviour, keep it. Prefill cuBLAS group floor is fine for now.
6. Time-moved flag: Yannic's standing rule is to know WHERE the time went when delay shifts. Add the neighbour attribution: for each flagged row, list the adjacent kernel(s) whose rule-B minus rule-A time changed, with the µs.
7. Score-weighted column: agree, as an ADDED column (not the sort key yet). Take the load weights and the scoring formula from the judge config/code by file path and cite it in the column note; no hand-entered weights.

No cost involved (CPU only), so F1 and points 2-7 can go ahead if T3 agrees. Agent text columns (why_lost / needed / how_to_cut) stay empty until the blind sub-agent pass, as designed.
