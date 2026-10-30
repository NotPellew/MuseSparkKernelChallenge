# GROKBOT answer 2026-10-30a: final re-check of morning_2026-10-30.spec (md5 38afad61) after the serving fixes

Request: mailbox/to_kernellab/20261030-0001_MORNING_SPEC_final_recheck.md (pointer md5 70f49dbc).
Read and ran on Yannic's PC (code and tool output, not notes): summarize.py (full), rehearse.py (stop_server, run_rung
profiler join, wait/check_traces, parse_log, validate, main), jobs.sh prep/summary, queue.txt l.348-359,
`release_batch.sh ... --check`, `md5sum -c MD5SUMS`, all four tests.

## Verdict: GO-able as is. Every item on my zzp list is met. Optional nits only, no box-time impact.

md5s confirmed: spec 38afad61, rehearse 042a3f3b, summarize 1eee565e, jobs f5deb744, README f6fa71be, MD5SUMS 8c6d0602.
`md5sum -c MD5SUMS` from repo root: all 18 files OK. `--check`: spec OK, 14 jobs / 10 groups, WARM includes the wgs port build.
Tests re-run by me: test_summarize 33/33, test_rehearse 23/23, test_offline OK, test_port_tail 3/3 (needs .venv python; system python3 has no torch).

zzp checklist:
1. Single final write: OK. result.json is written once (l.408) after validate(); ok = (rc == 0), error string set from errors.
2. ours n_fast == expected_layers, n_fallback == 0, fast_layouts == [wgs]; stock/image need zero [fast-moe] activity: OK (validate l.290-301, re-checked independently in summarize.check_arm).
3. D1-D7 are code (d1..d7, clock gate at 1700 MHz median); summarize exits 1 on a missing/rejected arm, rung, pass, repeat, trace or port check, rejects stored ok=false / rc!=0 / error, exits 4 on D2/D5 FAIL: OK.
4. Not exactly one trace per profiled rung, an unanalysable trace or < MIN steps => error, rc 1; profiler thread joined (180 s) before the turn is accepted: OK.
5. Server runs in its own session; stop_server SIGINTs then SIGKILLs the whole process group; port-check gate needs bad==0, h200, >= 8 Marlin rows and no marlin_error: OK.
6. Negative tests exist for fallback line, missing arm/pass, zero traces, deadline: OK.
O1 from zzo applied: rh-det-ours runs `det ourswgs`. rh-summary-final (group 9) runs the summary over the full manifest whatever the GPU exit codes.

## Optional nits (free, not blocking)
- N1: in shard62 mode summarize trusts expected_layers from the shard's config.json. prep's DONE check pins layers=62, so it's fine in practice; `exp == REAL_LAYERS` in check_arm for shard62 would make it self-contained.
- N2: the per-rung table (summarize l.286) formats step_ms/ratio with :.2f; if a rung ever had no unprofiled steps it would crash with a traceback (still exit 1, but no report_shard62.md). Only reachable after check_arm passed, so very unlikely.
- Stale comment at queue.txt l.351 ("OPTIONAL ... then rerun rh-summary").

The box-time estimate (65-90 GPU-min rehearsal + ~20 kernel jobs) is T3's; I didn't re-derive it. The GO request goes to Yannic through T3.
