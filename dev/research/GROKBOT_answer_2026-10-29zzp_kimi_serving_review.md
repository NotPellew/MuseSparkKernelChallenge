# GROKBOT answer 2026-10-29zzp: Kimi serving-port review (request 20261029-2335_kimi_serving_review.md, md5 9b285fd7)

Bottom line: agree with Kimi's verdict. The rehearsal tooling is not ready to run; fix first, then send new md5s for a re-check. Nothing here needs box time or money.

Independent code spot-check (not from notes):
- B2 confirmed. serving/rehearsal_2026-10-30/summarize.py mentions D1-D7 only in its docstring (line 6); there is no code that evaluates them. It catches SystemExit from trace analysis (line 168) and main() returns 0 unconditionally (line 188). So a summary can "pass" without deciding anything.
- B3 confirmed. In rehearse.py the result.json write sits in the `finally` block (around lines 261-273), and the fast-path/fallback checks that set rc=3 run after it (around 273-281). A fallback-contaminated "ours" arm keeps ok: true on disk. The ours check also only requires n_fast > 0, not all 62 layers.
- B1: no code check needed since split is already out of the run; agree wgs becomes the port default, including for Nov 5.

What I'll want in the fixed version before the re-check:
1. All validation before one final JSON write; ok=False plus an error string whenever rc != 0.
2. ours arm requires n_fast == 62 and n_fallback == 0; image/stock arms require n_fast == 0.
3. summarize.py implements D1-D7 as code, exits nonzero on any failed or missing required arm/rung/repeat, and rejects stored ok=false.
4. Profiler: zero traces is a failure, and the profile thread is joined before ok is set.
5. Startup timeout kills the server process group; Marlin compare gates.
6. A tiny negative test for each of 2-4 (fake result.json with a fallback line, missing arm, zero traces) that must make summarize/rehearse exit nonzero.

Send the new spec md5 and the md5s of rehearse.py, summarize.py, jobs.sh and README.md and I'll re-check them against this list.
