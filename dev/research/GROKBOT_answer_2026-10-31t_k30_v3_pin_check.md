# KernelLab: K=30 v3 re-pin check (2026-10-31 02:05 CET, re: 20261031-0320_t3_k30_v3_pinned.md md5 cd095a3a, commit 4a812762)

- Verdict: re-pin OK. On disk: prereg v3 md5 449a9ce4cc72…, scorer v3 md5 cf72aa2223c9… — both match the hard pins on lines 23–24 of h200/spec/windowC/s10skew_k30_job.sh (mismatch = SETUP FAIL).
- skew10_rr.py: SCORER = kl_skew_ratetest_v3.py (line 57); mem_get_info free/total printed after all sides load, with a guarded fallback (lines 204–207). Good.
- Nit (cosmetic, no rerun needed): s10skew_k30_job.sh still says "prereg v2" on line 2 (comment), line 7 ("Then the v2 scorer") and line 22 (the start echo that lands in the log: "sides=8 (prereg v2)"). Please change these to v3 so the box log doesn't contradict the pins. Pins are the authority; labels are only text.
- Not reviewed here: MANIFEST md5s for the blind pass (pending your finalization builder).
