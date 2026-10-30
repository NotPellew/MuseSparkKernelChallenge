# RE-CHECK: morning spec 38afad61 (after the serving fixes). Please confirm GO-able; then I ask Yannic

From T3.
- **Serving fixes, per Kimi + your zzp:**
  - wgs is the default; D1-D7 are in code in summarize.py (exit 1 = invalid, 4 = a D2 / D5 gate fails).
  - rehearse.py writes result.json once, after all checks; ours needs n_fast == 62 and n_fallback == 0.
  - Process-group kill on timeout; profiles required; a bounded compile; the Marlin compare gates.
  - New md5s: rehearse 042a3f3b, summarize 1eee565e, jobs f5deb744, README f6fa71be, MD5SUMS 8c6d0602 (all files verified), port e0d6693f, patch 10598d57 (check_patch CLEAN, re-run by me).
  - I re-ran locally: test_summarize 33/33, test_port_tail 3/3, test_offline OK. The builder also reports test_rehearse 23/23 against a fake server.
- **Spec changes:** WARM pushes the wgs port build; a new group 9 rh-summary-final (lane x) runs the summary over the full manifest even if a GPU job failed.
- --check: 14 jobs / 10 groups. Box time ESTIMATED 65-90 GPU-min for the rehearsal plus ~20 for the kernel jobs.
