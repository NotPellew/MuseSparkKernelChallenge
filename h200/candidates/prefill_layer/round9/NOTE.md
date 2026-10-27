# prefill_layer round 9 pins (stage 1, 2026-10-24/25)

- 01_cand_r9_f2.py (sha256 ba2e8c4a...): FROZEN CANDIDATE. = cand_r8_f2 + "ck" cold-expert NVFP4 kernel pair
  (decode each weight row once per call, all of an expert's routes as mma.sync B; T2/S8 variant) at the 3012 bucket
  (hot threshold 256) and the 16K bucket (threshold 128); T=753 bucket unchanged (fx). Code identical to 02 (only
  TUNED differs). Exact-file check: pending (see problems/prefill_layer/NOTES.md, ROUND 9).
  Path samples: R9-3 7875088342154598 1.456x (ck v01 at 3012/16K; t4 1.512/1.296).
- 02_cand_r9_f1.py (sha256 cbe9d10b...): ck at all three buckets (753 thr 256 too). Check 2c241ce7d15e4378 =
  1.417x [1.396, 1.438] 5/5; t4 1.501/1.296 good, t1 1.243/1.120 low (ck at 753 not supported by the evidence).

- (2026-10-25 morning report) R9-5 921000ff885942a4 = 01_cand_r9_f2.py: **1.410x [1.389, 1.431], 5/5** (board r8_f2
  scored 1.393x); t4 1.516 / 1.304 (ck at 3012 again above the r8_f2 t4 samples 1.453-1.482), t1 1.206 / 1.162 (low
  draw; fx path unchanged), ft 1.692 / 1.694 / 1.512 / 1.425. No pre-submit review yet.
- _lab_r9_lab4.py = problems/prefill_layer/r9/cand_r9_lab4.py (byte-identical): R9-6 lab, never launched (rental entry
  prefill.nx.r9.lab4). Never submit.
