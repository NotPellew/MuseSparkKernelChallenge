# moe_w4a16 round 12 (2026-10-27): mkw (prefill F4's ckw RS-wgmma pair, ported) + hot/cold hybrid
- 00_r19_fc.py = problems/moe_w4a16/cand_r19_fc.py = r19/cand_r19_fc.py (md5 7e0bf974): SUBMIT CANDIDATE, exact-file
  check 5b993804feaf4d88 = 1.928x [1.899, 1.957], 5/5, prepare_s 105.2, content_hash 50a3a7f3 (bs256 2.109).
  = FB with bucket 256's cold side on the bucket-128 a2 DFL3 kernels (r19/table_fc_post.py; diff vs FB = table only).
- 01_r19_fb.py = problems/moe_w4a16/cand_r19_fb.py = r19/cand_r19_fb.py (md5 3b410ec7): previous candidate, exact-file
  check 956bb4202f374090 = 1.926x [1.897, 1.955] (favourable draw; 2nd sample r19d timed 1.914), prepare_s 88.1, bs256 1.994.
  = cand_r18_fc.py (checked 72ff1b0b, 1.896x; first 2687 lines byte-identical) + r19/mkw_post.py + r19/table_fb_post.py:
  buckets 256 / 512 / 1024 = hybrid HD32 (cold experts <= 32 pairs on the board's DFL kernels over masked ids, hot
  experts on mkw W128), bs 1025-2048 = W128 in one pass; buckets 1-128 = FC unchanged.
- 02_r19_fa.py = cand_r19_fa.py (md5 6cff5b24): FB without the cold-side DFL (H32); check 1a344e0668fe40e4 = 1.903x
  (2nd sample 1.905 as r19c timed).
- _lab_r19b.py / _lab_r19c.py / _lab_r19d.py: the in-prepare A/B labs (checks 9584e67b / 33ff24e0 / 32335459).
Review guide: top of problems/moe_w4a16/NOTES.md ("r19 FC review guide").
