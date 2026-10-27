# decode_layer round 11 (2026-10-26 08:08 -> ~13:00 UTC; checks only, never submitted)
Board decode_layer = cand_o8a_frozen.py 1.686x. Details + review guide: problems/decode_layer/NOTES.md (top).

CHECKED (exact file, content_hash MATCH):
- 10_cand_o10f_frozen_CHECKED_1.724.py = problems/decode_layer/cand_o10f_frozen.py (md5 ef09f708).
  R11-2 8c369cc445424552: 1.7238x [1.698, 1.750], 13/13, prepare_s 188.2 s (slow node). BEST PLAIN FILE.
  = o9i + attention r10 (merge_t / TU merge_tu / sliding WV9) + MoE r17_fe DFL dataflow + the o9j prepare budget
  (Kimi o9i BLOCKER fix: admission for every build / a9 check / warm-up bucket, mandatory board-route builds first)
  + LAB13 winners (MS DF off at bucket 16, T32 on the MS table's DFL entry).
  Paired vs o9i O9-11 (1.7146): x1.005 (v16f +3.7%, v32s +6.3%, v32f +7.0%; T1/T8 inside the draw).
- 90_cand_o10f_cz_CHECKED_1.745.py = cand_o10f_cz_frozen.py (md5 7990f973) = make_cz9.py + cz_guard_o9j.py on o10f
  (lossless 12-bit lskc pooler/qkv at T1/T8/T16 + unpooler T16; window guard; cz admitted by the same budget rule).
  R11-3 36c107142f704df7: 1.7449x [1.719, 1.771], 13/13, prepare_s 178.0 s (fast node), all 7 cz configs adopted.
  Twin pair vs R11-2: cz shapes x1.0198, unchanged x1.0048. Pooled over 3 twin pairs: cz shapes x1.015, unchanged
  x1.001 -> cz ~+0.7% overall (d1s/d1f +2..+5% in 3/3 pairs). Compression approved by Yannic 10-26 "if it measures
  faster": it does (paired), modestly -> RECOMMENDED over plain. (An exact-file resample is impossible: the judge
  returns "duplicate" for byte-identical files.) On nodes >= ~1.1x slower than the slow class cz is not admitted and
  the file runs as plain o10f.
- _lab13_o10e_CHECKED_1.724_CHECK_ONLY.py = o10/cand_o10e_lab13.py, R11-1 ba9cba4a5f0c49c3 1.7244x (o10e sample +
  in-prepare A/B). Not a submit candidate.

Prepare-budget proof: failure_injection_table.md (budget_sim_o11.py + run_o11_sims.sh, local only; 33 runs, every
test case passes): max 243.6 s at x1.15 slow-node build times (<= 270 required), max 274.1 s at x1.30 (< 300).

Recipes (from problems/decode_layer): o11/make_o10f.py cand_o10e_frozen.py cand_o10f_frozen.py (calls
o9/make_o9j.py); python o9/make_cz9.py cand_o10f_frozen.py o8/_lab_cz2_o8c.py cand_o10f_cz_frozen.py;
python o9/cz_guard_o9j.py cand_o10f_cz_frozen.py. The chain from cand_o9i_frozen.py reproduces both byte-exact.

Local gate (problems/decode_layer/o11/gate/): tests/scored/nearby eager + graph ALL OK; judge-like stress 960 replays
0 bad; DFSLOW / NOPOLL sensitivity as designed; racecheck / memcheck moe 0 hazards / 0 device errors; cz twin tests +
nearby ALL OK. One pre-existing routing-tolerance edge (batch 32, ctx 2000, full, kv_scale 1/64, 1 seed in 30): same
failure in o10f, o10e, o9i and the board o8a; caused by C1's E4M3 query rounding vs the fixed 0.03 keep tolerance.
