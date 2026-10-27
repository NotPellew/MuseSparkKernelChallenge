# Pinned attention_decode candidates (snapshots; the track dir problems/attention_decode/ is never edited)

Built 2026-10-23 23:45 UTC. Tournaments pick up `[0-9]*.py` in name order; `_*.py` are used only by explicit
manifest entries (experiments/attention_decode.py). All three pass locally: test_frozen.py routing (scored shapes
resolve to the table), test_r2.py --force none --set all (39 shapes, FA3 mocked incl. the 128-dim view), the replica
(tests 16/16 on the 5070 Ti without FA3).

| file | what / how built | sha256 | judge |
|---|---|---|---|
| 10_r2c_frozen.py | `freeze2.py cand_r2c.py profiles/cand_r2c_lab.ee9a0a2f45574865.log` (check C's [table] + [rr]; r2c kernels = r2b latency fixes + decv). cand_r2c.py sha 443c4e84... (= cand_r2c_lab.py minus the LAB section, plus RR_DEFAULT; C1 CUDA source identical: b16077d1...) | 1dd31c9ad6b23369297f01d79de321d1c112d2276de9f7aef8e47fab644792d3 | never run; TUNE form ee9a0a2f = 1.568x [1.544, 1.591] |
| 20_r2a_frozen.py | byte copy of problems/attention_decode/cand_r2a_frozen.py (freeze2 of check A's table) | 50912a0147e9b954b3f3fde126a5db51d4b9bf223337f71a9f58e842da9a98aa | check 8eb3f8034dbb426f queued (content_hash MATCH); TUNE form b1c44eac = 1.550x |
| _v_r2c_mix.py | `freeze2.py cand_r2c.py <check C log> --override 'sB32L1=c1/c256/st2/g16/k0' --rr-all 2` = 10_r2c_frozen with RoPE mode 2 everywhere and d32-sliding chunk 256 (r2a's judge winner, 17.36 us vs r2c's 18.60) | 7b802d5b553665222ccff0f5441b52adc3a726baf3186abfb354f776b825524d | variant, Saturday S2 only |

Sources: freeze2.py sha b7d25a89..., check C log sha 97c69e57...

`_build_f2.sh` builds `05_r2d_frozen.py` from check 6a246b9cfc5f4113's log (cand_r2d.py = r2c kernels + a re-based
sweep) once it returns, runs the same local checks and appends a row here. Rows below are appended by it.

| file | built from | sha256 | note |
|---|---|---|---|
