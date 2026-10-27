# moe.tournament_sat_hyb

speedup vs SGLang: baseline column says where the SGLang time came from (paired = same process, cached = this session's P1 run, standin = the judge's okc profile). vs incumbent: load-weighted incumbent time / candidate time, same session (unpaired). Only a paired duel confirms a win.

| rank | candidate | status | speedup vs SGLang | baseline | vs incumbent | tests | note |
|---|---|---|---|---|---|---|---|
| 1 | cand_tune3_frozen_bf16nw.296cb762 | ok | 0.5003 | standin | 1.0 |  | reused P1 calibration moe.calib.sat_bf16nw (same file sha256, all shapes) |
| 2 | 10_hyb_r6_c6big | ok | 0.4963 | standin | 0.992 | 5/5 |  |
