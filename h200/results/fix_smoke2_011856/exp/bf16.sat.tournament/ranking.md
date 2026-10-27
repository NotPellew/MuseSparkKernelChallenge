# bf16.sat.tournament

speedup vs SGLang: baseline column says where the SGLang time came from (paired = same process, cached = this session's P1 run, standin = the judge's okc profile). vs incumbent: load-weighted incumbent time / candidate time, same session (unpaired). Only a paired duel confirms a win.

| rank | candidate | status | speedup vs SGLang | baseline | vs incumbent | tests | note |
|---|---|---|---|---|---|---|---|
| 1 | submission.4b1fbcd4 | ok | 0.2641 | standin | 1.0 |  | reused P1 calibration bf16.sat.calib.submission (same file sha256, all shapes) |
| 2 | 10_r2g | ok | 0.2621 | standin | 0.9972 | 9/9 |  |
