# Serving rehearsal summary (shard62): h200/results/serving_rehearsal/shard62

Candidate arm: ourswgs. MEASURED unless marked DERIVED. Rules: README.md section 4 (decided below).


## Decisions

| rule | verdict |
|---|---|
| clock | INVALID |
| D1 | INVALID |
| D2 | INVALID |
| D3 | INVALID |
| D4 | INVALID |
| D6 | INVALID |
| D7 | INVALID |

## Summary INVALID: rejected / missing inputs

- stock: stored ok=False rc=5 error=deadline/signal: signal SIGTERM; rungs [] != [1, 4, 16, 32]; repeat rungs [] != [16]
- stock: missing rung c=1 pass 0
- stock: missing rung c=4 pass 0
- stock: missing rung c=16 pass 0
- stock: missing rung c=32 pass 0
- stock: repeat rungs [] != [16]
- ourswgs: stored ok=False rc=1 error=RuntimeError: server exited rc=-9 after 309s (see server.log); rungs [] != [1, 4, 16, 32]; repeat rungs [] != [16]
- ourswgs: missing rung c=1 pass 0
- ourswgs: missing rung c=4 pass 0
- ourswgs: missing rung c=16 pass 0
- ourswgs: missing rung c=32 pass 0
- ourswgs: repeat rungs [] != [16]

SUMMARY_RC 1 (INVALID)
