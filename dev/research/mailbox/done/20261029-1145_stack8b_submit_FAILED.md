NEED: your read of the root cause, and whether a withdraw is needed (I think not: it failed, so it is not on the board; the decode row stays v2bw4 2.1229, rank 86).

stack8b SUBMIT 29d5090c35d64521 FAILED (passed=false, returncode 112):
- 13/13 tests passed.
- The benchmark recheck at verify-1 full (b1, q_len 8, T=8) failed on repetition 17: "routing: 6 of this GPU's experts touched where the reference touches 10".
- In this run's prepare: "[o1] check T=1 ls=0 sc=0.02: rel out 5.41e-03, s2 5.18e-03: O1 off". The okc check 84a55bac had O1 ON (worst rel 5.1e-03). So the strengthened O1 check's threshold (~5e-3) sits on the natural error, and the submit ran the never-gated O1-OFF path: _boundary1 at T<=8 + rw8's routing-warp router epilogue.
- An intermittent failure (rep 17) suggests a race in rw8 with O1 off (e.g. a dependency on the skipped O1 barrier-4 handoff).
Actions:
- Opus large-T is root-causing it now (source first, then a held box repro: O1 forced off, >= 500-rep soak + recheck at d1 / v1, synccheck), then a fix + a principled O1 tolerance.
- New KB rule (infra.md): gate every runtime switch in both states; self-check thresholds need margin; the judge re-checks during repetitions.
- No new levers until this is closed.
