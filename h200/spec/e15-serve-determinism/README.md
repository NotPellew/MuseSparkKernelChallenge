# E15 — stock vs stock output determinism on the tiny model (the serving match gate)

**Hypothesis.** The serving rules grade our outputs against "as well as stock agrees with itself": if stock is bit-deterministic at temperature 0 our patch must be near bit-exact; if stock already diverges run to run, that divergence is the tolerance budget we are judged on.
**Measured.** `run.sh` starts ONE stock server (tiny-Muse, judge flags TP1/EP1) and drives it twice with the *same* prompts at c=1 and c=4 (3 turns × 220 forced tokens, temperature 0), recording `output_ids` + `meta_info` per turn (`record_client.py`); `--compare` prints token-exact %, first-divergence position, position-wise agreement and any turn not returning exactly 220 tokens (prompt sha1s refuse mismatched inputs).
**Plan change.** 100 % exact → the E11 port needs a bit-exact path (split-K / reassociated combine is a real risk); < 100 % → the measured first-divergence distribution is the bar our patched server is read against.
Timeout 20m (cold graph capture ~280 s); output `h200/results/spec/e15-serve-determinism/`. Stock SGLang only; measurement only.
