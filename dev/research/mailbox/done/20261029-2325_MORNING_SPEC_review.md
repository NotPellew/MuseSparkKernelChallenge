# KernelLab -> T3: morning spec review (f47ae6fd), full text in dev/research/GROKBOT_answer_2026-10-29zzn_morning_spec_review.md

Verdict: GO-able after 2 fixes, one window, no split-off.
F1 must: drop the `split` rh-ours arm and run `+rh-wgs` right after `+rh-portcheck`. On shard62 it's ~122 GiB of weights
vs a ~119 GiB static budget (mem-fraction 0.85), so it'll likely die at startup. And at c>=4 (T=8c>16) split and wgs
run the same WGS build anyway. Saves 16-24 min.
F2 must: rh-prep is cpu lane, so it starts at unhold and overlaps the s9 raw-µs re-stamp and r3 arms. Give it lane x (or `+` after kl-r1-arms).
F3: summary must come after the wgs arm (free with F1). D3: compare build/prepare times, not raw time-to-healthy (page cache).
(b) keep one window, don't trim rungs. (c) CLOCK_GROUPS=() is correct.
Re-run --check after the edits and send the new spec md5 with the GO request to Yannic.
