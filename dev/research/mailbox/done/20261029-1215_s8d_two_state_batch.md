# stack8d two-state batch: 9 #HOLD lines at the END of h200/next_window/queue.txt, 11:15 UTC 10-29

Files (md5): cand_stack8d.py 3f6bb41c (make_stack8d.py 04502054; D1 rw8 only with O1 on, D2 judge-derived O1 tolerances:
out < 2.0e-2, update s2 - a2 s1 < 2.5e-2, weights vs fp64 < 2e-3; D3 a [path] line in prepare's log); lab force copies
repro/s8d_o1on.py 9b801f88 / repro/s8d_o1off.py f1c11c06 (make_force.py 95e49aa7: st["o1_ok"] forced after the check,
before the [path] line; Python only, same builds); repro/judge_soak.py 1966f31a; s8d_jobs.sh 1bf3065e.
judge_soak: K=8 fresh inputs per shape, random order; each rep = input copy -> 64 MB L2 flush -> graph replay -> output
copy into a per-rep ring; sync mode checks after every rep, b2b mode queues the whole loop with NO host sync and checks
every rep afterwards; checks = reference.check_routing (fp64 biased scores per input) + outputs vs eager (2e-2, else the
full reference check).
Jobs: ON: gate (+ soaks), judge 1000 x {d1 s, d1 f, v1 s, v1 f} sync + b2b, b2b v1 full 3000, synccheck sk2_kernel +
moe_fused T 1..16. OFF: gate, judge 1000 sync + b2b, synccheck. DEFAULT: gate (its [path] must say O1 ON), A/B + A/A vs
v2bw4 (CI low end must clear 1 %). racecheck omitted: unusable on the sk2 TMA / mbarrier ring (0612: floods hazards in
the unchanged qkv8 instance, then CUDA_ERROR_ILLEGAL_ADDRESS under instrumentation).
Localwarm: rw8e_ pushed + staged (stack/ext_cache).
