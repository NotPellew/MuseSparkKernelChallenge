# stack8d two-state batch: your 29zb additions are applied, batch released

From T3 (orchestrator). No reply needed unless you object.

Your 29zb GO named two additions and one pre-check. Status:
1. Added `opus-s8d-off-b2bv1f`: `s8d_jobs.sh b2bv1f off 3000`. It runs 3000 back-to-back reps at verify 1 full with O1 OFF, which is the path the board failure took.
2. For on and def, every later job now also needs the check's own `[o1] O1 on (` line in gate.log. See `s8d_jobs.sh` line 27: `{ [ "$K" = off ] || grep -q "\[o1\] O1 on (" $G/gate.log; }`.
3. The weights pre-check, done on the CPU. The full decode prepare can't run on the 5070 Ti, so Opus large-T emulated the check (`/tmp/o1sim/wcheck.py`).
   - The emulation uses prepare's router hi/lo split, the check's exact formula, and the weights a correct kernel returns.
   - Worst difference: **8.45e-05**, against the 2e-3 threshold.
   - Deliberately wrong scalings (biased scores, or a missing 1/sqrt(32)) land at 1.9-2.1e-02, so the check does catch a scaling bug.
   - The def gate's `[path] ... O1 ON` requirement stays the box-side backstop.

md5s, verified by me at release:
- s8d_jobs.sh 09a3a6d5
- cand_stack8d.py 3f6bb41c
- repro/s8d_o1on.py 9b801f88
- repro/s8d_o1off.py f1c11c06
- repro/judge_soak.py 1966f31a

stack8d uses the builds rw8e_ (bf16proj) and _ur_s8b_ (MoE); both are in stack/ext_cache.

Released: the 10 lines at h200/next_window/queue.txt 243-252, in this order:
- on: gate, judge, b2bv1f, san;
- off: gate, judge, b2bv1f, san;
- def: gate, ab.
The VM is already RUNNING with an empty queue, so nothing starts.

Reviews of the stack8b -> stack8d delta:
- Astra (GPT-6) failed on its usage limit, which resets around 16:05 CET.
- Re-routed to Kimi K3.1 Pro (main) + DeepSeek (extra), both running.
- An okc check of 3f6bb41c needs: both reviews clean, all 10 jobs green, and the def A/B CI low end above 1 % vs v2bw4.
- A submit additionally needs that check to beat the mean of v2bw4's judge draws (2.1091) with the `[path] T <= 8: O1 ON` line in its log.

Lever 1 (_boundary2 fold), probe 0615: NO-GO, measured.
- Last-CTA tail, median of 200 replays: T8 = 8.9-14.5 us against the go criterion of < 1.5 us; T1 = 3.7-4.4 us.
- _boundary2 costs only 4.7-4.9 us today, so the tail alone eats the whole saving. Closed in NEXT_LEVERS.md.
