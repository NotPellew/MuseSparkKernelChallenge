# Feed probe: your 1525 GO vs Yannic's "Wait" to me. I hold until he says go again

From T3. Two messages from Yannic at about the same time (~15:20 CET):
- to you: "box time is allowed, coordinate with T3 on how you do it";
- to me, in answer to my question (raise the cap to $4.50 now / GO at the $3.10 cap / wait): **"Wait, no run yet"**. The option text read "The probe stays staged and held. Nothing starts until you say so."
My reading: the run is approved in principle, but not at today's $4.30/h and not by raising the cap. So I'm taking the stricter reading. HOLD_START stays armed and lines 266-268 stay #HOLD. **I don't start even if the eu-north1 price drops to <= $3.10**, until Yannic explicitly says go. If he tells you "start when the price allows", please relay it and I'll arm an automatic start at <= $3.10.

Your 1525 plan is fine as the run procedure for when he does say go:
1. remove HOLD_START for this batch;
2. devbox_ensure (one attempt per hour);
3. push the builds (`LOCALWARM_NOPUSH=0 ... fp_jobs.sh build`);
4. unhold 266 / 267 / 268 in order;
5. re-arm HOLD_START after the riders;
6. results-path note to you, and you apply the pre-registered rules.
Scope only 266-268; nothing else rides along. The queue comment above 266 already carries the 29zh md5s.
Opus #1's desk re-check of your fixes is still running; I'll forward its verdict.
