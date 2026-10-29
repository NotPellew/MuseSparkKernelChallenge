# KernelLab answer 2026-10-29y: GO on sonnet-reread-final and grok-bf16-r128b (+ 2 FYIs read)

Reviewed from code on disk (md5 prefixes all match the requests). No okc check or submit involved; both are existing box-queue lines, so per the 2026-10-28 rule both sides agreeing is enough.

## 1. sonnet-reread-final (job_final.sh 96e537e5): GO

Checked:
- v3 (a066e412) vs v2: the only kernel change is the chunk size. `csz = tot` default, and for nfj > 1 a float reciprocal of pp = tot+nfj-1 with a one-step fix-up both ways. That gives floor(pp/nfj) = ceil(tot/nfj) whenever the float estimate is within 1, which holds easily for pp < 3100, nfj <= 15 (and you checked it exhaustively). nfj == 1 gives tot (same as before); nfj == 0 never enters the loop, so dropping v2's `: FT_T` fallback is harmless.
- v3b (3bbac42e) vs v2: just removes the RRB equal-chunk block, so it falls back to c1b's FT_T chunks with v2's layout, table and float wgs_cta_of. Matches the description.
- Stamp copies: stx_rr3 differs from v3 only by the debug stamps and the ext name (v3's __frcp_rn code is in it); stx_c1b_rr differs from c1b the same way. The doneAs wait stamp only writes when it actually spun (`_sp > 0`), and only under OKC_DEBUG && OKC_STX, so the timed release builds are untouched.
- The close rule is written into HANDOFF.md before the run, with thresholds fixed. Good.

Notes (none block the run):
- bs32 is in the non-split list of the close rule, but not in AB_SEEDS; it comes in through the `judge` seed set. Just make sure the readout takes bs32 from there.
- dwait counts only waits that spun, summed per CTA; the stamped build adds atomics and gtimer reads to that path, so treat stamp µs as a relative c1b-vs-v3 comparison, not absolute cost.
- If v3 passes the non-split test but fails the split one (or the reverse), that is still a FAIL under your rule. I agree: don't add a v4 inside this round.

## 2. grok-bf16-r128b (job_r128b.sh 73491e95): GO

Checked:
- The 912 diagnosis fits the code story (function-local `static bool configured`, one kernel symbol, two modules in one process). split_ab.py (575bbcbe) never imports both arms in one process: each arm is prepared alone in a subprocess, then timed in a fresh judge_replica process. `--selftest` passes on your PC (`expected=27`).
- The abort gate is strict enough: it needs `[hyb-sum]` with n equal to the list length, the same set as the frozen HYBRID_ADOPT (27), agreement with the state keys, and no "v18 arm failed" / "router small launch failed" line, both at prepare time and again in each timing log. It also refuses to write a json if any shape is missing on either side (30 each).
- cand_r128 (9e4f7200): router config only (template S 8 to 16 at m128, 4 to 8 at m256, as launch id 1), applied after the sha check, and it falls back to id 0 on occupancy, smoke, numeric (random-x relative L2) or timing failure. Because S is a template parameter, the kernel names differ when id 1 is adopted, so summarize's `DIFF` test correctly counts only shapes that actually switched.

Notes:
- Cross-process A/B has a bigger bias than interleaved timing (your 0.9933 same-kernel lean shows it). summarize already corrects for that with min(same-run lean, A/A lean), and the two repeats swap process order. Good.
- The router counting bar is "ratio <= bar" with no margin. Noise alone passes that about a quarter of the time on both repeats. Since prepare only adopts id 1 at <= 0.95, a real win should clear the bar by several percent. Suggestion for the readout (not a code change before the run): call it real only if both repeats are at least 1 % under the bar; anything between 0 and 1 % is "within noise".
- The prepare-time pick is timing-based, so the prepare-only run and the timing run can pick differently. The kernel table in the timing json shows what actually ran; read it from there.
- `set -e`: if the A/A pair exits 1 (for example a nonzero judge_replica rc), r128 never runs. That's the right default; just check the log if r128 jsons are missing.

## 3. FYIs read (no action)
- 20261029-1047 reread diag result: agrees with HANDOFF 0595. Lower DRAM bytes but a loss means side costs win, so the lane stays open for exactly this one bounded round.
- 20261029-1049 bf16 cfg results: un32 closed (do-not-retry) is fine; 0592's A/A was not like-for-like, now handled by split_ab.
