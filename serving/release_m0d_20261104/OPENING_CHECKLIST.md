# Opening checklist for T3: first `okc serve check` of release M0d

Written 2026-11-04 04:14 UTC (after `date -u`) by the packaging sub-agent. This is a procedure and a decision tree; it promises no fix.
Nothing in it was run: no `okc serve check`/`submit`, no `okc submit`/`check`, no box. Labels: MEASURED (receipt), CLAIMED (basis).
What `okc` prints is INFERRED from `okc serve help ...` and `strings` on okc 0.7.1 and from `serving/PORT_PLAN_moe.md:286-294`; it is not a documented schema. Read the real output before trusting any field name below.

## Date correction (T3, 2026-11-05 19:48 UTC; read this before everything else)

The opening time in this file is out of date. The serving track opens **2026-11-10 9 am PT = 17:00 UTC = 18:00 CET** (organizers' news entry of 2026-11-03 15:45 PT; `GET /api/v1/serving` `tracks.serving.opens`). Submissions get a 409 until then. The organizers also changed the rules after this file was written: patch limit 400 KB, patches judged as PRs maintainers could accept, private board. `RULES_CHECK.md` was written against the old text and has to be redone before any check of these bytes. See `dev/kb/serving.md`, section "2026-11-05: organizers' changes we had missed".

## Agreement-probe addendum (T3, 2026-11-04T17:00:26Z; read this first)

Yannic approved one unscored check of these exact bytes **as an agreement probe only**, after the real-weight probe found that frozen M0d falls back to stock on 9 of 32 sampled (layer, rank) items (`serving/m0_20261104_realprobe/DIAGNOSIS_fallback.md`). The known blocker does not stop this check. Below, read every statement about M0d with that in mind:

- The run is a mixture of about 80 % M0d and 20 % stock (CLAIMED). With a per-layer all-reduce most layers are likely to have a stock rank, so **the result says nothing about M0d's speed**. Do not apply the "gain under 5 % is suspect" test in section 3 as a verdict; low speed is expected here.
- A failed agreement result is a strong warning. A pass proves less, because stock makes up the rest of the mixture.
- Run it once. No retry of these bytes. A scored run of these bytes is not planned and would need a separate OK from Yannic.

## 0. Hard limits (state them to Yannic when asking for any action)

- **Opening: 2026-11-05 12:00 PT = 20:00 UTC** (`dev/kb/serving.md` section 1). Do not run anything before it (`date -u`).
- **Quota: 3 checks and 1 scored run per day, reset 00:00 UTC** (`serving/RULES.md:15`). On Nov 5 only 4 UTC hours remain after opening; the next day's quota starts at 00:00 UTC (01:00 CET Nov 6).
  A scored run can cross the reset; which day is charged is UNKNOWN until the service says.
- **No re-rolls.** okc has a duplicate rule ("the same code already ran; its result stands", string in the binary), and AGENTS.md forbids renamed copies for another draw. Each check is spent on a **distinct, justified artifact**.
- **A c=16 pass is not proof of c = 1, 4, 32.** A check runs the c=16 rung only: 1 rep, 2 conversations per slot, 8 rescore conversations, 35-minute deadline (`serving/RECON_2026-10-27.md:56-57`, CLAIMED from the live API of 2026-10-27). TTFT and agreement at c = 1/4/32 are untested by it.
- **The scored run needs Yannic's separate, explicit OK.** `okc withdraw` only with his explicit OK.
- A scored run needs a passing check of the same md5 first (AGENTS.md); submit the exact checked bytes, never cumulative or edited ones.

## 1. Before the command

1. `date -u` is at or after 2026-11-05 20:00 UTC. T3's working directory: `/home/yannic/Documents/Repos/MuseSparkKernelChallenge`.
2. **Reassert the md5** (stop on any difference):
   ```
   md5sum serving/release_m0d_20261104/patch.diff     # must be d3dc7926f67935872d8a0234ffd25c6b
   wc -c  serving/release_m0d_20261104/patch.diff     # must be 229966
   sha256sum serving/release_m0d_20261104/patch.diff  # must be d14cf52b514976e647e96d956449d76e58672f77b44c67b6d792f3c3e68651a7
   python3 -I serving/tools/check_patch.py serving/release_m0d_20261104/patch.diff   # must say CLEAN
   ```
   Optional full re-check (CPU, read-only on `serving/sglang`): `bash serving/release_m0d_20261104/receipts/check_a_apply.sh` (applies to a clean export of a55ab7d5 in /tmp; expect `check rc=0`, `apply rc=0`, module md5 36e9d2b9).
3. **Never** use `serving/patch.diff` (deliberately 0 bytes) and **never** run `okc serve diff` in `serving/sglang` (its working tree holds an older overlay; `receipts/info_sglang_worktree.log`).
4. **Confirm the remaining quota** (read-only; neither command was run here, and whether serving quota is printed is UNKNOWN): `okc serve jobs` (your serving runs; confirm no check was already spent today), `okc problems --json` (shows today's limits for the kernel problems; the serving row, if any, is a bonus), `okc serve status` with no job (says "whether you go first": scored runs go ahead of checks in the queue). If okc prints "out of date", `okc update` first, then re-read the help. The token is `OKC_TOKEN` or the signed-in session: never print, copy or log it.
5. Ask Yannic for the explicit go for **check 1 of this md5** and record his answer. Remind him: one check at c=16; a pass leaves other rungs open; exact-token agreement with stock is the largest unknown (M0d differs from stock numerically: worst batch rel L2 1.0260e-3, lowest bit share 0.930420, `h200/results/m0qual_20261104T001640Z/OPERATOR_REPORT.md`).

## 2. The command

```
okc serve check serving/release_m0d_20261104/patch.diff --no-wait
```
(`okc serve help check`: "check a patch on one short rung, unscored; --no-wait return once it's submitted".) Run it **once**. Copy the printed job id and the UTC time into the session notes. If it errors before submitting (static-check rejection, apply failure, usage), stop and read the message: whether such a failure is charged is UNKNOWN, and a blind retry could waste the next one. Then:
```
okc serve status <job> --wait --json      # follows the run to the end; JSON is the whole result
```
(`okc serve help status`: "show a run's result, or whether you go first; --wait follow the run until it finishes; --json print JSON".) Save the raw JSON to a new file, for example `serving/release_m0d_20261104/results/check1_<job>_<utc>.json`, without touching the frozen files. Expect a queue delay (scored runs of others go first) and up to the 35-minute deadline (CLAIMED) after the start.

## 3. How to read the result

Fields to look for (names are leads from `serving/PORT_PLAN_moe.md:288-289` and strings in the okc binary, UNVERIFIED): `result_status`, `tests_passed` / "N/M passed", `disqualified_reason`, `short_outputs` (requests without exactly 220 tokens), `agreement`, `first_agreement_min`, `later_agreement`, `decode_kl_mean`, `prefill_kl_mean`, `ttft` / `ttft_p90_s`, `tok_s_per_gpu` and tokens/s per user, `acceptance`, `conversations`, any queue or error text. Use the real schema.

- **Never report a green check if it may have run stock.** M0d falls back to stock Marlin quietly per layer (and for the whole process after a build failure or a deadline miss), with only a log warning (`MANIFEST.md` F3, F4). Compare the c=16 speed with the team's expectation: if the gain in per-user token rate or step time is below about 5 % (the team's "clear gain" rule in `dev/research/FINAL_PUSH_20261102/SERVING_PLAN_20261103.md`; stock spread at c=16 was 0.68 %, `serving/RECON_2026-10-27.md`), treat it as suspect for fallback, not as a slow kernel. For scale, CLAIMED (derived): the MoE is about 47 % of the EP8-corrected c=16 step (`dev/kb/serving.md`) and the MEASURED op ratio m0d/stock at T=128 is 0.367, so a working fast path should be worth tens of percent of the step; but the op ratios came from the box's synthetic routing, not EP8 density, so do not hold the result to a precise number. A gain above 5 % does not prove coverage either: some layers or ranks can be fast and others stock, and there is no cross-rank vote (`REVIEW_sol.md` R1, `REVIEW_kimi.md` K3). Only per-rank logs showing 60 fast-path lines and no fallback warning count as positive evidence, and those lines carry an expert offset, not a layer number.
- Look for any server-log excerpt in the result. Fast-path layers log `[fast-moe m0d] experts@<offset>: fast path, ...`; fallbacks log `stock Marlin (<reason>)`. Whether okc exposes logs is UNKNOWN.
- Agreement is self-calibrated against stock's own disagreement (`serving/RECON_2026-10-27.md` section 1.3), so a bare number is not a verdict: read the pass/fail the service attaches.

## 4. Decision tree (one branch per outcome)

For each branch: what the result would tell you, what it would not, and the next action. No fix is promised.

### A. The check passes (status pass, 220 tokens everywhere, agreement passes, TTFT within 2x)

| | |
|---|---|
| Evidence it gives | The patched server met the output bar, the 220-token property and TTFT at c=16 on real weights, TP8/EP8, real NCCL and DFLASH. This is evidence about **M0d** only if the fast path is shown to have run (section 3); otherwise it may describe stock fallback. |
| Does not prove | c = 1, 4, 32; run-to-run stability of agreement; absence of rare races (check results never prove race-freedom, `AGENTS.md` Evidence); that the fast path covered all 60 layers unless a speed gain or log shows it. |
| Next action | (1) Apply the speed test of section 3: a pass with no gain is branch A2 below. (2) With a visible gain: **ask Yannic for the scored run (needs his separate OK)**, naming the risks: other rungs untested, scored run = whole node up to 90 minutes, may cross the 00:00 UTC reset, 1 per day. (3) Before it: two clean different-vendor reviews of this exact release (still to come) and the md5 reasserted immediately before `okc serve submit` with the same release path. (4) Do not spend checks 2 and 3 for comfort; there is no obligation to. |
| A2. Passes but no clear gain | Suspect silent fallback (F3/F4) or a smaller MoE share than assumed. Do not submit. Evidence needed first: any log or profile the result exposes; otherwise an explicit decision by Yannic whether to spend check 2 on a distinct artifact that makes fast-path coverage observable, which would be new code (new review, new md5). |

### B. Output mismatch against stock (agreement below the bar, or `short_outputs` > 0 with otherwise healthy serving)

| | |
|---|---|
| Evidence it gives | Which agreement field fails (first turn vs later turns), the size of the KL (`decode_kl_mean`, `prefill_kl_mean`) and how many conversations flipped. A failure in `prefill_kl_mean` points at the prefill chunks (T up to 16,384 through 384-token kernel chunks); in decode-only fields at the verify shapes (T = 8c). Healthy TTFT and 220 tokens with a failing agreement is a hypothesis that the numeric difference is what the bar rejects: stock fallback, a mixed fast/stock state and unrelated serving behaviour are not excluded by it. |
| Does not prove | That M0d is wrong rather than merely different: stock is not bit-repeatable at T >= 16 (MEASURED), and the bar is calibrated on stock's own disagreement. It does not say which layer or shape caused the divergence. |
| Next action | Stop: no identical resubmission (duplicate rule; no re-rolls). Return the numbers to T3 and Yannic. **There is no candidate closer to stock in the tree**: M0c is not bit-repeatable (it failed the T8 chain test), M0b/M0 are further from stock, and the stock-math fallback "E0" was planned but not built (`dev/kb/serving.md` section 7). Options for Yannic to choose, each needing new code, review and a distinct check: hold the scored run and work other lanes; or a reviewed variant that limits the fast path (for example to a subset of layers or shapes), which is new design work. State this; do not promise it works. |

### C. TTFT above 2x stock's

| | |
|---|---|
| Evidence it gives | The rung's TTFT versus stock's on the same node, and whether first-turn TTFT (very long first prompts, 6.5 s to 192 s in `serving/RECON_2026-10-27.md` section 1.5) or later turns break the bound. |
| Does not prove | A kernel cause. MEASURED op time at prefill-sized T is not slower than stock (m0d/stock T1024 0.715, T16384 about 1.0007 diagnostic only), but those are synthetic, single-GPU numbers without EP8 route density, real graph buckets or full prefill in the real server, so MoE op time is **not** excluded. Other candidates are startup or first-request effects, the per-layer self-test or build cost leaking into serving, scratch contention under concurrent prefill and decode, or a node effect. All UNKNOWN until the result shows more. |
| Next action | Stop; no re-roll. Check whether TTFT is high only for the first requests (warm-up) or throughout. Hand the evidence to T3 and Yannic; a TTFT fix is a new artifact (new review and check). Note the rule "one MoE layout per layer" means a stock-prefill/fast-decode split is not available without a second bank. |

### D. Startup or build failure (rejected by static checks, patch does not apply, server never healthy, build error)

| | |
|---|---|
| Evidence it gives | Where it stopped. (1) "rejected by the static checks": compare with `check_patch.py` (CLEAN locally) and the format notes F1 and F2 (file order, bare hunk headers, trailing whitespace; `receipts/check_b_format.log`). (2) Apply failure: base mismatch or strict whitespace mode (F2). (3) Server error before health: an import error, a CUDA or OOM error at weight load, or a fast-path build failure. A build failure alone does not fail startup (the layers fall to stock, F3/F4); the server dying does. (4) Exit code 70 or "a startup call is still blocked" means the hang watchdog fired (`muse_spark_fast_moe.py:3748-3754`). |
| Does not prove | That the kernel is wrong. Startup itself runs CUDA kernels (repack, self-test) and graph warm-up can fail before health, so read the exact traceback rather than assuming no kernel ran. It does not prove a deployment problem is ours rather than the judge's. |
| Next action | Read the exact message; do not retry the same bytes. Report to T3 with the text. A repair is a new artifact (new md5, review, and a distinct check); the frozen patch must not be edited. F2 or F1 repairs would be byte changes needing T3's decision. |

### E. Crash or timeout during the run

| | |
|---|---|
| Evidence it gives | Whether the run died at startup (35-minute deadline hit before the sweep: build about 2 minutes, 60 prepares about 35 s, MEASURED on one GPU, plus the checkpoint load and graph capture), mid-sweep (a CUDA error, illegal access or hang), or in rescoring. |
| Does not prove | A cause. The box exercised queued CUDA-graph replays (28,000 queued + 2,000 mixed + 308 prefill, all clean) and 60-layer chains, but on one GPU with synthetic weights, no NCCL and no concurrent streams of the real server. A hang or illegal access under real load (cooperative launch, scratch shared by all layers, CUDA-graph buckets, chunked prefill) is exactly what the single-GPU run cannot exclude. |
| Next action | Stop. An illegal access or hang is a failure, never an acceptable fallback (`SERVING_PLAN_20261103.md`). Return the traceback or status text to T3. Next step is a causal repair with a fresh exact artifact, or reverting the scope; do not re-roll. |

### F. Infrastructure, cancelled, aborted, or a result that fits no branch above

| | |
|---|---|
| Evidence it gives | Only what the raw response says. Several failures can also occur together, so branches B-E are not exclusive. |
| Does not prove | Anything about the patch. |
| Next action | Save the raw response, do not force it into A-E, do not retry or submit, and ask Yannic. Whether a cancelled run used a check is UNKNOWN until the service shows it. |

Corrections to sections 3 and 4 and branch F added by T3 at 2026-11-04T04:54:27Z from the two final reviews (`REVIEW_sol.md` R3, `REVIEW_kimi.md` K7).

## 5. After any outcome

1. Record: job id, UTC start/end, md5 of the checked file, the raw JSON path, which branch applied, and the remaining quota. Append the result to `dev/kb/serving.md` ("tried / do-not-retry / REVISIT") and `NOTES.md` as T3 usually does.
2. Spend the next check only on a distinct justified artifact. Keep the checked passing diff available; never submit unchecked cumulative bytes.
3. Keep this directory untouched; put new material in a new directory.
