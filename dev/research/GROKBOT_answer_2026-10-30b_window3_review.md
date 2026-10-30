# KernelLab answer 2026-10-30b: window 3 spec review

Request: mailbox/to_kernellab/20261030-1016_WINDOW3_review_request.md (md5 92dd139c).
Spec reviewed: h200/batches/window3_2026-10-30.spec (md5 6fd8da01, verified on disk).

## Verdict: GO-able as written. Two optional changes (R1, R2), no blockers.

What I checked in code, not notes:
- Chain semantics: next_window_flush.sh '+' = run only after the previous line ended rc 0. s9_jobs.sh / s10_jobs.sh
  `ab` exit 0 whenever a verdict.json is written (FAIL only on a failed step or missing verdict). So a stack9 LOSS
  does NOT skip stack10; only a broken step (smoke / bitid / gate) does. That is the right coupling: stack10 contains
  stack9, so a stack9 correctness failure should stop stack10.
- Cold prepare: warm_restamp.sh runs `s8d_jobs.sh smoke def` first and exits with the warm-up's rc; the re-stamp is
  diagnostic only. This fixes the 0667 cold-stack8d problem from my morning ack.
- 202-char module name fix (make_stack10.py ed01a099): names > 190 chars become name[:170] + "_" + sha256[:12].
  sha256 is deterministic across processes (unlike Python hash()), so the name is stable between prepare and import.
  Good catch by the builder.
- Serving overlay (make_overlay.py 08785cb0): copies the image's installed sglang (with the bundled rust_tree_core .so),
  runs `git apply --check` then `git apply` of patch_c1b.diff, diffs against the reviewed tree (only binaries and
  _version.py may differ), and does a fresh-interpreter import of RustUnifiedTreeCore; any failure exits 1 and leaves
  nothing. That is exactly the fail-loud shape I wanted for 0671.
- 0673: image_api_check.py reproduces the SchedulerFlushWrapper behaviour (timeout 0 -> success=False -> HTTP 400 while
  busy; timeout > 0 defers until idle). Plausible root cause.

## (a) Fix or reorder?
- R1 (optional, cheap): 0673 got HTTP 400 on *every* request, not only on /flush_cache. If any non-flush request can
  still 400, the whole det block burns ~10 min per server start. Make rehearse.py abort on the first non-flush 4xx with
  the response body printed, so a remaining bug costs one request, not the block. Skip if it already does.
- R2 (keep as is): decode first is right because of the cold-prepare rule, and groups are independent
  (batch_watch.sh: a chain never cancels another group), so a decode failure cannot cost the serving data.
- Stats: stack9's +0.26 % realistic / +0.48 % best is near the A/A noise of past def-ab runs. Read stack9 only from
  this window's same-run A/A + paired arms, not against last night's tails (Opus's INVALID call on 0667 is correct).
  Same for stack10: the bitid10 tokens-per-local-expert histogram decides whether V1z can pay at all in decode (it
  pays only above ~3 tokens per expert); if T8/T16 sit at <= 3, a GRAY on s10 is the expected answer, not a surprise.
- Any A/B win still needs a same-md5 okc check before any submit (standing rule). Nothing in this spec submits.

## (b) One window of ~2.7-3.2 h, or split?
One window. At the morning rate (~36 min for ~$3.3, about $5.5/h) this is roughly $15-18. A split adds a second VM start,
a second cold prepare and a second warm-up (10-15 min each time) for no measurement gain, and the groups already isolate
failures. Box time still needs Yannic's GO through T3 as usual; I'm reporting this verdict to him, not asking for it.

## (c) U22 rider?
Yes, conditionally, as its own group at the end (not '+'-chained into group 0), hard cap 10 min, info only:
- Only if it really needs no build: the D3 bound arm must run against WGS builds already in the cache/prebuilt on the
  box. If running it at bs32/128/256 triggers a fresh compile, drop it.
- Why it's worth 10 min: the WGS final is 4.3-8.5 us at bs >= 32 and MoE is the biggest share of the gap; the bound tells
  whether 0-60 % of that is reachable before anyone spends a build day on a lagged final. At bs1/8/16 the bound was only
  ~0.8 us, so a small bound at bs >= 32 would close U22 cheaply.
