# Independent delta review R-K (Kimi), round 3: M0b qualification scripts

Review time: **2026-11-03T04:28:03Z** (`date -u` immediately before writing). Scope: the round-3 delta against `reviewed_r2/`, current source and retained receipts. I did not read the parallel Sol review. No GPU execution, compilation, installation, OKC, Git command, box operation, or child agent was used. CPU checks used `python3 -I`, the project venv with CUDA hidden, `bash -n`, `diff -r`, and `md5sum`. The only repository write is this report.

Reviewed current pins include M0b module `7af36a5da90cd6a4e7c3a1116cf182cd`, patch `6688354c97e3bca2e1c7dcb0437f6799`, `box/m0_box.py` `729c018231cf82bfd00f89084342198a`, `box/PINS.md5` `3b9e36a5669a59981a1ee50d39e5e077`, and `MD5SUMS_ALL` `8b3d01f62a27f66ea6ac5c43efd53d82`. T3's updated `box/README.md` is `5e2acc302e05fc9aacf0e96dd2ceed43`.

## Verdicts, blockers first

| Artifact | Verdict | Reason |
|---|---|---|
| **Single-H200 box batch, as shipped** | **OK TO RUN** | R2-B1 is closed: stage failures return nonzero, the strict chain stops, the summary fails closed, and the mandatory soak is part of both the stage and summary verdicts. The new stock A/A and per-case stock comparisons are useful per-layer evidence. This approves spending the reviewed box run, not a qualification or serving-admission claim. |
| **8-GPU full-depth helper** | **BLOCKED as later admission evidence** | R3-B1 below is a demonstrated false-pass: arbitrarily slow long-context requests can pass because only the pooled median TTFT is gated. The round-2 request, output, activation, and long-class coverage defects are otherwise substantially repaired. |
| **M0b module / patch** | **UNCHANGED; prior CLEAN-WITH-RISKS source verdict unchanged** | No native H200, real-weight, TP8/EP8, or full-depth result exists yet. |

The 8-GPU blocker does **not** block the separate single-GPU batch. It must be fixed before the helper's exit 0 is treated as evidence for the serving TTFT gate.

### R3-B1 — pooled median TTFT hides long-context failures

**MEASURED(source):** `box/full_depth_client.py:201-214` computes one median over all classes and turns at each concurrency and gates only that ratio. Although first/later-turn p50/p90 values are printed at `:206-210`, they are not gated. `box/full_depth_8gpu.sh:110-116` relies on this comparator for its final PASS. The serving rule is TTFT <= 2x stock at each load (`serving/RULES.md:11-15`); the recon stock table reports TTFT p90, including separate first/later-turn columns (`serving/RECON_2026-10-27.md:79-83`).

**MEASURED(CPU, this review):** I ran the real `compare()` on a complete c=1 inventory with identical text and 220 tokens per request. Baseline TTFT was 0.1 s; every long2k and long16k request in the candidate was changed to 10.0 s (**100x**). It printed `COMPARE PASS` and returned **0**, with median ratio 1.000, while its own printed first/later p90 changed from 0.100 to 10.000. This was **16 of 40 requests**. The plan gives long classes only 40% of rows at c=1/4 and 36.8% at c=16/32; long16k alone is 10% / 5.3% (`box/full_depth_client.py:40,71-74`), so the pooled median hides exactly the newly added regimes.

**Concrete fix:** gate numeric TTFT quantiles, not the formatted report. For every concurrency, require the overall rung p90 ratio <= 2 and, conservatively for this qualification workload, the p90 ratio <= 2 for every `(class, first/later-turn)` group; retain the overall and per-class median ratios as additional diagnostics or gates. Compare complete, identical key sets as now. Add a CPU regression in which only long2k/long16k TTFTs degrade by 3x and require `compare()` to return nonzero. Do not replace this with a different pooled statistic alone: a 5-10% long16k subset can remain hidden in an aggregate tail.

## Round-2 blocker closure

### R2-B1 — closed for the box batch

- **MEASURED(source):** FAIL/INVALID/CRASH map to 1/3/4 (`box/m0_box.py:84,1685-1692`). The launcher judges both exit code and JSON verdict, sets nonzero `STATUS`, and skips every later stage after the first bad stage (`box/run_m0_qual.sh:176-209`). `h200/gpu.sh:16` uses `exec flock ...`, so it preserves the container's status. The summary authenticates every requested stage and returns nonzero on any problem (`box/m0_box.py:1510-1532,1593-1641`; `box/run_m0_qual.sh:240-248`).
- **MEASURED(source):** `mandatory_soak_complete` requires both configurations x all seven T values, N >= 2,000, a >=512 MiB flush, and sm_90 (`box/m0_box.py:1135-1138`). It is required by the soak verdict at `:1139-1144` and independently by the summary at `:1523-1524`.
- **MEASURED(CPU, this review):** the real round-3 fixtures passed **48/48**. The injected FAIL exited 1, missing/skipped/incomplete stages failed the summary, and invalid clocks failed. The retained local preflight also shows run B stopping at numerics, skipping soak/startup, exiting 1, and ending `LOCAL_PREFLIGHT OK` (`box/local_preflight_r3.log:315-350`).
- **MEASURED(CPU negative control):** the same fixtures against `reviewed_r2/` produced the expected **12 failures out of 20**, including FAIL returning 0 and the old summary defects. The test discriminates the repaired code rather than merely passing everywhere.

### R2-B2 — full-depth request/output/activation gates: closed against the original false-pass paths

- Worker exceptions are collected; exact row count, 220 usage tokens, 220 logprob tokens, streamed TTFT, and long-prompt minima are enforced (`box/full_depth_client.py:113-157`).
- `compare()` requires the reference/candidate key sets to match, rejects missing/extra requests, text mismatches, non-220 completion rows, and TTFT violations, and returns nonzero (`:183-216`). The launcher also preserves any earlier client failure in `STATUS` (`box/full_depth_8gpu.sh:54-56,79-86,110-116`). Thus a missing request cannot disappear through the old intersection-only comparison.
- The candidate log gate requires exactly 60 fast-path lines at every EP offset, rejects any stock fallback or Traceback, and stock arms must have no fast-MoE line (`box/full_depth_client.py:219-242`). This closes the straightforward all-stock/partial-fallback success path. The shell also checks server stop/exit health (`box/full_depth_8gpu.sh:88-100`).
- The optional graphs-off arm is present (`box/full_depth_8gpu.sh:106-109`). A stock A/A text mismatch fails rather than being silently accepted (`:102-116`).

### R2-B3 — explicit 2,048-window / 16K-chunk coverage: closed; representativeness remains limited

`long2k` and `long16k` now have deterministic long modules, minimum first-turn token counts of 2,100 and 16,500, and runtime verification through `usage.prompt_tokens` (`box/full_depth_client.py:39-74,142-150`). Multi-turn teacher forcing gives all post-reference arms identical histories (`:102-124`). These are real tests past the stated boundaries, not merely long-context server flags.

This is not yet coverage of the inferred roughly 80K-token serving conversations or the full 131,072 context, and all requests remain greedy (`temperature 0`) at `:77-81`. Treat those as residual coverage risks for hidden-data generalization, not as a reason to discard the new boundary tests.

## Stock comparison: now meaningful per-layer evidence, not an admission proof

### What is repaired

**MEASURED(source):** each weights/offset block runs stock A/A before candidate preparation/measurement (`box/m0_box.py:783-818`). The A/A statistic is the worst of a rerun of one prepared Marlin copy and a separately prepared second copy (`:689-703`). Each candidate case then gets direct batch, worst-row, and, for isolation cases, worst-expert stock comparisons, plus per-case bit share and max-abs records (`:713-755`). The verdict enforces max(floor, 4 x A/A), A/A finiteness, and per-case bit share, with NaN/inf fail-closed (`:706-710,844-889`). The per-configuration median <=1e-3 is an additional gate, not a substitute for worst-case gates (`:881-888`). Raw candidate row/expert vectors and A/A row vectors are persisted in `numerics_rows.pt` (`:730-753,838-839`).

This removes my round-2 objections to aggregate-only stock error and median-only bit share. M0 remains report-only by design; plain/LUT cases are explicitly oracle-only and are not represented as stock-qualified. The tiny case is the sole explicit stock-gate exemption and remains oracle-gated and reported (`:747-752,821-826,865-880`).

### Threshold assessment

**MEASURED(retained local sm_120 receipt):** `box/local_preflight_r3.log:58,65` reports stock A/A maxima of **8.18e-5 batch** (the brief's 7.5e-5 was the other block), **1.30e-3 row**, and minimum **0.9994** bit share. Therefore the new multipliers give 4 x A/A bounds of 3.272e-4 batch and 5.20e-3 row before floors. With an A/A bit share of 0.9994, the bit floor is 0.8994 per case.

**Assessment:** 4 x A/A is a reasonable adaptive allowance for measured scheduling/repack variability, and the floors prevent a suspiciously deterministic A/A arm from imposing an impossible zero tolerance. The direct oracle, row, and isolated-expert gates bound error even when stock A/A is unusually noisy. These are sensible **pre-registered defect-screening bounds**. The batch floor is about 18.3x the retained local A/A maximum and the bit allowance can permit roughly 10% unequal elements, so a PASS is not proof of 60-layer token agreement. A near-threshold result, especially bit share near 0.90, deserves review rather than automatic promotion. Only the real full-depth stock-A/A versus candidate comparison can address the official output-match rule.

Two minor evidence/documentation corrections do not block the run:

1. **MEASURED(CPU arithmetic):** the comment at `box/m0_box.py:63-67` and basis text at `box/README.md:171-174` say `2*sqrt(2)*5.95564e-4` was rounded up to 1.5e-3. The product is **1.6845e-3**, so 1.5e-3 is lower than that stated formula (though still about 2.52x the measured stock/oracle gap). Row and expert floors are rounded up as described. Correct the stated basis or the floor before a future pre-registration; do not silently change the current gate after seeing candidate results.
2. The A/A arm stores a scalar worst isolated-expert metric (`box/m0_box.py:701-703`) but not its raw per-expert vector; candidate per-expert vectors are saved. Add `experts_stock_aa` if “raw per-row/per-expert vectors” was intended to include the A/A expert distribution too. This does not weaken the implemented scalar gate.

## Tiny-activation decision

**Verdict:** the decision is sound for a synthetic numerical-correctness screen, provided its PASS is not described as stock agreement in that regime. It does not block the box run. Its serving rationale remains conditional on real activation scales.

**MEASURED(retained sm_120 probe, not H200):** stock Marlin is rel-L2 1.00 / 0.999 / 1.468e-2 from the oracle at 2^-20 / 2^-16 / 2^-12, and 5.409e-4 at 2^-8; stock A/A is exactly zero at every probed scale (`tests/out/tiny_activation_probe.json:3-79`). Thus A/A agreement cannot detect a shared stock defect. Gating M0b against the double-rounding oracle at 2^-20 while reporting stock's divergence is more meaningful than requiring M0b to reproduce a broken stock result. The CLAIMED 2^-119/subnormal mechanism is consistent with `marlin_utils_fp4.py:47-59`, but remains a source-based explanation until the H200 measurement and intermediates confirm it.

The actual pre-expert norm is `MuseSpark1xRMSNorm` (`models/muse_spark.py:593-599`), whose forward applies the effective learned gain at RMSNorm output (`layers/muse_spark_layers.py:86-117`). Ignoring epsilon, its output row RMS is therefore the RMS of that gain, independent of the incoming residual magnitude. Small trained gains could mathematically produce the tiny regime; the CLAIMED 0.05..20 row-RMS / roughly 1e-4..1e2 per-element range is not a measured guarantee. Stock's currently acceptable served quality is supporting evidence, not proof for every layer, expert, and rare row.

The synthetic single-H200 box cannot settle this without real weights/activations. For the real-weight run, log in a separate diagnostic arm (not the clean timed arm):

- every layer's pre-expert effective-gain abs/RMS quantiles and RMSNorm epsilon;
- per-layer post-norm expert-input row-RMS min/p0.1/p50/p99/max and counts below the absolute scales where the probe diverges (also record the probe's unscaled row RMS so thresholds are exact);
- if feasible, gate/up pre-global-scale accumulator abs quantiles and the fraction below 2^-7 on real weights, since that directly tests the CLAIMED mechanism.

If those measurements enter the diverging regime, the exemption must be revisited for serving: the judge compares against stock, even when stock itself is inaccurate. The full-depth exact-text run remains the decisive tested-workload check.

## Residual risks and evidence handling

- **UNKNOWN:** no native sm_90a WGS result, real-weight numerical result, TP8/EP8 collective result, or full-depth token/TTFT result has been produced by this review.
- The 60-layer log check counts lines per EP offset; it does not identify unique layer indices. It catches ordinary all-stock/partial fallback, but duplicate/reload logs would need manual review. Unique layer IDs would make this stronger.
- The full-depth tree setup resets three files from the current SGLang working tree rather than materializing every file from the base commit (`box/full_depth_8gpu.sh:37-47`), and the helper scripts themselves are absent from `PINS.md5`. Before retaining admission evidence, assert a clean base checkout, record both helper hashes and the image ID, and preserve them with the results.
- The full-depth helper permits up to one hour for each server to become healthy (`box/full_depth_8gpu.sh:66-75`) and records memory/startup, but does not itself prove the official complete 90-minute scored-run window. Keep that as a separate promotion check.
- **MEASURED(source):** `box/m0_box.py:71` still says the T3 message was stamped about 05:05 UTC while the same comment says it was written at 03:58 UTC; the current README records 03:57 UTC. Correct this stale timestamp on the next documentation edit; it does not change the gate logic.
- A batch `QUALIFICATION PASS` means the scripted gates passed. Stage 4 is intentionally REPORT-only for speed, and neither that label nor a local stubbed PASS is serving admission.

## Checks performed

- `diff -r --brief` against `reviewed_r2/`: expected declared script/test/receipt changes; module and patch unchanged. Cache/review-directory additions were not treated as source changes.
- **MEASURED:** all 15 `PINS.md5` entries and all 101 `MD5SUMS_ALL` entries match. AST parsing of the changed Python files and `bash -n` of all three shell drivers passed.
- **MEASURED(CPU):** shipped round-3 fixtures 48/48; round-2 negative control failed the expected 12/20 checks; independent long-context TTFT injection exposed R3-B1.

**Bottom line:** run the single-H200 batch. Its exit/soak defects are repaired and the stock comparison is now worthwhile per-layer screening. Do not yet use the 8-GPU helper as admission evidence: fix and regression-test its TTFT aggregation first. Real-weight activation-scale logging and the full-depth comparison remain necessary before interpreting the tiny-case exemption or claiming serving output match.
