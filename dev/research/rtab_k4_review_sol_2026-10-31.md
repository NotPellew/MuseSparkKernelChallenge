# RTAB local K4 review and decision brief — Sol, 2026-10-31

**Decision: original K4 FAIL; S2 acceptance incomplete; H1 HELD / NOT RUN-READY.** The integer evidence supports the sampled unit-layout mapping, and floating-point accumulation order is a credible leading explanation for the small output differences. It does not establish that every difference is harmless, that grid 1 is deterministic, or that WGS is correct. The proposed replacement criterion below is for orchestrator/KernelLab reconciliation, not a retroactive pass, a seal, or permission to run anything.

The latest task instruction governs box authorization: **VM STOPPED; every future box batch requires fresh Yannic GO through root.** This supersedes the older weekend standing GO in AGENTS.md for this review. No box state was queried. No GPU, SSH, queue, okc, git, installation, external message, subagent, candidate import/execution, source edit, or prereg edit was performed. Only this report and `/tmp/rtab_k4_review_*` CPU fixtures were written. No KB edits were made because ownership is restricted to this report.

Evidence labels: **MEASURED-SAVED** means re-read/reaggregated existing local evidence, not a new device run. **MEASURED-CPU** means a CPU fixture executed in this review. **SOURCE** means direct source tracing. **PROPOSAL** is unimplemented and unapproved. Source references below are repository-relative; abbreviated `rtab/` means `problems/decode_layer/rtab/`.

## Severity-ranked findings

### F1 — BLOCKER: the failed sealed contract cannot be cleared by relabeling the diagnosis

**Sites:** `problems/decode_layer/moegap/ROUTE_PUB_PREREG.md:94-111`; `h200/spec/RUN_TEMPLATE.md:8-9,22`; `rtab/README.md:14-17,120-158,208`.

The original rule stops on output mismatches, with a sample-dependent nondeterminism exception. MEASURED-SAVED full-grid totals are M1=35, M2=23, M4=31 failures over 16,000 inputs (`rtab/logs/bitid_summary.txt:11-12`). They remain failures under that contract. Item 11 of the run template also makes that gate unsuitable for acceptance of nondeterministic stacks. These are two separate conclusions: **the old experiment failed its own rule, and the rule must be replaced before a new acceptance experiment.** Neither conclusion licenses timing under the old seal.

README K4' is insufficient: a finite-sample observed candidate rate <= observed A/A rate is neither calibrated equivalence nor evidence of no excess tail risk. The local integer run has no renamed A/A arm at all (`rtab/local_bitid.py:134-138,197-200`); M4 is an add-back control with different code. The single-input A/A anecdote is not a rate estimate. Relative L2 <=1e-3 is a diagnostic alarm boundary, not the judge's accuracy test and not an automatic acceptance band.

**Cheapest proof:** recompute the summary from the saved JSONs; CPU counterexample: an M0 output occurring with probability 0.01 is absent from 32 independent calls with probability `0.99^32 = 0.7249803` (DERIVED). An arm can expose it without M0 demonstrating it in that sample. Conversely, a real small mapping/race error can also lie below 1e-3. Both defeat categorical attribution from these counts.

**Fix direction:** archive the literal FAIL and preserve both original seals. Agree a new, prospective correctness/statistics contract; hard reference/integer gates must precede any rate comparison. Use fresh, held-out inputs and new output directories. Section “Replacement proposal” gives a precise design and its unresolved policy inputs. Do not reread today's outputs as confirmatory data for it.

### F2 — BLOCKER: this arm set is based on a known nonportable full stack, and has no WGS runtime coverage

**Sites:** `rtab/make_rtab.py:26-34,427-435`; `rtab/rtab_lab.py:51-52,78-86,296,325`; `rtab/README.md:184-205`; root `AGENTS.md:56-64`.

The build/path rule deliberately picks unit layouts at T<=16. That is incompatible with the serving one-layout/WGS-only requirement. Local WGS preflight is compile evidence only. All saved local runtime layouts have WGS=0, FT_T=16, RT_MAXM=16; tiny/tiny2 have SPLIT=0, mid SPLIT=1. No multiword mask, WGS fat-job, WGS jrow/xready, stream-K-fixup, or M3 oracle-x runtime was tested. Stack10 is not an accepted portable base merely because its board hash is pinned. Its full `kernel_fn` must not be the next diagnostic capture path.

The separate current rnx2w review itself says NEEDS FIX (`dev/research/stack10rnx2_review_kimi_2026-10-31.md:7-12,16-30`): warm-bank/fallback and rejected-PRMT states defeat the one-layout promise. That is contextual review evidence, not an independent re-certification here.

**Cheapest proof:** inspect the saved JSON layout fields, generator define assignments and `build_defs`; no candidate execution is necessary.

**Fix direction:** rebase the publisher changes onto a **corrected, exact-hash-reviewed rnx2w**. Recheck every generator anchor and the actual diff; uniqueness alone does not prove semantic correctness. Force and receipt-gate WGS/main at T=1/8/16 as well as larger T, with one retained layout and legal BF16/FP32 boundaries in every admitted prepare state. Preserve FP32 small-T router, TP all-reduce boundaries, complete legal activation rounding, and one MoE representation. New base/dispatch/arm coverage needs a new prereg. Old stack10 H1 small-T rows cannot provide serving acceptance; do not release that run as an intermediate shortcut.

### F3 — BLOCKER: “clean” primary timing is profiled, and node-only savings exclude moved producer cost

**Sites:** `rtab/rtab_lab.py:121-149,434-452`; original prereg `:66-83`; `h200/spec/RUN_TEMPLATE.md:18-21`; `rtab/rtab_report.py:36-44,92-98`.

`kernel_record` surrounds each replay with `torch.profiler.profile`. `node_us`, the report's gating quantity, is derived from those instrumented events. The unprofiled event measurement is secondary and not used by K1/K2. This implements the sealed 0406-style protocol, but conflicts with the later mandatory unprofiled graph-timing rule. The conflict needs a new contract, not an exception inferred by a reviewer.

Further, M2's mask-zero/OR producer and M3's table/xA/xready copies are outside the reported MoE duration. Even M0 carries a dummy producer. A reduced consumer node is useful for a scoped ceiling/prologue experiment; it is not an in-layer speedup. No in-layer ledger exists yet. Table construction derived from input on the host is a diagnostic oracle only and cannot enter a serving candidate's prepare path (`TASK.md:97-101`; decode TASK Rules `:100-105`).

**Cheapest proof:** source trace from `profile(...)` to `duration_ns` to `node_us` to `per_T`. No GPU timing is needed.

**Fix direction:** define the primary clean estimand in the new seal: unprofiled CUDA-graph replay span including required producers for any net claim; A/A-controlled contrast graphs if isolating a node, with limitations explicit. Use the separate nsys pass for node attribution. Keep oracle node ceilings distinctly labeled; S4 must charge router work, zeroing, new launches, pre-node work, waits and end-to-end span. Revisit K1/K2 thresholds if the estimand changes; never apply old node thresholds silently to graph spans.

### F4 — BLOCKER: K4 failure does not prevent timing or downstream steps

**Sites:** `rtab/rtab_lab.py:413-420,428-445,484-485`; `rtab/h1_jobs.sh:33-42,46-58`; `h200/spec/ft_phase/ftsh.sh:18-26`.

A failed arm sets `k4_fail=True` and immediately enters timing. The driver returns 1 only after processing the remaining rows. Part a explicitly allows rc=1, runs the report and may perform the 15-profile rerun. Warm, rerun, stamp, nsys/export/parser and P4 return codes are not consistently checked. `set -uo pipefail` does not enable errexit; `ft_step` explicitly never aborts its caller. Part b only requires the presence of `a/clean/clean.json`, not a successful completed part-a verdict. Therefore a gate failure or partial output can lead to more measurements and eventually a misleading report.

**Cheapest proof:** the unconditional timing branch follows the flag assignment; `ft_step`'s source documents its non-aborting behavior. CPU report fixtures verify an explicit K4 failure is recognized by the report (rc=3), but that does not undo timing already collected by the driver.

**Fix direction:** separate correctness from timing. Emit a complete gate receipt and exit at the first hard FAIL/INVALID before constructing timing evidence; a new statistical gate must likewise finish before timing. Shell helpers must require exact expected success for every dependency. Preliminary report/V1 rerun status must be explicit and distinct from a final verdict. Part b must require an immutable successful predecessor receipt with matching run/closure identity, not a JSON file's existence. No retry-until-pass behavior.

### F5 — BLOCKER: report validation can turn incomplete, foreign or nonfinite evidence into a verdict

**Sites:** `rtab/rtab_report.py:31-48,61-77,92-98,107-136`.

The scorer checks only that scored T values appear, not exact seed sets, unique rows, expected arms/profiles, all per-arm paths or sample completeness. Empty `arm_path={}` passes. Required arms are inferred from the first row instead of the prereg; missing arms can yield a non-invalid KILL. Rerun rows replace clean rows without checking prereg/base/arm/driver identity or whether the row was authorized for rerun. Stamp metadata, paths and K4 are not validated by the final report. NaN timings are accepted into medians/comparisons. These are decision-integrity defects even when the result happens to say KILL.

**MEASURED-CPU cheapest proof:** `/tmp/rtab_k4_review_cpu.py` runs the actual stdlib scorer on fabricated complete-T fixtures. Each of these returned rc=0: one seed instead of three; no required M1/M2/M4 arms; empty path receipts; NaN M1 times; a rerun with different seal/base and much faster M1. Most printed K1/K2 PASS; missing arms and NaNs printed non-invalid KILL. Explicit K4 failure returned rc=3 as expected. Fixtures and exact stdout are in `/tmp/rtab_k4_review_cpu/results.json`.

**Fix direction:** strict schema and semantic validation before reading numeric results: exact run UUID/closure/phase/base/arm/input hashes; exact expected Cartesian coverage; unique seed/block/rep IDs; finite positive durations; exact arms, path/build/PDL/cooperative receipts; matching clean/rerun/stamp/nsys identities; declared profile counts and final completion markers. Missing or inconsistent evidence is INVALID, never KILL. A finite complete insufficient dataset is INCONCLUSIVE. Bind permitted reruns to the original validity decision and retain every draw.

### F6 — BLOCKER: one process and cyclic rotations do not satisfy fresh balanced blocks

**Sites:** `rtab/rtab_lab.py:221-245,250-252,434-435`; `rtab/README.md:166,210`; original prereg `:66,72-73`; `h200/spec/RUN_TEMPLATE.md:9`.

All seeds/T/rounds use one process and shared base prepare/scratch. Rotating 5 or 6 arms over 9 rounds neither resets process/module state nor balances each pair's order exactly. For a 6-arm list, adjacent m0/aa occur m0-first 8 times and aa-first once over the 9 cyclic starts (DERIVED). Own A/A extension load is useful but does not cure process or order confounding. This matters at the sub-microsecond K1 scale: KB `dev/kb/moe_w4a16.md:400` records module-identity effects of this scale and requires multi-process controls.

**Cheapest proof:** enumerate `names[r % len(names):] + names[:r % len(names)]` for nine rounds; compare to template item 2.

**Fix direction:** a parent launches fresh child processes per preregistered block; each child owns the complete A/A and treatment comparisons, matched input corpus, scratch reset policy and receipts. Use explicitly balanced randomized AB/BA for each comparison (or an even, verified Williams/Latin design), with a fixed schedule sealed before data. Do not justify the old one-process protocol retroactively. New process design is a prereg change.

### F7 — BLOCKER: P4 evidence is optional/fail-open; restart and supported-step state are not established

**Sites:** `rtab/rtab_report.py:131-136`; `rtab/h1_jobs.sh:29,33,41,45-46,56`; `dev/research/timing_table/tools/p4_validity.py:52-58,97-106`; template `:13-15`.

The P4 tool deliberately distinguishes INSUFFICIENT from VALID and returns rc=2 for insufficient logs. The shell ignores that rc; the report rejects only the literal INVALID verdict. Missing P4 or `logs=[]` also does not invalidate a timing report. Warmup covers only T=1,32 and its rc is ignored. Independently released part b has no own post-restart warmup; once the VM is stopped between batches, part a cannot establish b's warm state. The printed clock query is not a supported-step lock/readback assertion. No clock lock is requested, so it would be inaccurate to claim a failed 1980 lock; the actual blocker is missing mandatory validity evidence and any required supported-step gate.

**MEASURED-CPU cheapest proof:** valid-T fixture with no P4, and with P4 `INSUFFICIENT/n_busy=0`, both yielded rc=0 and K1/K2 PASS.

**Fix direction:** require an exact expected P4 log set with every required pass VALID and sufficient busy samples; require successful tool exits and finite parsed values. For a requested lock, select a supported hardware step and gate the actual readback, not the requested target. Record supported/current state and do not infer locks from this script. Each independently authorized post-restart batch needs its own successful throwaway warmup on the same release closure before measured processes. No clock/VM operation is authorized here.

### F8 — BLOCKER for the required profiling package: nsys is not connected to the verdict and accepts incomplete traces

**Sites:** `rtab/rtab_lab.py:308-309,459-471`; `rtab/rtab_nsys.py:45-70,77-84`; `rtab/h1_jobs.sh:49-58`; template `:19-20`; root `AGENTS.md:89,96`.

The separate process and interleaved m0/m1/m2 replay structure are good foundations. However, M3, M4 and A/A comparisons are omitted; only one seed per T is traced. The parser accepts any nonempty joined output, with no expected arm/T/seed/rep coverage, exactly-one-MoE check, positive-duration requirement, stream/context identity or full end containment. Missing kernels become printed NaNs. Zero/negative durations pass. The final report does not ingest nsys data or its completion at all; even a failed parser can be followed by a final report.

**MEASURED-CPU cheapest proof:** actual parser fixtures all returned rc=0 for (a) only `rt_copy`, no MoE, (b) zero-duration MoE, (c) negative-duration MoE, and (d) a kernel extending past the enclosing NVTX range. See `/tmp/rtab_k4_review_cpu/results.json`.

**Fix direction:** exact range/stream/context/correlation joins and expected kernel-node topology per arm, including multiple M3 copies if retained; all durations finite and positive, both start/end within range, complete reps and arms. Reject missing/zero/NaN MoE rows, do not substitute zeros or accept NaN. Include both sides of every causal comparison used (M0/A/A/M1/M2/control and M3 if it contributes to a conclusion), on the affected portable shapes. Wire validated nsys receipts into the final verdict. A numerics-only phase may explicitly omit profiling as template item 8 allows; a timing phase cannot silently do so.

### F9 — HIGH: the diagnosis overstates integer coverage and grid-1 determinism

**Sites:** `rtab/local_bitid.py:43-46,159-174,181-213,214-247`; `rtab/rtab_lib.py:108-140`; `rtab/make_rtab.py:208-249`; `rtab/README.md:108-150`; `rtab/bitid_summary.py:12-29,51-52`.

The checks are meaningful: direct route-vs-table dumps are poison-tested, the host plan is separately compared with route, and produced masks are compared with host masks. Active `njF/njS`, job expert/start/count, non-WGS fat order, active `ent` and all input-entry `pos` are compared. SOURCE inspection finds a consistent expert/token order for valid distinct top-8 IDs. The mask producer zeroes within one CTA, synchronizes before integer ORs, and completes before consumer launch; this diagnostic avoids the multi-CTA producer reset/publication question.

Coverage limits matter:

- Only CTA 0 is dumped, under RTCHK instrumentation. It runs route first, poisons table fields, reruns the new path with `issue=false`, then dumps. This changes register/scheduling/barrier history and may leave unrelated route state initialized. It is not the production arm itself, nor an all-CTA audit.
- `cnt/off` are not dumped/compared. The oracle's count header is independently consumed by FAST1 (`make_rtab.py:79-88,292-321`); an output comparison is not a direct integer count audit. CPU mutations confirm jE/jS/jC/ent/pos/njS changes are rejected; cnt/off changes are not. This is a coverage boundary, not proof that those omitted fields are wrong or even required by every table consumer.
- T<=16 means W=1 and unit layouts only. Empty routes, hot/busy/uniform distributions, distinct slots and alternating RR are covered, but repeated execution across two grids is not 32,000 independent held-out routings. Routing RNG resets per process; GPU x/tw are not fully seeded/retained (`local_bitid.py:126,161-167`). Grid-1/full-grid comparisons are not a paired intervention holding every failing tensor fixed.
- The saved summary says the three production arms exactly matched at grid 1, but c1 differed twice. Saved cases are T=1/r=112/mode=0, rel=6.3805355e-6 (`logs/bitid_g1_tiny.json:80-100`), and T=3/r=190/mode=2, rel=9.3620662e-7 (`:210-218`), with M0 sampled 32 times, one observed output, and no table mismatch. Both r values are even: RR was off in those cases. Thus an RR-partial mismatch is not an explanation for these two recorded cases.
- An earlier incomplete grid-1 run actually observed M0 nondeterminism at T=10 and an M4 fail at T=9 (`logs/bitid_g1_mid_killed_at_T10.log:23-24`). The later completed grids do not erase that evidence. The merger can overwrite duplicate T rows (`bitid_summary.py:24-26`); it is not a failure ledger or sample-identity validator.

**Explicit atomic explanation/boundary:** route's integer counts/scans and masks are distinct from floating norm accumulation. Shared FAST1 count atomicAdd operates on integers and resets/syncs its count array (`rtab/v_rtab_m1.py:8857-8867`); scheduling does not change an integer sum absent lost work/reset/race. In contrast, the WS helper handles most phase-B epilogues (`:8031-8047`), while the last WSBLK units can run epilogues in compute warps (`:7850-7890`). They add positive FP32 squares to the same per-route global ss accumulator in timing-dependent order. A single CTA removes cross-CTA ordering but not helper-vs-compute-warp ordering. Other epilogues also contain per-token FP32 atomic adds (`:6306-6316,6745-6747`). The final normalization reads ss (`:9266,9286`), so tiny ss changes can cross BF16 rounding thresholds.

Generation selects alternating ss copies (`:9011-9014`); the other copy/barrier counter is zeroed for the next generation (`:9054-9058`); doneA/xready/doneAs are reset only after the grid barrier (`:9147-9165`). Those are relevant mechanisms to audit; the current tests do not observe counter generations or queued multi-launch overlap. No concrete new reset bug was established in this review. Integer dump agreement cannot exclude a stale ss/readiness error or a schedule-sensitive memory race outside the dumped fields.

The WGS path additionally uses stream-K fixups/readiness and a different final sum-of-squares reduction (`:9168-9226`); a unit-build ss-order explanation cannot simply be transplanted to WGS.

**Cheapest proof:** inspect the two saved c1 cases and dual writer sites. CPU float-order/sampling examples show the mechanism is possible; they do not reproduce these particular device failures. The saved failure payloads do not retain x/tw/full output/ss or all writer receipts, so no causal attribution of these two outcomes can be completed from current files alone.

**Fix direction:** revise categorical wording to “consistent with order effects; sampled active unit-layout integer fields agree; residual race/counter/instrumentation questions unresolved.” In a separately authorized new diagnostic, retain immutable failing input bundles and per-route partial/ss/generation receipts, compare instrumented A/A, and use a fixed-order reduction diagnostic solely to isolate accumulation order. Compare the same held inputs across grid changes; no selecting inputs/seeds until they pass. None of that GPU work is requested or performed here.

### F10 — HIGH / release blocker: manifest closure and actual-path/cache receipts are incomplete

**Sites:** `rtab/H1SUMS:1-6`; `rtab/h1_jobs.sh:18-22,26,41,56`; `rtab/rtab_lab.py:202-245,283-334`; `rtab/rtab_warm.py:19-36`.

All listed MD5SUMS/H1SUMS hashes match now; this is a positive result. But H1SUMS excludes executable dependencies such as local_check, reference/checks, ftsh and the P4 scorer. Direct Python invocation validates arms/generator/base and the mutable prereg sidecar, not the driver/scorer closure. The launcher prints hashes without binding the complete manifests to a new external release seal. The stamp/nsys/run identities are not checked together. The existing path gate checks planned define sets and RTAB/WGS metadata, but largely stores “ok” labels; m0/A/A are not receipt-gated to actual binary identities/retained-layout/backend state. A base reference check plus one observed `okc_run` does not establish a legal complete serving path.

Warm inventory uses the PRMT suffix unconditionally and lacks RTCHK builds. Stamp/main arms are loaded later on demand. There is no cache-only loader, compile-attempt trap, final complete prepare receipt, or late-JIT assertion. A warm-list comment and cache presence do not prove the measured path could not compile or fallback later.

**Cheapest proof:** compare the transitive imports/sourced/scorer files with H1SUMS; compare the build tuples with get_ext/RTCHK needs. This review hashed the omitted helpers without executing them or importing candidates.

**Fix direction:** a new immutable release manifest covers all executable/scoring dependencies, new expectations, builders, tools/versions and selected binary/source hashes. Assert it before any import, again at each fresh child load and in analysis; record the same identity in every output. Gate actual per-side prepare receipts, retained-layout count, backend, extension/build tuple, WGS at small T, PRMT/generic policy, cooperative launch and PDL state. Prebuild every admitted correctness/stamp/nsys tuple before release; fail on any late build attempt. A missing or mismatched binary/path receipt is INVALID.

### F11 — SHOULD-FIX, required before making a time-moved claim: ledger lacks per-stream waits and floors

**Sites:** `rtab/rtab_lab.py:152-169,438-455`; `rtab/rtab_report.py:112-130`; `rtab/rtab_nsys.py:59-70`; original prereg `:113-118`; root `AGENTS.md:94-96`.

Current output is aggregate phase medians plus kernel medians/span. It discards per-op stream identity, raw waiting intervals, causal wait reasons and operation floors. `wait_us` is a median of post-wait stamps relative to the minimum CTA entry, not a direct distribution of per-CTA PDL wait durations. Missing first-issue stamps are silently filtered; empty first sets can produce NaN; stamp counts and ordering are not gated. The stamp A/A uses an RTAB-M1 binary with no pointer against clean base, so it combines instrumentation, changed binary/module and no-pointer-path effects. It does not independently bound every arm's stamp perturbation.

**Cheapest proof:** read the schema emitted by stamps and nsys; no per-stream/raw wait/floor fields exist.

**Fix direction:** retain and validate raw timestamp vectors (entry<=wait; first issue may precede end-of-route on FAST1, so impose only actual causal ordering), exact nonempty/idle CTA policy and sufficient stamp counts. Compare each stamped arm with its own clean twin plus module A/A. Produce the requested script-copied lowest-level operation table and stream-lane diagram from raw trace/range/correlation IDs, with before/after waits and reasons; unresolved attribution is UNKNOWN. Compute memory/compute floors from actual operation bytes/FLOPs and declare bandwidth/throughput assumptions, rather than treating profiler duration/share as a floor. Keep these profiled numbers separate from clean timing. No timing or new visual measurement was produced in this CPU review.

## Original K4 verdict and diagnosis confidence

**MEASURED-SAVED, verified by independent JSON aggregation in the CPU fixture:**

| Existing evidence | Result | What it establishes |
|---|---|---|
| Five arm preflights | PASS including WGS build; `logs/preflight_summary.txt:6-30` | Build/static resource evidence; no WGS runtime or race proof |
| Full-grid 16,000 inputs | M1 35 / M2 23 / M4 31 literal K4 fails; c1 31 / c2 33 | Original K4 FAIL; small output differences remain unexplained individually |
| Completed grid-1 16,000 inputs | M1/M2/M4 exact on every input; c1 two differences, c2 zero | Strong narrower evidence for sampled unit arms; no determinism theorem |
| Both grids: 32,000 executions | zero reported dump_c1/dump_c2/host_plan/mask mismatches | Agreement of compared active CTA-0 fields and one-word masks under the tested builds |
| Saved local A/A anecdote | README `:124-126`; log `lab_local_k4v2.log:110-112` | Finite M0 outcome set can miss A/A outcomes; not a calibrated rate comparison |

The local harness log itself prints `k4=FAIL` for its row and `DONE k4=CLEAN`/rc=0 at the end. This reflects that it predates the presently reviewed driver state and/or differed in diagnostics; the log alone cannot qualify the current scorer chain. There is no saved full closure receipt for that run. The current driver has the independent source defects above regardless.

**Confidence assessment:** high for “no mismatch in the active unit-table fields actually compared”; moderate for “FP32 norm accumulation order explains a substantial part of the observed output variation”; insufficient for “all differences benign,” “reset/race-free,” “grid 1 deterministic,” or “WGS serving acceptance.” No numerical speedup or idea-2 kill decision follows from these local results. The direction stays open for a corrected portable experiment, not accepted and not closed by a failed comparator.

## Replacement proposal — prospective K4-R, not an executable prereg

This proposal replaces a bit-identity acceptance gate with hard semantics plus calibrated numeric-tail noninferiority. It does not relax judge accuracy or change legality. It needs agreed policy inputs and an independent implementation/review before a new seal. **Do not implement these numbers as an acceptance contract from this report alone.**

### A. Hard gates fixed before sampling

1. **Closure and coverage:** the exact corrected WGS-only base and new arms, complete scorer/driver/oracle manifest, supported shape/layout/switch matrix, input generator, replay topology and result schema are fixed. Missing cells, unknown path, late JIT, malformed/nonfinite output, CUDA fault, hang or failed prerequisite => INVALID/FAIL immediately; never “zero errors” by dropping samples.
2. **Integer oracle:** an independent CPU routing specification validates IDs, local range and distinct top-8 invariant. Compare the immutable IDs and all consumed mapping/counts/mask words against device dumps, including count headers used by FAST1 if retained diagnostically, offsets, active jobs/ent/pos, mask padding, WGS padded jrow/xready targets and the intended generation/reset state. Dump correctness twins on the H200 for the actual WGS builds, including T<=16. No tolerance on these integers, no candidate-vs-candidate agreement as the sole oracle. A table mismatch is an immediate FAIL regardless of output closeness or A/A.
3. **Reference accuracy:** pin an independent matched-input MoE oracle with the same effective xm/RR semantics, weights, expert IDs, top-k weights and mandatory BF16 boundaries. An H1 MoE-only error test must state its own existing applicable specification; the standalone MoE TASK has global relative L2 <=0.015, per-row <=5x with the prescribed near-zero floor (`problems/moe_w4a16/TASK.md:56-62`). That bound can be adopted as an extra MoE diagnostic only after proving the input/output semantics map to that specification; the decode TASK supplies no separate arbitrary 1e-3 MoE bound. If this oracle/budget is not established, H1 numerics are NOT READY. Reference work stays in the lab, outside candidate code.
4. **Whole-layer hard acceptance remains the actual decode checker**, not just a nearest-M0 test: residual **update** after subtracting alpha1*alpha2*input stream, next attention input, routing coverage/ties and new cache entries. `reference.py:640-672` uses separate update/hidden bounds `min(0.15,max(0.03,2.5*E4M3-query reference error))`, same picked experts, and cache bound 0.08; `checks.py:31-54` requires finite correct shape/dtype, global error within bound and row error within 5x with floor 0.1 of mean row norm. Routing is checked by `reference.py:609-636` with its original 0.05/0.03/0.04 score and count/distinct rules. Each tested arm/output must pass, and a shared A/A/reference failure halts the experiment; it never excuses a candidate failure.
5. **1e-3 diagnostic alarm:** crossing it stops for diagnosis under a predeclared alarm policy; staying below it provides no pass. No rate or confidence interval overrides any hard gate. Do not borrow the full-layer 3–15% bound to excuse a wrong isolated table.

### B. Define outcomes without a sampled-deterministic branch

For each arm output, form an oracle-relative, normalized error score `Z`: maximum of global error / applicable bound and each row error / applicable row bound; for whole-layer validation take the maximum over the separately checked update, hidden and cache metrics. Routing/integer checks remain hard. Hard gates ensure finite `0<=Z<=1` on eligible samples.

Fix a set of tail cutoffs `tau_h` in (0,1), and a scientifically acceptable excess-tail probability margin `delta_h>0`, **before confirmatory outputs**. For each cutoff define `E_h = 1[Z > tau_h]`. It is an error-budget tail event, not “not in 32 M0 outputs.” Keep literal K4/set-membership statistics descriptive only; they no longer decide acceptance.

**Unresolved policy blocker:** neither the old contract nor today’s counts specify meaningful `tau_h`/`delta_h`. Root/KernelLab must justify them from serving accuracy/risk budgets or an independently preregistered calibration experiment, never from today's 35/23/31 failures or observed maximum rel. This review deliberately does not invent a numeric output tolerance or a numeric excess-risk allowance. If calibration is needed, seal its rule/seed set/sample count before observing it, then seal the fixed resulting criterion and a disjoint confirmatory seed set before confirmation. Calibration data remain exploratory. Without agreed margins the proposed statistical test cannot return PASS. A zero-margin claim of identical rates cannot be established merely by equal counts or zero events in finite samples.

### C. Pairing, randomization and independence unit

Preassign held-out routing/weight/input seeds and legal routing strata independent of the local experiment (uniform, busy/hot/skew, empty and boundary bucket/split cases; every affected WGS shape and supported prepare state). Include full- and sliding-layer coverage for later decode acceptance; do not tune on serving buckets now. Each cell's estimand and gating/report-only status must be declared; do not pool shapes to hide an affected failure.

Each independent **fresh-process block** prepares/loads its own M0, renamed M0' A/A and treatment/control arms, and uses identical immutable input bundles on all sides. Seed/order schedules are fixed and randomized before outcomes, with exactly balanced pairwise AB/BA. Give A/A its own load and equal exposure; no additional M0 sampling triggered by a candidate miss. Fix the number of synchronized and queued replay exposures per block in advance and use the **maximum Z over those exposures** as that block's outcome. Preserve all individual replay outputs/metrics for diagnostics. This tests a block-tail probability with equal opportunities to fail; it does not count correlated replays/elements as independent trials.

The exact binomial calculation below assumes independent blocks from the declared sampling scheme. Shared-process clusters cannot be counted as independent seeds without justification; if inputs are batched per process, aggregate to one process-block observation, or preregister a valid cluster-level method and its sample count. The additional >=2,000 queued graph replays per scored shape compared with synchronized runs remains a mandatory pre-check race gate for these async/atomic changes (root AGENTS.md:97), not 2,000 independent Bernoulli trials by fiat. No queued soak occurs now.

### D. Exact noninferiority logic and sample size

Let the family contain **M** predeclared arm x shape/state x stratum x cutoff tests. Set familywise alpha=0.05 as a **PROPOSAL**, allocate `gamma=0.05/(2M)` to each marginal one-sided confidence bound. In N independent paired blocks for one test count:

```
b = count(E_candidate=1, E_AA=0)
c = count(E_candidate=0, E_AA=1)
p10 = Pr(candidate tail only); p01 = Pr(A/A tail only)
excess_tail_probability = p10 - p01
U = CP_upper(b, N, gamma) - CP_lower(c, N, gamma)
PASS_this_test iff U < delta_h
```

`CP_upper/CP_lower` are exact one-sided Clopper–Pearson binomial bounds; lower(0)=0, upper(N)=1. For 0<b<N, upper is Beta quantile `(1-gamma; b+1,N-b)`; for 0<c<N, lower is Beta quantile `(gamma; c,N-c+1)`, with standard boundary definitions. Bonferroni gives simultaneous upper bounds even though p10/p01 within a pair are dependent. A corresponding lower excess bound, using separately allocated error budget if used for a formal inferiority assertion, can establish inferiority. Otherwise failure to establish noninferiority is **INCONCLUSIVE**, not evidence of harm and not PASS. Hard semantic failures remain FAIL.

**Sample-size rule, fixed in the new seal:** for zero candidate-only and A/A-only discordances the upper excess bound is `1-gamma^(1/N)`. Thus even the easiest all-tied case requires `N > log(gamma)/log(1-delta_h)` to pass; round up and verify the strict inequality. Choose N before confirmation using exact multinomial/binomial power calculations for the approved margin and independently justified discordance probabilities, with target power >=0.90 proposed; take the larger of the zero-discordance minimum and that power-planned N. Fix a maximum affordable N/budget. If the required N exceeds it, the design is INCONCLUSIVE/NOT READY; do not reduce the confidence requirement to fit the box window.

**Illustration of resolution only (DERIVED, not a recommended allowance):** with N=32,768 independent blocks and M=24 tests, zero discordances still permit excess risk up to 0.00020954 by this bound; with M=36 it is 0.00022191. These are sampling limits, not chosen tolerances or actual RTAB rates. Tens of thousands of repeated replays from a few processes do not supply this N. Existing aggregate local counts lack paired A/A block outcomes and cannot be inserted into this test.

For a baseline error inflation that stays below every tail cutoff, also gate a prespecified bounded score difference: `D=Z_candidate-Z_AA` at the same process-block unit. With `D in [-1,1]`, a conservative one-sided Hoeffding upper bound is `mean(D)+sqrt(2*log(1/eta)/N)`, using its own family error allocation eta and an independently justified score margin. Split alpha across the tail and score families before data; the earlier gamma example applies only to the tail-only family. This continuous guard and its power cost must be included if “numerical equivalence” beyond the declared tails is claimed. No arbitrary claim of distribution equality follows from one tail test.

### E. Stopping, multiple comparisons and verdicts

- No early success, optional N extension, extra seeds, deleting inconvenient blocks, adaptive M0 repeats, or changing tau/margins after reading outcomes. Stop immediately on hard FAIL or infrastructure INVALID; retain every completed and failed block with reason. Timeout/missing data are not counted as numerical successes.
- Run the sealed fixed N exactly, then one analysis. Every required tail/score test and hard gate must pass for `K4-R NUMERICS PASS`. Otherwise label FAIL (hard defect), INVALID (bad/missing evidence), or INCONCLUSIVE (insufficient precision), with scope. Do not use an unadjusted observed-rate comparison or choose the best arm after multiple unreported tests.
- The family includes all arms/cutoffs/shape/prepare strata being used for an acceptance decision. Additions need new prereg and fresh confirmation; report all prespecified tests. Timing K1/K2 and in-layer REAL-WIN decisions have their own A/A/noise/multiplicity contract and remain downstream.
- All old local results, the incomplete grid-1 attempts, and today's CPU fixtures remain exploratory/test-design evidence. They never become confirmation for K4-R.

## Minimal next implementation/test package for root

These are changes to prepare and review, not instructions to start a box batch.

1. **Portable base prerequisite:** repair rnx2w's admitted/fallback one-layout state and fail-open backend issues, obtain an exact-hash review, and define WGS/main at every affected T including <=16. Rebase RTAB changes without restoring illegal activation/router/TP behavior. Make oracle/control arm inclusion and M3's purpose explicit; no nonportable stack10 candidate run.
2. **CPU-first harness repair:** strict manifest and receipt schema; fail-stop correctness phase; fresh child blocks and verified balanced schedule; planned exact coverage; cache-only/late-JIT guard; strict final phase chaining and P4; separate unprofiled timing and full nsys validation. Include test fixtures for partial/duplicate/foreign rows, nonfinite values, bad paths, bad clocks, parser failures and absent nodes. Existing CPU fixtures demonstrate failures but are not repaired production tests.
3. **Independent mapping/numeric oracle:** add direct count/header/offset coverage where consumed, WGS padding/reset expectations, legal RR input semantics and actual reference checks. CPU mutation fixtures must reject a wrong expert/table/mask/reset expectation, swapped same-sized jobs, omitted route, stale generation and large/global/row/nonfinite errors. CPU layout emulation can cover T=31/32/33, split thresholds and multiword masks without running WGS; it cannot qualify runtime publication.
4. **New criterion/spec before new data:** reconcile this proposal with KernelLab; document approved margins/cutoffs, sample unit, N/power/budget, stopping and verdict semantics. If independent calibration is required, give it a separate prospective seal, then a disjoint validation seal. Keep `420fb06c` and `338149bd` unchanged and the old FAIL visible. Freeze the entire portable arm/driver/oracle/scorer closure and new result directories.
5. **New cross-vendor review only after the preceding code/spec fixes are concrete:** root obtains KernelLab plus another-vendor review required by template item 14, addressing the exact new closure. This report is a blocked review of the present package, not one of two clean release approvals. Root then decides whether to request fresh Yannic GO for a bounded WGS correctness/queued-vs-synced diagnostic batch, including table/generation receipts and small-T WGS. Timing remains gated behind that prospective numerical decision. In-layer producer integration and net timing/ledger are a later, separately preregistered step.

Relevant KB constraints for that brief: `dev/kb/moe_w4a16.md:167-191` (structural do-not-retry boundaries, including side-stream joins and table-driven split reordering), `:193-205` (REVISIT needs a specific changed mechanism), `:209-220` (publication fences, residency, live graph input ownership, prepare/first-slot obligations), and `:400` (module A/A). RTAB publication is a distinct direction; these results do not reopen previously closed split-expert reorder/join designs or justify dropping fences. Root can record the final tried/REVISIT disposition in the KB under its ownership after reconciliation.

## Checks and hashes

**MEASURED-CPU:** all RTAB Python files AST-parse; `bash -n rtab/h1_jobs.sh` passes. Pure generator functions were AST-extracted and applied to candidate **text** in memory: all five generated strings match the checked-in arms byte for byte. No candidate was imported/executed and no generated arm was written. CPU Torch checks left CUDA uninitialized (`torch.cuda.is_initialized() == False`); the fixture ran with `CUDA_VISIBLE_DEVICES=''` and disabled bytecode writes.

Actual integer-comparator mutations reject njS, active jE/jS/jC/ent/pos; cnt/off mutations are not directly observed. Actual CPU judge compare accepted exact output and rejected a large global error, a row-only error with global error 0.01 but row error 1.0 at the existing lower decode bound 0.03, and NaN. Actual CPU routing check rejected replacement of a clearly top-scoring local expert with a wrong expert. These prove comparator boundaries, not the correctness of RTAB on unseen GPU inputs.

CPU evidence: `/tmp/rtab_k4_review_cpu.py`, `/tmp/rtab_k4_review_cpu.log`, `/tmp/rtab_k4_review_cpu/results.json`. Initial snapshots: `/tmp/rtab_k4_review_before.json` (58 RTAB/plan/prereg files) and `/tmp/rtab_k4_review_closure.json` (additional base/dependency hashes). Fixture artifacts are temporary, not release artifacts or a new prereg.

| Pinned item | MD5 checked in this review |
|---|---|
| Original prereg | `420fb06cdf2648d9e1f7130cebaf715e` |
| Original merged plan | `338149bd83213ca848f7d3225e26789b` |
| Old base, hash/text only | `1c7a451ee56156b7d8ca58f37b3cdf97` |
| v_aa | `7c92bc5cb5f0620bc953545cedd87682` |
| M1 / M2 | `6ac259bac4a055c21415e9af97cb7d1e` / `94159e45ce8f8a50149d6ef794e1badd` |
| M3 / M4 | `3cf6364901a93daf20f3b13808a7113e` / `d5d4b354b1e509dbfef3d896669b0ae1` |
| make_rtab | `19fe8d36647f7578acdc96f348e569e7` |
| H1SUMS manifest | `8f5e6d6c00cefcbfb530dcca8d70957c` |
| rtab_lab / rtab_lib | `db05dd48a6f719c6b37e496a408e26d5` / `d477cae2acaa316242416fcec225b64b` |
| rtab_report / rtab_nsys | `54e816a49f6383c68c4f698f09c4c888` / `7daeb50de562cf109f0adc3ec4d3319c` |
| rtab_warm / h1_jobs | `44556260512cac10035f266a5f411aeb` / `0f72091bb5f6215e89f720a60553d301` |

The run-time local comparator md5 in `logs/bitid_all.summary:1` is `97e1241bca31d63486f57bfb27651c49`; the current file differs, as README documents. Saved local JSONs identify the base, layout and grid but do not carry complete per-arm/driver/input closure receipts. Current matching manifests and successful in-memory regeneration support source closure; they cannot retroactively supply missing binary/runtime provenance.

Post-review hash/closure verification is recorded below. This report does not authorize any source changes, reseal, box start, queue release, judge run or submission.

**Post-review verification, 2026-10-31 11:23:48 UTC (date read from host):** all 58 initial snapshot files and all additional base/dependency closure hashes are unchanged; no RTAB files were added or removed; all 13 MD5SUMS/H1SUMS entries still match. The original prereg and merged-plan hashes remain exactly those listed above. No source, manifest, prereg or saved device outcome was modified by this review. A CPU-only positive FP32 sum fixture also demonstrates order dependence: summing `[2^24,1,1]` in that order gives 16,777,216, while `[1,1,2^24]` gives 16,777,218; this is a mechanism example, not a reproduction of the c1 cases.
