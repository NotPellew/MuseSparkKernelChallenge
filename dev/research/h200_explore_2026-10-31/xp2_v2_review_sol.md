# XP2 v2 — new independent exact review (Sol)

Review date: 2026-10-31 UTC. Scope: the exact xp2_v2 packet below, prior xp2_review_sol.md F1–F8, batch0766_0768_results_sol.md, relevant dev/kb entries, RUN_TEMPLATE.md, and the reviewed XP1 warm-v2 containment design. Read root TASK.md and AGENTS.md. Only this report and isolated CPU scratch were written. No compiler, SSH, VM, queue, okc, git, network operation, package edit, or subagent was used.

Scope exception: a Torch profiler explicitly configured for CPU activity unexpectedly attempted device enumeration and logged “gpuGetDeviceCount failed with code 100”. CUDA remained uninitialized; no GPU computation/capture/timing occurred. I stopped using that profiler. Its log is retained rather than describing this as zero device-query activity.

## Two explicit release verdicts

**(A) HOLD — the proposed ONE first graph-route warm attempt, 660 s internal cap / 14m queue timeout, at this exact seal.** R1 reproduces successful warm exit with a live descendant, and signal cleanup also misses a session-escaped child. This regresses the actual containment property already reviewed for XP1 warm v2. There is no newly identified source-level XP2 kernel blocker; the corrected sum binding is viable and the graph route is still an appropriate bounded empirical question. The hold is the launcher containment defect, not a demand for full timing, serving, J2, official judge, profiler, or a numerical theorem before an isolated warm attempt. R5/R7 describe additional closure deficiencies that should be fixed in the replacement launcher.

**(B) HOLD — full controlled timing, 1500 s internal cap / 28m queue timeout, conditional on a clean (A) PASS of the newly reviewed release.** Passing (A) would establish only its diagnostic screens and actual captured route. It would not repair R2–R8 or release the scientific interpretation. This packet cannot currently substantiate its strict profiler, complete clock coverage, total-deadline, receipt-schema, and worst-case-error claims.

No queue/VM/GPU command is cleared by this report; therefore no run command is supplied. A replacement needs new immutable pins and review before one distinct attempt. A failure is INVALID/incomplete and stops. Nothing here authorizes an automatic rerun, recovery by changing a post-data threshold, re-cutting data, or reinterpreting job 0768.

This remains an isolated consumer diagnostic: no QK interleave, wgmma, producer waits, masks, real serving buckets, end-to-end attention/decode result, or serving/J2 qualification is required or inferred.

## Exact reviewed identity

Package alias X = dev/research/h200_explore_2026-10-31/xp2_v2/; unqualified implementation paths below are relative to X.

Before review, the manifest MD5 matched the requested **da29784b49f478ab75b49509449638b5**, the prereg matched **f938497b046a24d13961d76f132022ca**, and all thirteen manifest entries passed. The kernel is byte-identical to v1: **93cf60b50774d9d3a6353ef075053b67**. Full manifest:

    f938497b046a24d13961d76f132022ca  XP2_V2_PREREG.md
    c4a56fa7eed45888e02b39d30e194415  xp2_analyze.py
    ac2f0355f16f4b6354e161ec4c70f456  xp2_build.py
    d1ec109f9aeb620f554050b9499c95d8  xp2_nsys_report.py
    2150bc524730fe4c9e11dffb8c7acbcd  xp2_p4.py
    45b3f995429c4365dd753934ddd3927e  xp2_ref.py
    7230c348738da52076fc7a838079f3a7  xp2_run.py
    4edeeb953d64807f9ce8e12fd01f835b  xp2_util.py
    93cf60b50774d9d3a6353ef075053b67  xp2_kernels.cu
    1722444a6e9bb33ad26799960aa079c1  xp2_job.sh
    018db9d28a0e3ea17e291a2508cfa863  xp2_warm.sh
    288a5afd93f756282670a25505515fe4  preflight_local.sh
    4c70d6f4cb5431bdeb166543f1ca61ad  test_xp2_local.py

Other read-only context hashes at inspection:

- Prior review: 90c644db3f57d253a6b99386dc7272ba.
- Batch 0766–0768 report: 1673e5864fd94639c61ba814820dc332.
- dev/kb/xp2_softmax_pair_2026-10-31.md: 648e55787a75c669ecb030b624163a0a.
- dev/kb/h200_batch0766_0768_2026-10-31.md: d6099565b72b88ff2c14c845d6976919.

Job 0768 established the bounded 192 eager diagnostic passes reported in that adjudication, followed by the host-side invalid sum overload before graph creation. Identical kernel source preserves that historical evidence; it does not establish a new binary identity or a v2 graph pass. A new build and the changed timing/graph path must execute their own gates.

## Severity-ranked findings

### R1 — P1, blocks A and B: children survive both normal completion and catchable-signal cleanup

**Locations:** xp2_warm.sh:14–18,26–29; xp2_job.sh:25–34,47–55; prereg:26. Compare XP1 warm-v2 launcher:48–52,73–135,156–189.

Both step functions clear CHILD immediately after wait, without sweeping descendants. EXIT cleanup therefore has nothing to kill after a normally exited step, including one leaving children in its original process group. On a signal the code kills only the remembered process group; setsid escapes that group. The grace loop tests the leader PID, not all group members, so its claimed 12-second descendant grace is not independently established either. Neither shell is a subreaper, checks ancestry, reaps adopted children, or checks survivors after each normal child exit.

**MEASURED actual-shell seam:** exact copied xp2_warm.sh, with the same stub-executable seam as the supplied suite, returned **0 / COMPLETE warm-only PASS** while a TERM-resistant child was alive, both for an ordinary same-group child and a session-escaped child. In the escaped-child signal case, shell exit was **143 / INCOMPLETE**, but the child still lived. The independent CPU proof wrapper adopted, killed and reaped those children. This was not an isolated call to a test-only step helper.

Evidence: boundary_results.json entries warm_same_group_normal, warm_setsid_normal, warm_setsid_signal, and their retained directories recorded there.

**Cheapest fix:** use the already reviewed checked Linux subreaper/ancestry sweep design, or an equally effective independently tested containment boundary, for each normal/failing child exit, signals and finalization. A normal step leaving a live descendant must become INVALID even after cleanup. Latch repeated signals during escalation; reserve cleanup time; record survivors. Process groups are useful but do not replace this. As in the XP1 review, this is a normal catchable-TERM requirement, not an impossible promise to run cleanup after SIGKILL or overcome uninterruptible I/O.

### R2 — P1, blocks B: the “strict complete flush” gate accepts arbitrary work, absent streams, and another CUDA context

**Locations:** xp2_nsys_report.py:31–45,55–74,89–90,102–120; prereg:23,29.

The sequence/count and finite-duration checks are real repairs. But “flush” means the sum of **any** preceding rows whose stream string equals the pair kernel's stream string and whose durations sum to at least 30 us. Names, reduction stages, input coverage, device, context and process are not recognized or matched. Empty stream strings compare equal. CUDA stream numbers are not globally unique across contexts. A partial reduction followed by unrelated work can satisfy the same predicate. Duration alone does not prove a read of the complete 256 MiB input.

**MEASURED parser boundary:** control, replacement of every reduction with unrelated_busy_spin, removal of every stream ID, and distinct Ctx values for the flush/pair rows with the same stream ID each returned **0 / sequence PASS / 32 cells**.

**MEASURED whole-shell boundary:** only the CPU nsys-stats stand-in was changed to emit unrelated_busy_spin instead of reduction names. The real xp2_job.sh, real nsys reporter and real analyzer returned **0 / PAIR_GAIN / COMPLETE**. Evidence: shell_results.json full_wrong_flush; full_wrong_flush.log. This reproduces the release failure through the actual shell seam.

**Cheapest fix:** require nonempty parsed device/context/process/stream identity; match all flush stages to each replay in that identity; recognize the complete expected reduction sequence with explicit full-buffer provenance/configuration, rejecting unknown, missing, short, overlapping or out-of-order stages. If the trace cannot encode that provenance, emit explicit producer markers/receipts binding the reduction to its input bytes and full sequence; do not substitute an arbitrary duration proxy. Preserve exact arm order, 192 launches = 16 arms × 2 shapes × 6, and the exact 32 cell keys with six reps each. Keep this pass separate from unprofiled timing.

The lane SVG is now a real trace-derived visualization with actual stream strings and time-scaled boxes, rather than the inferred floor comparison. However its stream identity is incomplete, “flush/other” conflates operations, wait_after uses the next global row, and the first selected flush can be truncated to its last row. Fix those when binding the complete reduction; label inferred wait reasons, render every operation in the selected interval, and use cross-stream arrows only where an actual dependency is evidenced. No measured stream picture from hardware exists in this review.

### R3 — P1 for B's mathematical claim, not a blocker of a properly bounded diagnostic A: corrected BF16 terms do not prove the advertised worst-case bound

**Locations:** xp2_ref.py:50–63,147–166; prereg:14–19.

The main repair is substantive: u = 2^-8 and the isolated P-rounding + final-output-rounding contribution 2u+u² are correct when the denominator and other operations are exact and normal-range assumptions hold. K and max-absolute-logit M are general input quantities; the formula is not a lookup fitted to job 0768. The midpoint adversary is implemented, exercises both groupings/chains, and refutes v1 while passing v2.

**MEASURED CPU:** 112 lane-model cases pass, maximum error/screen ratio **0.630**. The midpoint case at K=1024 has error/cond **0.00520833**, v1 tau about **0.00418**, v2 tau about **0.00846**. Those are model observations, not a proof of hardware arithmetic or a rescued v1 attempt.

The explicitly unproved tensor-core per-add relative truncation assumption remains. There is also a concrete false intermediate envelope: for the existing extreme/A warm case (QG=8, seed 20261039, K=1024), M=1004.103515625 gives the claimed log2e*M+128 envelope 1576.6152, while tile 11/query 6 has score -1004.103515625 and new max 1002.9913940, giving |score*C-new_max*C| about 2895.6258. This exceeds that stated envelope even allowing FP32 rounding. Evidence: exponent_envelope.py/.json. These negligible-weight underflowing terms need separate treatment; the witness refutes that derivation step, not the final numerical screen. Moreover, the displayed derivation still adds first-order budgets without proving the complete normalized error bound even conditional on that assumption. For numerator absolute error a*l*cond and denominator relative error b<1, exact division alone requires **(a+b)/(1-b) * cond**, before final rounding. Repeated roundings generally require a product/gamma bound, not a bare n*epsilon. Perturbed probabilities alter numerator and denominator together; a common scale cancels within an update but cannot simply erase errors in relative weights across updates. FTZ/subnormal cases also need an absolute-error treatment and stated input domain. The source supplies no argument showing that its additive slack dominates all those effects over the actual K/M domain, including K=65536. I have **not** found a concrete v2 hardware/model counterexample; the issue is an unestablished guarantee, not a claim that these fixed cases must fail.

**Cheapest fix:** keep the exact fixed threshold as an explicitly conservative **diagnostic acceptance screen with no worst-case guarantee**, remove “derived, not screened” / “worst-case derivation” claims, and retain the tensor-core/model limits. Alternatively supply a full conditional derivation with denominator, composition, division and underflow bounds before sealing. A screen failure is INVALID and must be diagnosed without attributing it automatically to a tensor-core-assumption violation or changing the threshold to recover the data. The long-graph check is only a gross-error sanity screen; the seven eager scenarios provide the smaller-K sensitivity. Passing neither establishes universal correctness nor unchanged SGLang bits.

### R4 — P2, blocks the stated B budget: the shared deadline does not cover the full job

**Locations:** xp2_job.sh:22,43–46,47–55,70–71,78–83; xp2_warm.sh:11–15,26–31; prereg:26.

Full-job caps now have honest source arithmetic: **1335 s** for the nine capped stages, plus the advertised **60 s** analysis reserve = **1395 s**, below 1500. Expected runtime is correctly unmeasured. Each step uses min(stage cap, remaining minus reserve). But hardware queries, P4, logger shutdown/waits, final analysis and closure are outside step/deadline enforcement. Reserving 60 seconds does not bound analysis to 60 seconds. The shell can publish success after its own claimed deadline. The 28m queue timeout is an outer truncation limit, not the internal 1500-second guarantee.

**MEASURED actual-shell seam:** cap reduced to 20 s, reserve 1 s and minimum stage 1 s; the stand-in delayed only the actual analyzer invocation by 22 seconds and then exec'd the **real analyzer**. Result: **38.365 s**, exit **0**, PAIR_GAIN, COMPLETE; shell itself printed “elapsed 38s of 20s”. Evidence: shell_results.json full_deadline_overrun and full_deadline_overrun.log.

**Warm budget, as actually sealed:** build cap is **120 s**, not 300 s (warm.sh:28); warm cap is 480 s, with remaining-time clipping and a 20-second launch minimum. The helper's internal 900-second compiler timeout cannot extend that outer cap. Nominal work caps are therefore **600 s**, not 780 s; a proposed 300+480 replacement would need to clip warm to the actual remainder or be resealed/rebudgeted. The 660-second clock is not an unconditional whole-script wall bound: the kill grace and uncapped final hash/cleanup also consume time. A 14m queue does not turn a 780-second independent-stage allowance into a 660-second internal cap.

**Cheapest fix:** use one monotonic absolute deadline for every operation, including hardware/P4/analysis; enforce an analysis deadline and a real cleanup/closure reserve; refuse COMPLETE after expiry. Preserve the declared 660/1500 scopes or get a newly sealed explicit budget. R1's cleanup must run after every child and in the reserved final window.

### R5 — P2, B clock-coverage blocker; separate profiler limitation: a dead logger can leave later cells unobserved and still certify VALID

**Locations:** xp2_p4.py:29–41,45–83; xp2_run.py:342–354; xp2_util.py:103–109; xp2_job.sh:45–46,65–77; xp2_analyze.py:170–182.

Good repairs: both producers use nvidia-smi's own timestamp format/clock; setup and eager numerics precede the windows; only in-window busy samples count; supported **1830/3201** expectations and slowdown bits are checked; P4 is called immediately after each block and a nonzero result stops before the next block. Floors use each block's recorded SM clock. There is no demand here to restore the unsupported 1980 clock target.

Remaining liveness gap: all windows are unioned, and 30 busy samples anywhere in that union suffice. There is no per-window coverage, cadence/end-of-log check, logger-alive test, exact cell identity, or check that the P4 windows equal the raw receipt's windows.

**MEASURED:** eight non-overlapping valid windows, 30 correct busy samples only in window 1, zero samples in windows 2–8: **VALID**, n_inside=n_busy=30. Evidence: boundary_results.json p4_dead_logger_after_cell1. A logger dying after cell 1 can therefore certify the following cells' clocks without observing them.

**Cheapest fix:** retain the preregistered aggregate 30-busy requirement, but also check logger liveness and sample cadence/coverage across every identified clean window, reject missing coverage, and bind the exact window keys/timestamps to the raw timing receipt. Do not invent a post-data relaxation if short cells have inadequate sampling. Keep supported-clock root readback before timing; busy readback is complementary evidence.

**Separate issue:** the mandatory nsys pass has no own smi/P4 log (job.sh:73–77). This does not retroactively invalidate the clean B1/B2 clock samples, and it is not relevant to A. It leaves the separate profiled per-operation times without their own clock qualification. Add a separately bounded log/clock receipt for that pass, or explicitly limit its timing interpretation; do not borrow the earlier blocks' P4 certificate. The correct durations/waits still need R2's trace validation.

### R6 — P2, B receipt-contract blocker: counts are stricter, but exact schemas and profiler-result identity are not enforced

**Locations:** xp2_analyze.py:123–165,185–220; xp2_run.py:429–456; test_xp2_local.py:90–119,122–128,269–277.

The analyzer really rejects inf/NaN timing samples, lengths other than 200, missing per-cell arms, missing numerical/graph rows, non-PASS nsys, wrong cell counts and mismatched schedule-SO identities. It does not, however, compare numerical tuples to the expected 16×7×2 Cartesian product, graph tuples to the expected 32 arm/shape pairs, or nsys cell keys/schedule to the exact expected set. Numerical ratios/K are unchecked. It compares the schedule's SO hash, but not nsys_kernels.json's SO hash.

**MEASURED actual analyzer:** a valid control returns PAIR_GAIN. Prefix every numerical scenario with an unexecuted name while keeping 224 unique rows; replace all numerical ratios with NaN; or change only nsys_kernels.json.so_md5 to OTHER: **each still returns PAIR_GAIN with no invalid reasons**. Evidence: boundary_results.json schema_wrong_case_names, schema_ratio_nan, nsys_report_other_so. This is not a claim that the sealed real producer currently emits these mutations; it disproves the advertised general strict-consumer gate.

**Cheapest fix:** exact expected keys and types, no extras/duplicates, finite nonnegative diagnostic ratios consistent with ok, expected K per chain/shape, exact graph and nsys schedules/repetition identities, and identical report/schedule/build SO hashes. Exercise malformed input through the real CLI as well as direct analyze; safe INVALID handling in main is already an improvement.

The supplied “net/gross disagreement” test only breaks gross-minus-net identity and expects INVALID; it never tests a valid common-overhead receipt whose statistical classes differ. I independently tested that actual boundary too: a valid synthetic common-overhead receipt with gross EQUIVALENT and net GAIN/UNRESOLVED yields PAIR_UNRESOLVED with no invalid reasons (net_robustness_result.json). The robustness classification itself works; the supplied test coverage was incomplete.

### R7 — P2, closure gap for both scopes: path hashes are not complete build/load/post-run closure

**Locations:** xp2_warm.sh:22–32; xp2_job.sh:38–41,78–81; xp2_util.py:59–71; xp2_build.py:12–15; xp2_run.py:123–125,416–419,450,459; xp2_analyze.py:78–94,133–153.

Warm correctly reasserts the root-supplied manifest digest and every source entry before and after execution. Full asserts that root anchor only before loading; final analysis compares mutable current-manifest bytes with the copied manifest and their listed files, without reasserting the independently supplied root digest. The prereg's sample M=$(current manifest hash) is a discovery operation, not an executable assertion of the reviewed literal seal; root must assert the fixed reviewed value before queueing and in the eventual payload.

The build records the explicit -O3/-std=c++17/compute_90a→sm_90a/-DXP2_MINB/shared/PIC command and source/SO digests. Full analysis checks source and receipt hashes/MINB, but not actual final SO bytes, exact command/arch/MINB flags, or mapped-object identity. ctypes loads a pathname, cuobjdump later reads that pathname, and hashes are taken later. There is no load-map/inode or mapped-memory hash receipt. Source equality is not fresh-binary equality.

**MEASURED:** adding different xp2_minb2.so bytes beside otherwise valid analyzer receipts does not affect PAIR_GAIN. **Actual warm shell seam:** its supplied-style successful CPU stub produces no warm_timing.json graph receipt and no arm_info.json, yet the shell reports COMPLETE warm-only PASS. Evidence: boundary_results.json postbuild_so_replaced; shell_results.json warm_no_graph_receipts. The latter exposes the missing independent closure validator; it does not assert that unmodified xp2_run.py skips its graph branch.

**Cheapest fix:** after containment, require the actual warm terminal success plus static/224-case/32-graph/arm metadata receipts, compare final SO files to build hashes, validate exact build flags, record canonical loaded path/stat/mapping identity and hash around loading/disassembly, and reassert the independent root digest plus all files at completion. Do not describe path hashes as mapped-memory hashes. Full should check the warm graph receipt too. A renamed/resealed package and its copied manifest cannot replace the independent reviewed root anchor.

### R8 — P2/P3, B interpretation/control gaps: block disagreement can yield a headline gain, and the stamp exception allows other operand changes

**Locations:** xp2_analyze.py:257–267; prereg:22; xp2_run.py:45–58.

**MEASURED aggregate boundary:** NB1 short/long and NB2 short gain in both blocks; NB2 long gains in B1 but loses in B2. Analyzer returns **PAIR_GAIN**, with NB2/long=BLOCK_DISAGREE. This conflicts with prereg's “PAIR_UNRESOLVED … including a block disagreement” and conceals a directional LOSS in one block behind that label. Evidence: disagree_result.json. Cheapest fix: make the advertised disagreement precedence explicit and implement it before aggregate gain/loss selection; preserve complete per-block results.

The twin listing comparison is a substantial repair over histogram-only equality: ordinary same-count compute-operand changes are rejected. But the exception regex discards the destination register/opcode distinction. **MEASURED:** @!P0 MOV R7, 0x110 versus @!P0 MOV R99, 0x111 returns an empty error list. This is not “only the TAG immediate differs.” Cheapest fix: normalize only the expected immediate; require every other token, predicate, register and opcode to match, and validate the expected NB/G/TAG stamp. This is P3 for current source: independent runtime stamp checks provide another guard, and the saved preflight SASS passes. It remains an overclaim in the general gate.

## Old F1–F8 disposition

| Old finding | Actual repair and remaining boundary |
|---|---|
| F1 profiler failure permits success | Nonzero profile/stats/report and missing binary now fail-stop; missing/failed/short nsys rejected. R2 and R6 still let invalid profiler provenance reach success. |
| F2 false numerical bound | Correct BF16 u/compound BF16 term, general K/M term, explicit TC assumption, midpoint regression. R3: still no complete worst-case proof; fixed diagnostic screen is acceptable with honest limits. |
| F3 wide CI treated as equivalence | Fixed: EQUIVALENT requires CI wholly inside [0.98,1.02]; wide CI is UNRESOLVED. Gross/net agreement is required. R8 is an additional aggregate-disagreement defect. |
| F4 arbitrary headline/no eligible cells | Fixed headline NB1/2 and both mandatory in warm/B1/B2 receipts, four cells. NB4/8 informational. Missing isolation becomes INVALID in analysis, but not early: producer SASS/static isolation reasons are nonfatal, so full can still run all later stages before rejecting. Move mandatory headline isolation to producer fail-stop too. |
| F5 nonfinite/count acceptance | Fixed for timing arrays: exactly 200 finite positive gross/net values, exact four-arm per-cell sets, cardinality checks for 224 numerical and 32 graph rows. R6: expected tuple identities/schema remain unchecked. |
| F6 false budget | Honest cap sums and remaining-time clipping replace old 44min/20min mismatch. R1/R4: descendant containment and complete wall-clock deadline are not repaired. |
| F7 external/unwindowed P4 | P4 is inside the seal, nvidia-smi timestamps/window filters and 1830/3201/slowdown gate implemented, immediate P4 fail-stop, block-specific clocks. R5/R7: coverage/liveness and independent full post-anchor/load closure remain. |
| F8 scalar kernel called empty graph | Corrected in functional timing/report: gross headline, named scalar-add replay control, net robustness and stored gross-minus-net identity. Helper module docstring still says empty-graph overhead; no separate drift limit is imposed by v2. |

No full serving/J2 gate is being smuggled into any of these dispositions.

## Timer, source, and interpretation checks

- **New sum call:** xp2_util.py:131–147 allocates a full **268,435,456-byte** float32 input and assigns the reduction result to self.sink, keeping that result alive. The sum is an actual tensor reduction, not a no-op or cached scalar. A direct CPU invocation on that full input returned 67,108,864 and a new scalar output allocation (4 bytes). This repairs the exact unsupported-overload crash; it does not prove the CUDA implementation.
- The new assignment allocates a scalar result each call, rather than reusing the original sink. Installed Torch CUDA Reduce.cuh:1258–1266,1368–1376 also conditionally allocates global-reduction and semaphore buffers and enqueues their memset. Therefore “preallocated/no-workspace/no extra operations” would be false; exact selected H200 implementation and allocator effects require the separate trace. The allocation/flush occurs outside captured pair graphs and before the start event. Timer event records, flush reduction and replay use the current stream in source; Rig.launch passes that current stream explicitly, including the graph capture stream. Capture/runtime interoperability is still the empirical first warm gate.
- The **CLAIMED** ideal full-HBM read floor from TASK.md's 4.8 TB/s is **55.924 us** for 256 MiB (script arithmetic in extra_cpu.json), excluding reduction/write overhead. A 30us unrelated kernel cannot prove this memory transfer. Cache residence, actual bytes and chosen reduction sequence must be stated; no HBM measurement is established here. The clean consumer repeats a tiny staged ring, so this external cold-L2 flush is not a claim that every inner tile comes from HBM.
- Source has not changed: prior score/key coverage, shared ownership, ldmatrix/mma mapping, alpha routing, odd-whole-tile tails and state carry reasoning still applies. No new async-copy/mbarrier/split-K-atomic path exists. Existing checksum sums are not a collision-free proof of every replay's elements. The model still differs from hardware ex2/TC/FMA behavior.
- A/A arms have separate symbols, buffers and graphs. The fixed 200-round rotation/reversal balances order; the suite exercises the real do_timing producer on fake graphs and the real analyzer. Scientific evidence remains one GPU specimen/two process blocks with a fixed synthetic ring and bootstrap assumptions, not all serving batches.
- The op/floor report now calls whole-kernel deltas STATIC and avoids attributing realized issue time to them. xp2_pipes.svg is explicitly INFERRED; nsys_lanes.svg is the trace view. Full timing still needs correct per-operation waits/reasons/flushes and memory/compute-floor provenance from R2/R5. No clean timing, HBM throughput, or performance gain was measured by this reviewer.

## CPU verification and evidence

**MEASURED:** all **54 supplied CPU tests passed**, **149.086 s**, no failures/errors/skips reported. This includes the actual full/warm shell stubs, real producer-schema exercise, numerical model/midpoint/bug injections, SASS gate, finite/count controls, P4 failures, profiler failures and the simpler hung-step/TERM cases. Those simpler containment tests use a sleeping direct process, not resistant descendants, explaining why they pass alongside R1.

Reproduction of the supplied CPU suite only (NOT the compile preflight):

    CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1 \
      .venv-judge/bin/python -I -B -m unittest discover \
      -s /tmp/xp2_v2_review_sol.GL3hoQxJ/pkg -p 'test_xp2_*.py' -v

All added mutations were confined to isolated copies/synthetic inputs/executable stand-ins. They exercised the actual parser/analyzer or the actual copied shell seam with real consumers; no shared package was patched to force a test-only success/failure.

Evidence root: **/tmp/xp2_v2_review_sol.GL3hoQxJ/**:

- tests.log — full 54-test output and numerical observations.
- boundary_proofs.py/.log, boundary_results.json — trace, schema, SO, P4, stamp and resistant-descendant proofs with valid controls.
- shell_proofs.py/.log, shell_results.json, full_wrong_flush.log, full_deadline_overrun.log — whole-shell provenance/deadline bypasses and missing warm graph closure.
- disagree_proof.py, disagree.log, disagree_result.json — aggregate block disagreement.
- exponent_envelope.py/.json — concrete false intermediate envelope in a pre-existing extreme case.
- net_robustness.py/.log, net_robustness_result.json — valid common-overhead class-disagreement control.
- extra_cpu.py/.log/.json — actual full-size CPU sum/allocation, unexpected failed device enumeration, floor arithmetic and saved-SASS inspection.
- *_location.txt — exact retained isolated shell-fixture directories and their receipts.

The saved preflight SASS at /tmp/opencode/xp2_v2_preflight/xp2_m2.sass has MD5 73761b961206d692aad60dc9de800001; the v2 gate accepts it. This is a read-only inspection of an existing disassembly, not a fresh compiler invocation, a new binary provenance certificate or hardware execution.

All intentionally surviving proof children were killed/reaped by the independent CPU wrapper, not by the defective reviewed launchers. Final integrity/cleanup verification follows below.

## Final integrity and handback

Final readback **2026-10-31T14:47:05Z UTC**, after live date -u: manifest da29784b49f478ab75b49509449638b5 and prereg f938497b046a24d13961d76f132022ca unchanged; **all thirteen entries match**. Prior review, batch adjudication and both KB hashes above are unchanged. Both reviewed shell scripts pass syntax-only bash -n. All CPU jobs finished. The three intentionally leaked child PIDs have no remaining /proc entries; final_integrity.json records the checks. No shared implementation/KB/candidate/receipt was modified. The only shared-tree write by this reviewer is this report.

**Handback: A HOLD; B HOLD conditional on a future properly released A PASS, with independent B repairs still required.** Do not queue either exact reviewed script on the strength of the 54 green tests or unchanged kernel source. No post-data threshold recovery or rerun is implied.
