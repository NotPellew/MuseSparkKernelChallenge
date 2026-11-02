# CLEAN-TO-SUBMIT — second submit-grade DELTA review, pf3 (Kimi)

Review completed 2026-11-02 14:55 UTC (`date -u`). Scope: the requested pf2-to-pf3 delta under
`dev/research/FINAL_PUSH_20261102/BRIEF_SUBMIT_REVIEW.md`, with my pf2 B2 barrier blocker and Sol's pf2 G2 int32
finding as the primary correctness targets.

Target verified at review start and reasserted immediately before this report:

- `cand_hard3_pf3.py` MD5 `69bc91ed5172cf83d85e0d78cb9bcdca`
- SHA-256 `21d056982b7e352857ced61e179312fd69b8a900418810198d94856d22f45433`
- parent `cand_hard3_pf2.py` MD5 `10435b1cf10c0b528166645dfe8b664e`

**Verdict: CLEAN-TO-SUBMIT. No blockers found.** My B2 is closed on every reachable submitted kernel path, the
non-aligned barrier has the required PTX semantics and unchanged arrival/memory protocol, Sol's G2 finding is
conservatively bounded without changing scored/test/nearby routing, the delta contains nothing else, and the
synccheck wrapper really fails closed on the exercised negative paths. The exact-file H200 synccheck, judge check,
and 2,000-replay soak remain mandatory external gates; this review did not run them.

## Blockers

None.

## My pf2 B2 is closed everywhere

### The three offending sites now have the intended non-aligned form

The new helper is exactly `asm volatile("barrier.sync 0;" ::: "memory")` at `cand_hard3_pf3.py:923-928`. It replaces:

- both role copies' segment-start barrier at `:1991-2010`;
- the producer segment-end barrier, still after `cp_wait<0>()`, at `:2207-2209`;
- only the WS consumer segment-end barrier at `:4233-4235`; non-WS retains `__syncthreads()` through `if constexpr`.

The PTX specification states that omitting the thread count makes all CTA threads participate, different warps may
execute different `barrier` instructions with the same name/count, and a completed barrier performs prior memory
accesses relative to all participants while preventing subsequent accesses before completion. It also states that
`bar.sync` is the aligned alias, whereas `barrier.sync` has optional alignment. Thus this is the correct primitive,
not a weakened named barrier or an arrive-only substitute. See the primary
[PTX `bar`/`barrier` documentation](https://docs.nvidia.com/cuda/parallel-thread-execution/#parallel-synchronization-and-communication-instructions-bar).
The `"memory"` clobber also retains compiler ordering.

### Arrival counts, convergence, and deadlock reasoning hold

`OKC_CONT=0` (`:528-530`). Both roles read the same `nseg`, iterate the same list, and use the same `s0 < s1`
predicate at `:4796-4816`. Therefore each role reaches the same number of segment-end barriers. Both also evaluate
the same `!CONT && !skip_init_` start condition. For q_len 1, the first nonempty segment may skip that start barrier
under `OKC_EARLYBAR`, but it skips in both roles; its stage barriers were initialized before the common pre-split
CTA barrier at `:4497-4505` and `:4606`. Every subsequent segment reinitializes under the same condition in both
roles. q_len 8 has no early-bar skip.

The CTA sizes remain 128 consumers + 128 producers for q_len 1 and 256 + 128 for q_len 8 (`:762-767`), matching the
helper's default all-CTA count. The role split is warp aligned (`:4910-4929`). Within each role, start/end loop trip
counts and conditions are uniform across each participating warp. There is no producer early return before its end
barrier; the consumer's cluster early return is compiled out for flat WS, and its normal end barrier is reached on
the same segment sequence. Producers can leave after the final matching barrier while q_len-8 consumers enter the
consumer-only grid finalize; no later CTA-wide barrier depends on those exited producers.

Memory-protocol ordering is unchanged: consumer tid 0 initializes/fences stage mbarriers before the start barrier
(`:1995-2010`), and producers drain asynchronous copies before the end barrier. The consumer end barrier still
prevents the next segment's stage/mbarrier reuse until consumption and finalization work for that segment is done.

### Independent remaining-barrier audit

I audited all `__syncthreads`, `bar.sync`, `bar.arrive`, `barrier.cluster`, `csync`, and `wgsync` occurrences in the
submitted default configurations, not just the three diff lines:

- Pre-role-split CTA barriers at `:4606`, `:4684`, `:4712`, `:4752`, and `:4781` are common call sites for every CTA
  thread; the conditional ones have CTA-uniform conditions, and several are compiled out by default.
- In `segment`, q_len-1 `:2865` and the q_len-8 `:3193`/`:3209` CTA barriers are in non-WS branches. The direct
  `:3799`, `:3809`, and `:3831` barriers are in the pre-sm_90 q_len-8 fallback after the architecture `#else`, not
  in the sm_90 WS kernels. `:2524` is non-flat speculative code, and `:4440` is non-flat cluster code.
- `csync<true, NT>` is consumer-only named barrier 1. Its call sites are in the single consumer instantiation, and
  the conditions on it (`patched`, `i == 0`, `ph == 1`, shared `S.flag`, and related paths) are uniform over all NT
  consumers. `wgsync` synchronizes one 128-thread warpgroup whose warps share the relevant path.
- Producer named barrier 2 occurs only in the producer instantiation. The `:2040`/`:2194` sites are q_len-1 TMA-page
  paths with producer-uniform loop counts; `:2106` is under default-off `OKC_PTR`. The dynamic-queue uses at
  `:4867`/`:4886` are compiled out because `OKC_DYN=0`.
- `OKC_TURN=0`, `OKC_S2=0`, `OKC_F2=0`, `OKC_PTR=0`, and `OKC_CONT=0`; those alternate synchronization protocols do
  not introduce a submitted route. Per-request kernels use one ROLE=0 instantiation, so `csync<false>` and their
  direct CTA barriers have one common site. The host plan does not select cluster kernels on the submitted sm_90
  routes.

I found no fourth role-split CTA barrier and no cross-role named-barrier mismatch.

### Reproducer method is valid, with an explicit scope limit

MEASURED here: reconstructing `role_barrier_repro_v2.cu` in memory from `make_role_barrier_repro_v2.py` and the
verified pf3 helper reproduces the retained CU byte-for-byte. The helper is not a paraphrase. The reproducer has
three CTA barriers per segment in separately inlined role copies, producer/consumer named barriers, a post-barrier
warp shuffle, and a warp-aligned role split (`synccheck/role_barrier_repro_v2.cu:4-31`). This closely tests the
fixed alignment class rather than merely testing two unrelated barriers.

The retained output records an initially correct unsanitized old-pattern run, then 1,472 synccheck errors and launch
failure for that old pattern; the pf3 pattern has correct data in both runs and `ERROR SUMMARY: 0 errors`
(`synccheck/role_barrier_repro_v2_synccheck.out:1-11`). This is good sm_120 evidence for the barrier construct. It
is mbarrier-free and is not an exact-pf3 H200 async-protocol qualification, so it does not replace the box gate or
soak.

### SASS delta is confined and understood

MEASURED here by comparing the two preflight JSON kernel maps: all 20 kernels are present and exactly two SASS hashes
change, `attn_kernel<1,true,0>` and `<8,true,0>`; the other 18 hashes are identical. Register counts are unchanged
(128 and 80 respectively). q_len 1 has identical static counts. q_len 8 retains six main `BAR.SYNC ... 0x0` sites,
adds two out-of-line register-form barrier fallbacks, and adds the documented spill: main `STL` at SASS `+0x4760`,
main `LDL.LU` at `+0xfab0`, and tail `STL` at `+0x193b0`. Its reported spill traffic is 8-byte stores / 4-byte loads
and its stack size grows from 0 to 8; two CTAs/SM is unchanged (`cand_hard3_pf3.preflight.json:586-611`). The two fallbacks at
`+0x19630` and `+0x19910` reconverge a diverged warp before re-executing the non-aligned barrier; the role branch
itself cannot diverge a warp. The preflight WARN is therefore a performance/watch item, not a newly identified
correctness defect. Actual speed still needs the exact-file judge check.

## Sol's G2 int32 finding is closed without practical route rejection

The new guard is at `cand_hard3_pf3.py:5490-5507`. `N=max(2*SMs,1024)` conservatively covers every host plan's
`n_splits`: ordinary plans are at most `2*SMs`, the tuned single-request plan is 252, and flat plans are bounded by
`2*SMs` (`:5294-5363`). `STAGES<=8` covers even the default-off F2 configuration (`:774-776`), and SEGK is 400/600
(`:497-501`).

The source arithmetic supports both bounds:

- Per request, `n_keys+n-1`, `n_keys+63`, rounded `chunk`, `split*chunk`, and the pre-clamp `start+chunk` are below
  `K+63+128*N` apart from the cooperative numerator. Tile/index prefetch overshoot is below `K+64*(2*STAGES+2)`.
  The cooperative `n_keys+chunk-1` is below `2*K+191`. Hence `2*K+128*N+4096 < 2^31` is deliberately loose and
  covers the signed-int intermediates before any clamp or narrowing.
- Flat prefix entries are at most `B*K`; virtual `T` and `cum[b]+b*SEGK` are at most `B*K+(B-1)*600`. The share
  products use int64 before division, and their narrowed results are at most `T`. The additional 4096 margin covers
  per-segment tile overshoot. Thus `B*K+(B-1)*600+4096 < 2^31` covers the flat expressions.

MEASURED here with the builder's exact expression model: all three prior witnesses are rejected by pf3, while pf2
accepts them and forms intermediates above INT_MAX. Across 40 B/L/page/layer admission boundaries, the largest
modeled admitted intermediate is 2,147,479,528, below 2,147,483,647, with zero overflow cases and the next page
rejected (`pf3/g2_check.py`). I also independently evaluated looser algebraic envelopes at the exact K boundary for
all 40 configurations: every boundary is safe and K+1 is rejected.

MEASURED here with the actual target predicates and H200 plan model:

- `pf3/route_check_pf3.py`: **2,279/2,279 routes identical to pf2**, including 28/28 judge tests + scored shapes;
- all **16/16 tests and 12/12 scored shapes remain native**;
- nearby shapes are unchanged: 10 native and the already unsupported q_len-4 case on `_fallback`; no nearby shape is
  newly rejected.

The fallback route remains shape/config based. The new `_num_sms` query was already used by planning and caches only
a device property, not input-derived data. No precision rule, BF16 boundary, FP8 cache contract, full-key coverage,
or CUDA-graph restriction changes.

## Nothing else changed

MEASURED here: applying `make_hard3_pf3.py`'s seven substitutions in memory to the verified pf2 bytes reproduces pf3
byte-for-byte and yields the target MD5; every anchor occurs exactly once. AST comparison finds only `CUDA_SRC`,
`_build`, and `_fits` changed. The complete textual delta is the header, helper, three barrier sites, extension name,
and G2 guard. The new extension name avoids reusing pf2's compiled object.

No new import, prepare hook, host synchronization, input-value branch, data-derived cache, timing access, process or
network operation, borrowed source, precision change, or harness interaction appears. The Apache-2.0 attribution and
prior rules/portability analyses carry over. There is no prepare-time switch to gate. Device-only preflight compile
time is recorded as 13.1 s for pf3, but that is not a full host-build/judge wall-time measurement; no new deadline
risk is evident from this small delta.

## The synccheck gate fails closed

Static inspection and `bash -n` passed. `run_synccheck_pf3.sh:20-35` requires the exact candidate MD5, sanitizer
availability, the warm success marker, and, for every shape 0..6, process exit 0 plus exactly one
`SYNC_DONE i ok=True` and exactly one `ERROR SUMMARY: 0 errors`. Any failure sets persistent `fail=1`; the classifier
is invoked only on the failure path and cannot alter the explicit exit 1 (`:36-43`). The seven shapes cover flat q8
B16/B32, flat q1 B16, and four per-request controls (`synccheck/pf2_sync.py:16-24`).

MEASURED here by running the actual script with mock sanitizers in an ephemeral read-only filesystem namespace, with
no GPU execution and no repository writes:

- clean seven-shape run: exit 0 / `SYNC_GATE PASS`;
- one sanitizer report: exit 1;
- nonzero sanitizer exit despite a zero summary: exit 1;
- missing correctness marker: exit 1;
- missing zero-error summary: exit 1;
- failed reference marker: exit 1;
- warm-run failure: exit 1;
- pf2/wrong MD5: exit 1 before warm-up;
- missing sanitizer: exit 1.

The report case included a dummy extension and a classifier returning success; the gate still exited 1. This closes
Sol's diagnostic-classifier/fail-open concern in the pf2 runner.

## Should-fix (non-blocking)

1. **Qualify the inherited header claim.** `cand_hard3_pf3.py:22` still says every shape with batch <=64 runs the
   same kernels/plans as hard3_pf. That is true for the scored/test and measured practical sweep, but not literally
   for extreme shapes now rejected by `_fits`. Say "all scored/test shapes and ordinary nearby shapes" or explicitly
   except the int32 guard. This is documentation hygiene, not a code defect.

## Residual risks and gates still open

- No okc, git, box, installs, child agents, compiler launches, or GPU execution were used in this review. H200 sm_90a
  inspection used the retained preflight/SASS. The local pf3 receipt disables WS and therefore cannot qualify the
  changed kernels (`pf3/local_pf3_result.txt:23`).
- Before submit, run the exact-MD5 H200 `synccheck/run_synccheck_pf3.sh` and require 7/7 clean results, the required
  2,000 queued-CUDA-graph-replay-versus-synced soak, the judge check/speed gate, and a final MD5 reassertion. The
  barrier change is precisely the async case for which a small reproducer and source proof are not a soak substitute.
- The q_len-8 schedule reorder and small new spill have unmeasured H200 speed impact. Preflight establishes location
  and occupancy, not performance; do not infer a judge win from the claimed sub-0.2% model.
- The small-context H200 gate exercises each flat kernel but is not, by itself, a multi-segment stress test. The
  scored-shape replay soak remains important for repeated barrier generations and asynchronous stage reuse.
- Inherited device-keyed workspace reuse still assumes stream-ordered/serialized calls; independent serving streams
  need isolation or serialization. Large-batch fallback remains a correctness path, not a serving-performance fix.

**Bottom line:** the pf3 MD5 resolves both reviewed correctness blockers without a new delta blocker. It is clean to
advance to the required exact-file H200 and judge gates; do not treat those pending measurements as already passed.
