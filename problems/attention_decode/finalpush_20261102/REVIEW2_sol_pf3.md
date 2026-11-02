# CLEAN-TO-SUBMIT — submit-grade DELTA review of hard3_pf3

Reviewer: Sol, independent of the Opus builder. Completed 2026-11-02 14:49 UTC (`date -u`).
Brief: `dev/research/FINAL_PUSH_20261102/BRIEF_SUBMIT_REVIEW.md`, with Yannic's explicit pf3 delta scope.

Target MD5 **verified first and reasserted before this report**:
`cand_hard3_pf3.py` = **`69bc91ed5172cf83d85e0d78cb9bcdca`**.
SHA-256: `21d056982b7e352857ced61e179312fd69b8a900418810198d94856d22f45433`.
Parent: `cand_hard3_pf2.py` = `10435b1cf10c0b528166645dfe8b664e`.

**Verdict: CLEAN-TO-SUBMIT for this source delta. No remaining code/rules blocker found. Both pf2 blockers are
closed.** The three role-split CTA-barrier sites now use the appropriate non-aligned instruction; their arrival
sequence and ordering are preserved. The rebuilt key-space guard covers the padded intermediates and rejects all
three earlier overflow witnesses. Scored/test/nearby routing is unchanged.

This is a review verdict, **not an assertion that the submit gates have passed**. Before submitting this hash,
the orchestrator still needs the exact-file judge check, a zero-error exact-file H200 synccheck, the separate required
2,000 queued CUDA-graph replays per scored shape versus synced runs, the other-vendor review, and the final hash
assertion. None of those runtime gates was run here. A parent's judge draw or the local non-WS tests cannot substitute.

## Blockers

None found in the pf2-to-pf3 delta or the requested inherited barrier/key-index audit.

## B1 closed: barrier protocol, all kernel families and both q_lens

The helper at `cand_hard3_pf3.py:928` emits `barrier.sync 0` with a compiler memory clobber. The replacements are at
`:2010`, `:2209`, and `:4234`; non-WS code at `:4235` retains its original `__syncthreads()`.

PTX distinguishes the non-aligned form from `bar.sync` / `barrier.sync.aligned`. Omitting the count retains CTA-wide
participation; completion retains the ordering of earlier memory operations among participants. The common-PC
alignment promise is removed. This is supported on the H200 target. See NVIDIA's
[PTX bar/barrier specification](https://docs.nvidia.com/cuda/parallel-thread-execution/#parallel-synchronization-and-communication-instructions-bar).

### Arrival and progress argument

- The role split at `:4912-4932` is on a warpgroup boundary: q1 has 128 consumers + 128 producers; q8 has 256
  consumers + 128 producers. No warp straddles the role branch.
- Both roles execute `run_segments` at `:4797-4817` against the same immutable shared segment list, request lengths,
  `nseg`, and `s0 < s1` predicate. Neither role can add or omit a segment independently. The new guard leaves the
  already-reviewed universal `B <= MAXSEG = 64` native flat restriction intact.
- Every executed segment has one matching start-barrier generation, unless both roles skip it through the same
  `skip_init_` argument. The q1 first-segment EARLYBAR case initializes its stage barriers at `:4496-4504` before
  the common prefix/list barrier at `:4606`; both roles skip the segment-start barrier for that case. Subsequent
  segments initialize on consumer thread 0 and both roles enter the non-aligned start barrier.
- Every executed segment has exactly one matching end-barrier generation. Producer `cp_wait<0>()` remains before
  its end barrier (`:2208-2209`). Consumers finish the tile work, WGMMA waits where applicable, reduction/finalization,
  and then enter their matching end barrier (`:4234`). The producer cannot overwrite the next segment's staging
  while consumers still use the previous one. `OKC_CONT=0` and `OKC_DYN=0` prevent alternate protocols here.
- The helper changes neither mbarrier counts/phases nor the full/empty-stage handoff. Barrier 0 does not collide
  with the consumer-only barrier 1, producer-only barrier 2, or per-head warpgroup barriers 3/4. Empty flat CTAs
  bypass segment execution together; only consumers enter the consumer-counted flat finalize. Producers may exit
  after their last segment because no later CTA-wide barrier needs them.

This establishes matching arrivals and no new barrier-induced deadlock in the source protocol, assuming valid,
stable call metadata and completion of the unchanged async operations. It is not a hardware liveness measurement.

### Independent barrier inventory

I searched every `__syncthreads`, `csync`, `wgsync`, inline named barrier, and cluster barrier, then followed its
enclosing template/role/branch conditions. The audit includes both flat kernels and the per-request MODE instances
1/2/3/5/7/9/11/13/15 for L=1 and L=8, including empty splits and SPEC retry paths.

| Barrier family | Disposition |
|---|---|
| Role-split CTA barrier 0 | Exactly the changed segment-start and producer/consumer-end sites. Both roles use the new helper. No residual `__syncthreads()` is reachable in a producer-specific segment copy. |
| Flat prefix/list barriers (`:4606`, `:4781`) | Before the role split; one common CTA instruction. `fpart` is compile-time uniform. Optional W0/PGCONT barriers (`:4684`, `:4712`, `:4752`) are compiled out by the shipped constants. |
| Consumer `csync` / barrier 1 (`:930-932`) | One consumer code copy, count NT. Tile/new-row predicates (`ws_acquire`, `patched`, `i == 0`) are consumer-uniform; epilogue predicates are uniform as well. q1 head/key-half branches reconverge before the barriers. Producer code does not use this ID. |
| Producer barrier 2 (`:2040`, `:2194`) | Only q1 page-index-ring producers, count NP, one common producer instruction per generation. PTR site `:2106` and DYN sites `:4867`, `:4886` are compiled out. |
| `wgsync`, IDs 3+head (`:920-921`) | Four warps per head, count 128; same copy for those four warps. The active q8 PK2/LSYNC barrier at `:3525` follows the reconverged rare-offset branch. Per-request LSYNCN at `:3608` is on the uniform `kk == 0` iteration. No barrier is inside the warp-varying offset-adjustment branch. |
| TURN IDs 5/6 | `OKC_TURN=0`, compiled out. F2/S2/PTR/continuous/dynamic alternative protocols are likewise disabled. |
| Per-request CTA barriers | No producer role. Prologue, tile loops, epilogues, SPEC mismatch (`:2524`), and empty-cluster split (`:4440`) use CTA-uniform conditions. Separate SPEC success/retry copies do not mix threads within a CTA. |
| Cluster helpers (`:1402-1421`, `:1530-1567`) | No producer role; common CTA/cluster call sites. Empty and nonempty splits both reach their cluster protocol. The shipped `_plan` does not select clusters: q1 sliding is handled by its plain branches, and q8 has `OKC_PLAIN8=1`. |

### SASS, spill and compiler fallback inspection

**MEASURED here, retained artifacts; no new compile:** reconstructed each exact device-TU cache key from the AST's
CUDA source, implicit headers, and recorded compiler flags. They identify the two retained dumps in
`sass/pf3_vs_pf2/`:

- pf2 TU key `ea3acfc70a86a9d33e8c5018fe3fb0e65b37839f1b7a2c9b841861311d05aef6`;
  SASS SHA-256 `ebf926dbcdb41388c2958a1fd5a2ad991d05dd5873ea640213a70da6588aaecd`.
- pf3 TU key `7ad0434a775973c1334549c983caf3b7ed8ee653495ed33c7147d7eda892afed`;
  SASS SHA-256 `053bf518845f669a1e2ff8d28ffccb170b0c909f2048e327b57090ec7da68b8c`.

Recomputed all **20/20** entry-kernel instruction hashes against each preflight JSON. Comparing entire function
bodies, including instruction encodings/control words, confirms **18/20 byte-identical kernels**; only
`attn_kernel<1,true,0>` and `<8,true,0>` differ.

For q8, the two common pre-role CTA barriers are at +0x0ff0 / +0x42f0. Consumer start/end are +0x4ae0 / +0x135c0;
producer start/end are +0x16370 / +0x17cd0. For q1, the common prefix barrier is +0x2470, consumer start/end are
+0x2b60 / +0x9860, and producer start/end are +0x9d60 / +0xbde0. These account for all main-path barrier-0 sites.

The q8 main-path spill is `STL [R1], R2` at +0x4760 and `LDL.LU R6, [R1]` at +0xfab0. It is an integer temporary
in thread-local stack storage, not a shared stage or asynchronous MMA accumulator. Its main-path store/load pair
is once per consumer segment. The extra tail store belongs to shuffle reconvergence handling. The preflight records
an 8-byte stack, 8/4 spill-store/load bytes, and unchanged 80 static registers. q1 remains spill-free at 128 static
registers. Register redistribution constants and shared-memory layout are unchanged; the existing host occupancy
checks still apply to the selected instance.

The added q8 tail barriers at +0x19630 / +0x19910 are guarded reconvergence implementations of the consumer's start/end
barriers: their barrier-ID/count register is constructed as zero, and they return after the corresponding main-path
instruction (+0x4af0 / +0x135d0). They do not add an extra barrier generation or change the required participants.
Warp-uniform role/segment control does not require these divergence fallbacks on the intended path. Added shuffle
fallbacks and the local spill introduce no source-level correctness defect. The instruction rescheduling does require
fresh exact-file runtime qualification; unchanged instruction counts alone would not establish that.

**Builder-recorded, not rerun:** the minimal sm_120 role-split reproducer reports 1,472 synccheck errors and a launch
failure for the aligned control, and zero errors with the pf3 helper
(`synccheck/role_barrier_repro_v2_synccheck.out`). This supports the repair; it is not exact-file H200 evidence.

## B2 closed: all relevant key-space intermediates are bounded

`_fits` at `cand_hard3_pf3.py:5490-5507` computes the bounds with Python integers, before native dispatch. For valid
problem metadata, `seq + L <= K = max_pages * page_size`. On H200, all shipped plans have at most 264 splits,
including the tuned 252-split case, while `N = max(2*SMs, 1024)` is 1024. There is no native-dispatch bypass in
`kernel_fn` at `:5510-5513`.

The per-request condition `2*K + 128*N + 4096 < 2^31` provides ample headroom for:

- `seq+L`, sliding lower bounds, `n_keys`, and `n_keys+n_splits-1` before the initial division/16-key rounding;
- `n_keys+63`, the tile-ceiling numerator `ntl`, the magic-division quotient shifted by 6, and `split*chunk`;
- **the unclamped** `lo + split*chunk + chunk`, not just the clamped endpoint;
- active tile row positions, one-tile-end calculations, and the bounded pipeline lookahead;
- the cooperative `n_keys + chunk - 1` numerator at `:4053`, and key-count merge additions.

In particular, with `n` splits, the ceil-reciprocal tile division can overestimate its mathematical quotient by
at most one in this admitted range. Thus `chunk <= (n_keys+63)/n + 128`, giving
`lo+n*chunk <= K+63+128*n` and `n_keys+chunk-1 <= 2*K+191`. This explicitly covers the padded split endpoint and
the cooperative numerator that defeated pf2. The initial floating-division temporary has comparable headroom;
the active TCHUNK path replaces it before using split endpoints. Active stage counts are 3/4, and the guard's
additional margin also covers the more conservative lookahead model used below.

For flat full layers, `B*K + (B-1)*600 + 4096 < 2^31` bounds the complete nonnegative prefix sum, virtual SEGK
coordinates, fpart/generic binary-search comparisons, and int narrowing of the shares. Products for `c*T/G` are
formed in int64 before narrowing. Segment-local positions remain within each request's K plus bounded padding.
SEGK is 400/600, and B<=64 prevents list truncation. Sliding batches do not need a batch-summed key bound.

Other index limits are retained: qkv/page-table/output element counts, B/pair counter-slot cap, native workspace
size checks, and 64-bit cache-offset fallback. The key-space claim assumes valid page/length/cache metadata; it
does not claim arbitrary tensor contents or arbitrary external `_launch(**override)` arguments are supported.

**MEASURED here, CPU/meta only:**

1. Reran `pf3/g2_check.py`. All three earlier witnesses are admitted by pf2 and rejected by pf3: B1/q1 and B1/q8,
   page 64, K=`2^31-64`; B1/q1, page 1, K=`2^31-2`. The earlier cooperative overflows reproduce as
   2,156,005,375 / 2,156,005,437. All **40** admitted-boundary configurations have zero modeled overflows, and the
   next page is rejected. Largest admitted per-request K is 1,073,674,239.
2. Independently checked **28,672** integer-envelope cases over every split count 1..1024, small/tile/boundary/random
   key counts, zero and maximal lower offsets, and conservative tile lookahead. Zero overflows, no undersized
   total split coverage. Maximum examined value was 2,147,348,478, below `2^31`. This supplements the source bounds;
   it is not a GPU measurement or an exhaustive input-value proof.
3. Called the actual loaded `kernel_fn` with meta tensors and native/fallback marker functions. All three overflow
   witnesses select fallback, all **28/28** scored/test shapes select native, and six admitted-boundary/one-page-beyond
   pairs select native/fallback as intended.
4. Reran `pf3/route_check_pf3.py`: **2,279/2,279** identical routes/plans, zero differences, **28/28** scored/test
   controls unchanged. Independently expanded the context-80K sweep to every batch **1..512**, both q_lens, both
   layers, TP8/DP, page 1/64: **8,192/8,192** identical routes. The extreme guard does not reject any exercised
   scored/test/nearby shape.

The newly rejected extreme capacities use the AST-identical complete PyTorch fallback. Its BF16 boundaries,
cache-write-before-attention order, dense causal/window coverage and graph-compatible shape routing were reviewed
in `REVIEW2_sol_pf2.md`; no fallback math or memory-access change occurs here. The parent MAXSEG repair also
remains intact. Large fallback allocations/performance remain a limitation, not a measured capability claim.

## Nothing else changed; rules and portability

**MEASURED here:** reapplied all seven exact-once generator substitutions entirely in memory to the verified pf2
file and reproduced pf3 byte-for-byte. AST comparison finds only `_build` and `_fits` changed among Python
functions/classes. `CPP_SRC`, `_fallback`, `_launch`, `_plan`, `_TUNED`, `_flat_complete`, and every other Python
function are unchanged. The CUDA diff is precisely the helper and three conditional/site replacements above.

No new precision reduction, input-derived cache, harness access, timing-dependent routing, process/network use,
prepare-time work or switch appears. The new host predicate uses shapes/config/device properties only. It carries
over to serving as an ordinary native-index admission guard; it does not exploit scored input values. All earlier
BF16 norm/RoPE/cache-scale/output boundaries remain intact, as do every-key attention and FP32 score/accumulator
paths. This attention delta introduces none of the router, TP-reduction or MoE-layout portability violations.

Apache-2.0 text, upstream source URL/commit/copyright, and NotPellew change notices remain present. The small new PTX
helper and bound are attributed team edits; no additional borrowed implementation or NOTICE dependency is added.
There is still no `prepare()`. The retained device-only preflight compile is successful with the understood spill
WARN; full fresh host-build/judge deadline compliance for pf3 is **UNKNOWN** until its own judge run.

## Should-fix items and residual risks

1. **Evidence wording:** `FIXES_pf3.md:119-120` reports a maximum boundary-model intermediate of 2,147,479,528;
   rerunning the current script gives **2,147,479,544** at B16/q8/page1/full. Both are safely below INT_MAX. Correct
   the recorded maximum. `pf3/route_check_pf3.py:1` still says 2,167, and the description of batch 1..512 in
   `FIXES_pf3.md:122-123` should name its sampled batch set. My separate 8,192-case run above covers every batch.
   Also correct `pf3/g2_check.py`'s `plan_of` diagnostic: it applies the per-request default when labeling flat
   `coop`, whereas `_launch` enables the q8 flat cooperative finalize. This does not affect the flat key-space
   bound or route comparison; it does mean those printed `coop=0` labels are not the actual q8 flat launch mode.
2. **Do not publish the spill/schedule estimate as a bound:** `FIXES_pf3.md`'s roughly +/-0.2% cost is a model,
   extrapolated partly from another kernel. Reordered q8 scheduling has no measured performance bound here. Use
   the new exact-file judge rows; pf's 2.5749x is a parent draw, not a pf3 measurement.
3. **Sanitizer gate:** `synccheck/run_synccheck_pf3.sh:26-35` now requires successful sanitized process exits,
   correctness completion, and an explicit zero-error summary for every expected shape. The old classifier is
   diagnostic only. This closes the earlier classifier-as-pass-gate issue. Minor robustness follow-up: also check
   the unsanitized warm process's exit status at `:24-25`; currently only its completion marker is checked. The
   corrected candidate itself still needs the real H200 gate, including flat q1/q8 and per-request controls.
4. **Runtime boundaries:** the local sm_120 tests deliberately disable the WS/WGMMA paths. Their 14 q1 checks,
   fallback witnesses and identical local binaries do not exercise this barrier repair. Exact-file synccheck,
   correctness, the required queued-versus-synced soak and judge check remain mandatory. No race-free or timing
   verdict follows from this source review.
5. **Serving integration:** the inherited workspace is device-keyed, so independent-stream concurrent calls need
   isolation or serialization. The B>64 full-layer fallback is complete but can be expensive in memory/time.
   Neither limitation changed or received new H200 qualification in this delta.

Methods: read-only source/control-flow/diff inspection; in-memory AST/generator reproduction; CPU/meta routing and
integer-bound checks; exact-TU-key/SASS/hash inspection of retained artifacts; primary PTX documentation. No okc,
git, box, installs, child agents, compiler launches, GPU execution, or writes outside this report were performed.
