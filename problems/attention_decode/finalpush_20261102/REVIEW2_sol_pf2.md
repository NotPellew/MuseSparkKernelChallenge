# BLOCKED — submit-grade DELTA review of hard3_pf2

Reviewer: Sol, independent of the Opus builder. Completed 2026-11-02 14:20 UTC (`date -u`).
Brief: `dev/research/FINAL_PUSH_20261102/BRIEF_SUBMIT_REVIEW.md`, with Yannic's explicit pf2 delta scope.

Target MD5 **verified first and reasserted before this report**:
`cand_hard3_pf2.py` = `10435b1cf10c0b528166645dfe8b664e`.
Parent: `cand_hard3_pf.py` = `65c461b3e9946a845ab79a3afce69fc8`.

**Verdict: BLOCKED.** Kimi's MAXSEG blocker is correctly repaired, the newly routed fallback is complete, and all
scored/test routes and device source are unchanged. Two concerns prevent my submit-clean recommendation:

1. The inherited role-split CTA barrier remains an unresolved correctness/portability risk on scored paths. My
   recommendation under Yannic's conservative standard is to fix it before a fresh submit, despite its presence in
   the existing board file. This is a review recommendation, not a prediction of organizer disqualification.
2. G2 does not completely bound the accepted kernels' int32 arithmetic: rounded split endpoints can overflow even
   when `_fits` passes. This is a modeled extreme-shape defect, not an observed judge failure.

## Blockers

### B1 — resolve the role-split barrier before a fresh public submit

**Sites:** `cand_hard3_pf2.py:1997`, `:2196`, `:4221`, reached through the producer/consumer split at `:4899-4920`.
The first site is compiled into separate role-specific copies; the other two are the corresponding role-specific
segment-end barriers. `OKC_CONT=0`, and warp specialization is enabled for the full-layer flat q_len-8 kernel.
The pf2 batch guard does not remove these scored B16/B32 paths.

**MEASURED in this review:** inspected the retained sm_90a SASS. In hard3's `attn_kernel<8,true,0>`, the historical
reported PC `+0x153a0` is `BAR.SYNC.DEFER_BLOCKING 0x0`, in the producer region after register deallocation. Its
consumer start is `+0x4800`; the producer/consumer ends are `+0x16d00` / `+0x12710`. In pf/pf2's identical device TU,
the corresponding PCs are `+0x162c0` / `+0x4920` and `+0x17c20` / `+0x13510`.

The builder's arrival-count argument is sound for the intended protocol: both roles read the same segment list,
take the same `s0 < s1` predicate, and reach matching start/end barrier generations. For q_len 8 that accounts for
256 consumers plus 128 producers. It explains why the hardware's barrier-ID mechanism can work and why a replay
soak can pass. It does **not** turn the recorded synccheck error into a demonstrated tool false positive.

NVIDIA documents that `bar.sync` has the aligned semantics and that the aligned form requires a common barrier
instruction across the CTA in conditional code. The builder's classification is consistent with that published
restriction. [PTX barrier documentation](https://docs.nvidia.com/cuda/parallel-thread-execution/#parallel-synchronization-and-communication-instructions-bar)

**Recorded evidence, not rerun:** `synccheck/role_barrier_repro_synccheck.out` reproduces the divergent-barrier class
and launch failure for the role-split aligned variant; its shared-call-site and non-aligned controls report zero
errors. This is a small sm_120 reproducer, not an exact-pf2 H200 qualification. The exact pf2 synccheck remains open.

**Recommendation:** block this fresh submit. Inheritance establishes that pf2 did not introduce the hazard; it
does not establish safe upstream serving behavior or satisfy the conservative standard for a newly reviewed public
file. A passing judge draw or another successful soak would be useful empirical evidence but would not, by itself,
resolve the documented alignment issue. This recommendation does not request withdrawing the existing board row.

**Fix:** use a shared call site or explicitly non-aligned CTA barriers for the role-separated protocol, preserving
its memory ordering, arrival counts, stage-drain guarantees and barrier generations. The builder's proposed
`barrier.sync 0` follow-up is a plausible direction, not a reviewed patch. Inspect its actual generated instructions;
run exact-file H200 synccheck on flat q1/q8 plus per-request controls, correctness, the required queued-versus-synced
soak, and a judge check. Review the changed hash before submit.

### B2 — G2 bounds key totals but misses padded int32 intermediates

**Sites:** new guard `cand_hard3_pf2.py:5480-5484`; affected arithmetic `:4392-4400` and `:4039-4040`.
`FIXES_pf2.md:75-78` therefore overstates the cap audit as closed.

`keys < 2^31` protects flat prefix sums and the virtual SEGK coordinate range, assuming valid metadata whose lengths
fit the page-table capacity. It does not protect `start + chunk`, `n_keys + chunk - 1`, or `n_keys + 63`. Splits are
rounded to whole tiles; even a safe unpadded length can have a rounded endpoint above INT_MAX before the `min` clamp.

**Cheapest proof, MEASURED CPU shape admission plus MODELED device arithmetic:**

- B=1, full layer, TP8 heads, page=64, page-table shape `[1, 33554431]`.
- Capacity / `n_keys` = 2,147,483,584 (`2^31 - 64`); choose `seq_lens = capacity - L`, for L=1 or L=8.
- QKV has the ordinary small `[L, 2304]` shape. `_supported`, `_fits`, and `_flat_complete` all return true on meta
  tensors. The new `keys` bound is 2,147,483,585 for q1, or 2,147,483,592 for q8: both pass.
- After applying `_TUNED`, **both actual host plans use 252 splits**. The source's exact integer magic is 17,043,522;
  `ntl = 33,554,682` and `chunk = 8,521,792`.
- Last split: `start = 251 * chunk = 2,138,969,792`; `start + chunk = 2,147,491,584`, which exceeds INT_MAX.
  Its two's-complement int32 interpretation is -2,147,475,712. The clamp at `:4400` occurs after this signed overflow.
- The cooperative path also forms `n_keys + chunk - 1 = 2,156,005,375` at `:4040`, beyond INT_MAX.
- A second accepted boundary, B=1/L=1/page=1 with capacity `2^31 - 2`, already overflows `n_keys + 63` at `:4392`.

No huge tensor storage was allocated: admission was checked with meta tensors and the arithmetic reproduced with
Python integers. No device result is claimed; the exact manifestation after C++ signed overflow is UNKNOWN. These
contexts are far outside scored/test/nearby workloads and an ordinary distinct-row cache at that size would exceed
one H200's memory. They nevertheless disprove the advertised guard over the domain its predicates admit.

**Fix:** make the shape guard conservative enough for *all padded intermediates* in the selected plans, or carry
the split/ceiling/endpoint arithmetic in int64 through clamping before narrowing. A conservative supported-capacity
limit is also a valid routing-only fix. Include CPU admission/arithmetic witnesses at the boundary; no GPU run of
these enormous cases is needed to demonstrate the guard defect. Do not mark G2 fully closed until this is addressed.

## Delta checks that passed

### MAXSEG is the correct universal request-count bound

The generic lists at `cand_hard3_pf2.py:4536-4542` and `:4759-4765` advance request index `b` monotonically and append
at most once per request. The B<=32 ballot list at `:4573-4579` likewise uses at most one entry per lane/request.
Thus every list has at most B entries before capping. Whatever the q_len, window, context distribution, page size,
CTA partition or KV pair, **B<=64 cannot lose entries because of MAXSEG**. This is a list-capacity proof, not a claim
that every other arithmetic operation is safe at arbitrary sizes (see B2). Page size changes address translation,
not the number of request intersections.

The `_MAXSEG=64` mirror and import assertion at `:5250-5251` match the sole CUDA constant at `:781`.
`_flat_complete` at `:5254-5256` sends all full-layer B>64 shapes to fallback, before `_launch`.
Sliding shapes remain on their per-request routes. No tuned override bypasses the guard in `kernel_fn`.

**MEASURED CPU rerun:** `pf2/flat_partition_model.py` reproduces the reported H200-grid witnesses: B128/q1 loses
17 keys; B256/q8 loses 936. B64/q1 `[8000000] + [0]*63` is complete; B65/q1 `[8000000] + [0]*64` loses one key, from
request 64, with G=264. B65 can therefore truncate, so 64 is sharp as a universal batch-only guarantee. This does
not mean every B65 input truncates: the supplied B65/q8/8M/G264 example is complete. Independently exercised the
model on **480** deterministic controls spanning B={1,2,3,31,32,33,63,64}, L={1,8}, six grids, five windows and varied
contexts: no loss or cap overflow. The source argument, rather than the finite sweep, establishes the universal bound.

### The newly routed fallback preserves the contract

`_fallback` is AST-identical to pf. Inspection against `../baseline.py:88-131` confirms:

- Q/K RMSNorm is FP32 followed by BF16; optional RoPE is followed by BF16 (`:5447-5452`). Leaving the 5.473 factor
  in the softmax scale matches SGLang. BF16 Q is finer than the permitted E4M3 query.
- Every new K/V row is stored through `cache_loc` **before attention**, with BF16 division results then E4M3
  conversion (`:5453-5459`). No MAXSEG or per-request list limits apply to these writes.
- It gathers all logical page-table positions, descales K/V to float, and applies only the causal/window masks
  (`:5460-5470`). Unused `-1` pages are clamped for safe loads and lie beyond the valid causal range. Every visible
  key and value participates; there is no top-k, threshold, block skip or data-derived dispatch.
- Scores and softmax tensors are FP32. Exponentiation is ordinary PyTorch FP32 softmax, with no custom polynomial,
  half-score or half-exponent replacement. This is the standard-library exp path, not a claim of correctly rounded
  transcendental functions on every backend.
- Completed attention O is assigned into a BF16 tensor before `_rms`; norm and gate run in FP32, then output is
  BF16 `[B,L,Hq*D]` (`:5461`, `:5471-5473`). Cache mutation and returned-output contracts match the native entry.
- Routing and loop counts depend on shapes/config only; there is no `.item()`, CPU transfer or host synchronization.

**MEASURED here, CPU only:** executed the unmodified target's `kernel_fn` for B65/full/TP8/ctx17 over
L={1,8}, page={1,64}, scale={1,1/64}. All **8/8** output/cache checks pass `reference.check_implementation`; relative
L2 is 0.005800–0.005929. Inputs and math stayed on CPU, and FA3 scheduler-metadata generation was replaced in the
test process with None. The target itself was not edited. This validates small fallback semantics, not GPU capture,
H200 timing, or large-context memory use.

**Builder-recorded, not rerun:** the local W1/W2 fallback witnesses pass, and W1 reproduces pf's missing cache write
(`pf2/local_pf2_result.txt`). Those are modified local non-sm_90 copies. The first local comparison's `PART1 12/14`
and two bit-comparison failures remain visible; repeat-check observations are consistent with atomic-order variation
of identical code, not a whole-kernel bit-determinism guarantee.

### Scored/test routes and kernels are unchanged

**MEASURED here:** applying the generator's five exact-once substitutions entirely in memory reproduces pf2
byte-for-byte. AST comparison finds only `_build` (extension name), `_fits`, `kernel_fn`, the new `_flat_complete`
and its constant/assertion; the fallback, plans, tuning dictionary and all other functions are unchanged.

`CUDA_SRC` and `CPP_SRC` are byte-identical to pf. CUDA source SHA-256:
`ba24c1a4c7f9d4692f2193a819275d03d1a4f91437564bf8ca5b804220a4f5f5`.
CPP source SHA-256: `efae8977759cfde781ba25b1f2b75273815d0b2e817596c8c8ed0ce7b9d9a254`.

Reran `pf2/route_check.py` CPU-only in `.venv-judge` with bytecode writes disabled:
**2,167 shapes; 1,615 identical routes/plans; 552 full B>64 shapes move to fallback; 28/28 judge-test/scored shapes
unchanged; zero problems.** H200 is modeled as 132 SMs / cc9.0. G2 changes none of that finite sweep; it intentionally
can change extreme B<=64 routes, so the header's unqualified “every shape with batch <=64” wording is too broad.

The retained preflight receipt reports PASS, **one unique device TU / 20 kernels**. I verified its retained SASS
hash and regenerated the complete static op-count table: exact match, **20/20 rows**. No new compile was needed.
Byte-identical source and modeled routes are strong delta evidence; pf's 2.5749x judge result is not a measured pf2
draw or exact-file runtime qualification.

### Other cap audit

| Cap | Finding |
|---|---|
| MAXB=512 / cumulative array | Consistent with `_supported`; pf2's flat path is even narrower, B<=64. |
| MAXSEG=64 | Repaired as proved above. |
| Int32 keys / rounded ranges | Flat sums and virtual coordinates covered by G2; padded intermediates remain open, B2. |
| Counter slots / fixed counter regions | B*pairs<=4096; per-pair offsets end below 28672; fixed counters begin at 30000; allocation is at least 32768. H200 grid registrations fit. |
| MAGICDIV | Ceiling reciprocal cannot under-size a mathematical chunk. Full coverage follows only while padded endpoints remain representable; its blanket audit claim needs B2's qualification. |
| fdiv_i | Normal routed small quotient uses are consistent. The large-context cooperative numerator at `:4040` is not safe merely because its resulting quotient is small; B2 covers this. |
| Per-L/head shared arrays | Consistent for the problem's TP8/DP layouts, D=64 and L=1/8. |
| Cluster / page-index / dynamic queue arrays | Plan caps clusters at 16; tile width is 64; DYN is compiled off. No delta defect found. |
| Cooperative residency | Existing host guard checks the selected instance and downgrades to plain; unchanged. |

Outside the problem's TP8/DP head layouts, `_supported` is broader than the native host check: e.g. Hkv=6 passes
its even-head predicate but `run` requires Hkv*64 to be a power of two (`:5135-5139`). Treat this as an inherited
predicate/readability limitation, not newly established arbitrary-head support.

## Should-fix items and corrected evidence

1. **Do not mistake diagnostic classification for a sanitizer pass.** `synccheck/classify_synccheck.py:51-70`
   returns success for the known error class and for zero parsed reports, and classifies any matching BAR0 in a role
   region rather than only proven sites. The runner at `synccheck/run_synccheck_pf2.sh:18-27` records per-process
   failures but ends with the classifier's status. That is useful triage, not a fail-closed submit gate. A qualification
   wrapper must require each expected run/summary, successful correctness completion and acceptable actual sanitizer
   results; an empty/unparsed log or failed control must fail. Resolve B1 rather than whitelisting it as clean.
2. **Keep the interpretation narrower than the evidence.** `FIXES_pf2.md:110-112` categorically says this is not a
   data race or lost synchronization. Matching arrivals and the small reproducer support the intended mechanism;
   they do not prove the absence of such failures for every compiler/runtime execution of pf2. Say what was observed
   and leave exact-file qualification open. Likewise qualify the B<=64 header claim and G2 audit as described above.

**Kimi's requested architecture/SASS evidence corrections are present and verified.** `NOTES.md:145-151` now
accurately describes compute_89 PTX assembled to sm_120 with the sm_90 paths disabled. Raw SASS dumps are present,
their SHA-256 values match the README prefixes, and recounting reproduces `receipts/sass_opcounts.txt` exactly.
`NOTES.md:181-183` now explicitly says hard3 is **not** sanitizer-clean. These corrections close those evidence-hygiene
items; they do not close B1.

## Rules, runtime gates and residual risks

- No new precision change, borrowed code, harness access, data caching, process/network use, timing-dependent
  behavior or untimed input work appears in this delta. Apache-2.0 text, source URL/commit and change notices are
  retained. The guard has a concrete general correctness reason and leaves scored routes unchanged; it is not a
  hidden-target optimization. It carries over to serving as a slow complete path for large batches.
- No `prepare()` or new prepare-time switch. Device-only preflight compilation and the parent's successful judge
  run do not independently establish pf2's full host-build/total deadline. Large-batch fallback cost and peak memory
  can be substantial; no performance promise is made for B>64 serving buckets.
- Exact-file judge check, queued-versus-synced 2,000-replay H200 soak, exact-file synccheck and final hash assertion
  remain separate submit gates. None was run here. The supplied directory contains a pf2 preflight receipt, not a
  pf2 H200 qualification receipt. Source equality does not convert a parent's measurements into new measurements.
- Shared native workspace remains device-keyed; independent-stream concurrent calls need workspace isolation or
  serialization in serving. No concurrency behavior was changed or qualified in this delta.

Methods: read-only source/diff/AST/generator checks, CPU routing/partition/admission/fallback checks, inspection and
rehashing of existing evidence, static SASS recount, and the primary PTX documentation. The initial system-Python
routing attempt lacked torch; the successful rerun used the existing `.venv-judge`. No installs, okc, git, box,
child agents, compiler launches, GPU execution or writes outside this report were performed.
