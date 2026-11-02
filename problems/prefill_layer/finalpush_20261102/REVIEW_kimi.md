# G3 review: `cand_hard2b_c.py`

**Verdict: CLEAN — OK for an `okc check`.**

Reviewed 2026-11-02 13:00 UTC (clock read with `date -u`). Target md5 verified at the start and again before writing:
**`485b9d33965834a298e871590239a27d`**. Base md5 verified: `ee8a93c75a106333db0f57da9adab355`.

This was a source review plus independent CPU-only checks. I reproduced the target byte-for-byte in memory from the pinned
base and `make_hard2b_c.py` (intercepting its output write), and independently regenerated the normal diff and matched
`cand_hard2b_c.diff` byte-for-byte. No GPU code, `okc`, git, box, install, child agent, or repo write other than this review
was used. The supplied preflight/local-test receipts were inspected, not rerun.

## Blockers

**None.**

## Required checks

### 1. Conservative precision and portability

- QK remains FP32-accumulating E4M3 WGMMA (`.f32.e4m3.e4m3`) at `cand_hard2b_c.py:4102-4139`; Q preparation rounds only
  to permitted E4M3 at `:3367-3373` and `:3430-3458`. No coarser query representation was added.
- The active denominator is an independent FP32 sum of pre-E4M3 exponentials, initialized at `:5591-5593`, accumulated at
  `:4290-4300` (variant 8) and `:4766-4776` (variant 43), and quad-reduced at `:5674-5681`. The only surviving read of the
  old N72 denominator (`o[32]` / `o[34]`) is in stream-K at `:5998`, whose kernel is uninstantiable due to `:5842-5844` and
  has no launch. The supplied compile receipt contains only the two allowed forward kernels and no stream-K kernel.
- All compiled custom-attention variants use FP32 `exp2f`: the main kernel admits only EXPMODE 0 at `:5458-5459`, with
  dependent guards at `:4177`, `:4545`, and `:4574`. Polynomial/f16x2 helpers remain as unreachable source text, not
  compiled paths. Split O/m/l workspace is FP32 (`:3949-3952`, `:5691-5698`, `:7073-7077`).
- Every attended key is retained: staging covers the full context or complete sliding window at `:3752-3758`, the tile
  bounds cover every query's window at `:5477-5490`, and masking only applies causal/window bounds at `:4201-4211` and
  `:4714-4720`.
- SiLU is the direct FP32 expression `x / (1 + expf(-x))` at `:1091-1093`. The `--use_fast_math` caveat is the same one
  accepted in the keell pf review; this is not tanh-SiLU or a lower-precision intermediate.
- The reviewed SGLang BF16 boundaries are present: effective `1+w` at `:986-1003` and the Triton loads at `:391-416` and
  `:452-458`; GEMM1 gate/up before SiLU at `:1391-1399`, `:1931-1936`, and `:1946-1954`; Q/K norm/RoPE/scale at
  `:3391-3404` and `:3440-3457`; post-norm residual and post-FFN scaled input at `:3511-3516`, `:3524-3529`, and
  `:3554-3562`; completed attention O/l before its RMS at `:5771-5806`, `:6106-6115`, and `:6154-6174`. These match the
  baseline sequence at `problems/prefill_layer/baseline.py:275-318` and `:337-345` and keell pf's reviewed NP-PORT-2..6.
  Completed GEMM/norm products still have their existing BF16 stores; router logits and residual streams remain FP32.
- Exactly one repacked MoE layout per weight is created at `cand_hard2b_c.py:504-505` and shared by every expert mode at
  `:6515-6528`. O-projection and expert outputs go through their normal norm/combine/unpooler ordering at `:6570-6640`;
  there is no norm over TP partials before a collective and no T<=8 zero-tail/N2b shortcut (the full unpooler runs at
  `:6629`).

### 2. Denominator mathematics, masking, delayed PV, and splits

The recurrence is correct. If `m'` is the new row maximum, `sc = 2**((m-m')*c)`, then both the old O and old denominator
must be multiplied by `sc` before adding the tile computed against `m'`. Variant 8 does this directly at `:4299-4317`.
Variant 43 updates `l` inside softmax at `:4775-4776`; after PV(t-1) completes, `rescale_o` applies the same `sc` at
`:4901-4913`. Thus the delayed PV through tile t-1 and `l` through tile t carry identical online-max factors when PV(t) is
later issued. `pipe_last` needs no further rescale (`:4919-4928`).

Each lane sums its disjoint A/B key columns, and xor-shuffles 1 and 2 reduce exactly the four lanes of the quad
(`:4291-4300`, `:5676-5681`). Masked scores are `-inf` before `exp2f`, hence contribute zero even in partial tiles. Empty
key splits leave `l=0`; merge kernels skip those and rescale nonempty FP32 partials against the global maximum at
`:6095-6108` and `:6128-6160`.

An independent CPU model of this recurrence passed 100 random seven-tile cases with masked entries against a freshly
recomputed full-softmax reference. The supplied local sm_120 tests cover both variants, splits 1/2/3, window edges,
page-64 and partial tiles; this is useful corroboration but not a substitute for sm_90 execution.

### 3. Variant gating and fallback

- `ATTN_VARIANTS={8,43}` at `:6882`, all stream-K selectors are zero and asserted at `:6897-6898`, and fixed validated
  choices are only 8/43 at `:6922`. The optional Python additions at `:6883-6888` are inert because their macro strings do
  not occur in the actual `_CUDA_SRC[:400]` (checked by AST).
- Prepare validates only 8/43 at `:537-547`. If both validate, fixed choices select 8 for sliding and 43 for full shapes;
  if only one validates, tuning can choose only that variant or FA3; if validation fails, it selects FA3. This class-based
  choice at `:7020-7028` has no input-value branch and no special test/nearby-shape escape.
- The pybind wrapper rejects every other variant and splits outside 1..16 at `:709-714`; stream-K's Python allocation is
  unreachable because `ATTN_SK` is all zero. The C++ launcher contains only the two allowed instantiations at `:904-913`,
  and their kernel-level static assertions forbid all other template paths.
- FA3 is a compliant fallback, not a silent polynomial/f16x2 path. Its output is explicitly BF16 before the norm/gate at
  `:6463-6481`. The check log should nevertheless show both 8 and 43 validated, otherwise NP-C1 is not being timed.

### 4. Async/launch diff and the MoE ring

The generated base-to-target diff contains no change to a live async copy, mbarrier, fence, split-K atomic, stream
ordering, or launch order for an allowed variant. It does intentionally delete launch source for the now-forbidden custom
attention variants and stream-K; that is NP-C2 gating, not a new async path. MoE launch wrappers and all weight-ring
release sites are unchanged. Therefore this diff does **not** trigger the async-change soak rule for the requested check.

The new MoE work is register-only BF16 conversion and direct SiLU in the epilogues (`:1391-1399`, `:1931-1936`,
`:1946-1954`). It adds no ring read/write and occurs after the unchanged weight-consumption loop and final release at
`:1895-1898`; output uses the existing dedicated staging/publisher mechanism at `:1916-1974`. Consequently the 2026-10-28
triage still applies: the reported persistent-kernel `war` sites are the already-reviewed generic-store/different-slot
cases, not a newly introduced weight-slot hazard (`dev/research/WAR_TRIAGE_2026-10-28.md:31-35`). The supplied preflight
shows no MEMBAR/FENCE-count change and no new lda/war warning; its nonzero `war=3` entries must not be misreported as zero.

### 5. Prepare and total time

The binding limits are prepare <=300 s and 15 minutes for the whole run (`TASK.md:27`, `:110`). No likely exceedance is
indicated:

- MEASURED base prepare was 44.212 s and 54.035 s in its two judge logs. The base passed all five tests and completed
  (`cand_vj_hard2b.7ea4a2e9681a419c.json:849-860`).
- The candidate removes nine attention instantiations and validates two variants instead of seven. Its supplied
  compile-only receipt built the candidate device TU in 10.4 s versus 11.2 s for the base, with no spills and no compile
  failure (`preflight_c.log:5-8`, `:49-52`). This is not a full cold-prepare measurement.
- Weight repacking, Lt tuning, validation shapes, and all scored launch counts are unchanged or reduced. The builder's
  CLAIMED score range (1.742..1.798) and per-shape costs are estimates, not timing evidence, but even its largest estimated
  slowdown does not suggest approaching the whole-run limit.

## Residual risks (6)

- The exact md5 has no H200 full-layer, real sm_90 MoE numerics, CUDA-graph, freshness, or timing result. The first check
  is the first end-to-end test; require the log to show `{8,43}` and the profile to show the two `okc_attn` kernels.
- Local attention used emulated FP8 MMAs on sm_120. It exercises the new denominator/epilogues but not the real sm_90
  WGMMA/TMA paths or the 163 KiB MoE path.
- The supplied preflight verdict is WARN, not PASS: intentional removed-kernel SETMAXREG flags plus 16..37% instruction
  growth in changed hot kernels. There are no spills, but performance and the CLAIMED score are unverified.
- Ring safety here is a source/triage and compile-receipt judgment, not a new H200 race test. Existing asynchronous code
  still needs any team-required pre-submit validation; a check is not proof of race freedom.
- As in reviewed keell pf, the pre-expert norm keeps x*r in FP32 before applying the BF16 effective weight. If SGLang's
  internal `F.rms_norm` inserts an additional BF16 rounding there, this remains higher precision, not lower, but is not
  bit-identical.
- T<=8 is outside every declared prefill test/scored shape (minimum T=200). This inherited file has no FP32-router/sliced
  unpooler special case for such a call; do not generalize its portability claim to decode shapes without adding NP-PORT-7.

Non-blocking documentation nit: the inherited comment at `cand_hard2b_c.py:3623-3624` still describes the old FP8-P
denominator, and `:495` still says effective weights are merely formed in FP32. The tagged implementation above them is
the authoritative new behavior; those two comments should be corrected in the next edit.
