# REVIEW — `cand_vj_hard3.py` (correctness gate, pre-submit)

**Verdict: CLEAN WITH NITS** — safe to submit as `submission.py`; the three hard2
blockers are resolved (one of them on the majority publication path only via the
issuer-side fence, see N1). Nothing found that can produce a wrong answer on the
judge's shapes. Four nits plus one open team question, one of which (N1) I would
fix before upstreaming and two of which are header-comment accuracy.

| | |
|---|---|
| file | `problems/moe_w4a16/rebase/cand_vj_hard3.py`, 4572 lines |
| md5 / sha256 | `f85f44d2770cd576e65f599e93fe8400` / `c244e1fb7ea186b1c0e737b25033aacebce4e18e158c42d384024fea24b00eaa` |
| judge evidence (not re-run here) | `okc check` `56a1e76b67d94cb3` pass, **2.2961×** [2.262, 2.331], `prepare_s` 168.727 |
| reviewed against | `cand_vj_base.py` (upstream-only), `cand_vj_hard2.py` (blocked bytes), `h200/vjeux_cmp/vjeux/muse_moe_w4a16.py` |
| scope | correctness only — no timing/ranking judgement |
| method | AST + literal-hash diff, `nvcc 13.4 -arch=sm_90a` build of all five judge builds + SASS inspection, source review. **No `okc`, no GPU run, no edits to any candidate.** |

Existing team artifacts used as evidence but not re-measured here: H200
`0185` synccheck (ERROR SUMMARY 0), `soak_change` SOAK_ALL_OK (incl. the M=385
one-row trailing chunk after a different call), dev-box stacked A/B vs hard2
(REAL LOSS geomean 1.0104).

---

## 1. Astra's three hard2 blockers

### B1 — `fence.proxy.async.global` on all xA/xB writers *and* the TMA issuer

**RESOLVED, one writer lane short → N1.** The macro exists (2770–2774, guarded on
`__CUDA_ARCH__ >= 900`) and is called at three source sites:

| line | site | readers it protects |
|---|---|---|
| 2811 | `wgs_xproducer`, after the `ld.acquire` spins on `xready` / `doneAs`, immediately before `mbarrier.arrive.expect_tx` + `cp.async.bulk` | the TMA read of `xA` (phase A) and `xB` (phase B) |
| 2870 | `wgs_gather`, after all `p.xA` stores, before the `red.release`/barrier that publishes them | the TMA read of `xA` |
| 2932 | `wgs_flush`, `kind == 1` (whole-unit `xB` epilogue), before `bar.sync 3+wg` and the `red.release(doneAs)` | the TMA read of `xB` |

SASS confirms placement in the scored build (11 `FENCE.VIEW.ASYNC.G` per kernel):

```
0x5eb0   gather          FENCE.VIEW.ASYNC.G -> BAR.SYNC.DEFER_BLOCKING 0x1, 0x200
0x7950,0xc160,0x10240,0x14750,0x19730,0x1e370,0x23be0,0x298b0,0x2e180
         9x wgs_flush kind==1   @!P0 BRA (kind==1 test) / FENCE.VIEW.ASYNC.G
                                -> BAR.SYNC.DEFER_BLOCKING R<n>, 0x80
0x56230  xproducer       after the CCTL.IVALL acquire spin -> FENCE.VIEW.ASYNC.G
                         -> MBAR arrive/expect_tx -> cp.async.bulk
```

The gap is the **phase-A split-finisher** publication: `wgs_flush` also writes
`p.xB` on the non-DF split path (kinds 2/3, lines 2964–2987, `wgs_epi_tile<false>`
stores, then `bar.sync` at 2985 and `red.release(doneAs)` at 2986) and there is no
`FENCE_PROXY_GLOBAL()` on it. Only the issuer's fence at 2811 sits in that
causality chain. See N1 — not a blocker (H200 synccheck and soak agree), but the
header claim is wrong for that path and the split path is the *majority*
publication path at bs 128/256 (≈64 split units vs 132 CTAs).

### B2 — `nj == 0` handled before any `S.jC` read

**RESOLVED.** Traced end to end; with `nj == 0`:

* `wgs_ranges` returns early (3172–3177) writing `S.wgr[0..3] = 0`, `S.wtot = S.wtotB = 0`,
  and it does so *inside* `wgs_xproducer` between `bar.sync 7` (2781, paired with the
  consumers' `bar.arrive 7` at 3436) and `WS_JOIN` (2785) — both syncs still
  execute, so no warp is stranded.
* `wgs_stage_at` has `if (nj <= 0) return 0;` (3157) and `wgs_cta_of` has
  `if (tot == 0) return 0;` (3197). With `wgr = 0` the producer/consumer loops
  (`g1 - g0 == 0`) never touch `S.jC`, `S.jE`, `S.jS`.
* `S.jrow[nj]` is written unconditionally by the warp scan (3467, `if (tid == 0)`)
  → `S.jrow[0] = 0`, so `wgs_gather`'s `R = 0` and its loops are empty; the
  `q == q1` early-outs at 2875 never store.
* Nothing is published (`WgsPend` stays `kind == 0`, `wgs_flush` returns at 2928),
  `S.wglast`/`wgs_fix` untouched, so `wgs_run`'s final pass writes `out` for every
  row of the chunk with plain stores (3543–3660): `acc` starts at 0 and the write
  is outside the `q >= 0` guard, so an all-foreign row comes out exactly `0.0h`
  (and `ss`/`ybuf` are only read when `q >= 0`, so no uninitialised read). This is
  what makes the M=385 trailing chunk (1 row, 0 jobs) correct; the earlier
  `soak_change` M=385 zero-row result is consistent.
* The per-launch shared counters are zeroed unconditionally before the epilogue
  (3531–3538: `p.ctr[0..1]`, `p.doneA`, `p.xready`, `p.doneAs`); the launch
  generation `p.ctr[3]` is deliberately not zeroed.

### B3 — no FP32 dequantized weight state stored across calls

**RESOLVED.** `prepare()` (4336–4384) stores, per expert: `_pack_codes` (int32
words), `_pack_scales` (uint8 bytes), `w13_gs`/`w2_gs` as given (fp32 — these are
the scale factors, not weights), a bf16 e4m3→bf16 LUT, `post_norm_w` **bf16 as
given** (asserted at 4344), and four pure re-layout copies (`_fat_order`,
`_unit_order`, `_wgs_copy`). All packing is bit shuffling: `_pack_codes` extracts
nibble bits (`(code >> b) & 1`), `_pack_scales` is `index_select` + `permute` on a
`uint8` view, `_fat_order`/`_unit_order` are `view`/`permute`, `_wgs_copy` uses
`_pack_codes_nat` (same bit extraction, different k order) plus
`sf.view(torch.uint8).index_select`. No float arithmetic on weights anywhere, no
`fb_w13`/`fb_w2`/`fb_norm`/`fallback_ms`, no dense FP32 copy.

`probe_q` (851) is the only place that alters values, and it is a no-op:
`OKC_PROBE` defaults to 0 (325–327) and is not in any define tuple
(`MAIN_DEFINES`, `TINY*`, `MID`, `MAIN_FALLBACK_DEFINES`) nor in `state`.

---

## 2. Findings

### N1 — nit (fix before upstreaming): no writer-side fence on the phase-A split finisher's `xB`

`cand_vj_hard3.py:2984–2987`

```cpp
  if (wt == 0) *fc = 0;
  if (!PB) {
    asm volatile("bar.sync %0, 128;\n" ::"r"(3 + wg) : "memory");
    if (wt == 0) asm volatile("red.release.gpu.global.add.s32 [%0], %1;\n" ::"l"(p.doneAs + j * 16 + (ub >> 1)), "r"(1) : "memory");
  }
```

`wgs_epi_tile<false>` (2894) has just stored this share's SwiGLU output into
`p.xB` with generic `st.global.L2::cache_hint.b16`, and the following
`red.release(doneAs)` publishes it to the x-producer's `cp.async.bulk` read.
Adding `FENCE_PROXY_GLOBAL();` between the `bar.sync` and the `red.release` (or
hoisting the 2932 condition to `if (pd.kind == 1 || !PB)`) closes it. Cost: one
instruction on a path that already executes a 128-thread barrier + an atomic.

Why I do **not** call this a blocker: the issuer executes `fence.proxy.async.global`
(2811) *after* its `ld.acquire(doneAs)` and before it issues the bulk copy, so the
stores that the acquire/release chain made visible are ordered before the
async-proxy read by the thread that performs it; generic global stores land in L2
and the TMA reads from L2. H200 synccheck (0 errors) and the soak run exercise
this path (bs 128/256). But CUTLASS's canonical pattern fences on the writer
before the barrier, the previous review's fix direction was "all writer lanes",
and lines 10–11 of the header plus the comment at 2932 assert the writer-side
property that this path does not have. Fix it so the file says what it does.

### N2 — note: hard2's WGS weight-empty WAR fence is gone (deliberate, matches upstream)

SASS per kernel in the main build: base `FENCE.VIEW.ASYNC.S` **1**, hard2 **33**,
hard3 **1**. hard2 had `FENCE_PROXY(); __syncwarp();` before both empty arrivals
— the WSB slot-empty signal (`S.wse + sl`, fence dropped, `__syncwarp()` kept)
and the WGS weight-ring signal (`BW_E + ws`, fence *and* `__syncwarp()` dropped,
i.e. exactly upstream's `} else if (lane == 0) mbar_arrive1(...)`). In the SASS
the `BW_E` arrival (`@!P0 SYNCS.ARRIVE.TRANS64.A1T0 RZ,[UR23+0x428]`) is preceded
by `FENCE.VIEW.ASYNC.S` in hard2 and not in hard3 (nor in base). hard3 is
therefore identical to upstream here.

The team's own rule (`dev/research/ASTRA_lds_tma_war_2026-10-27.md`) says a
generic-LDS → TMA-overwrite WAR needs the fence before the issuer refills the
slot. h3 restores upstream, so this is not an h3 regression, and the measured
cost of the hard2 fences was in the noise (1.0074 → 1.0077 stacked A/B). It is
the one open *correctness question* in the file: either the rule is right and
upstream has a latent race on the WGS weight ring, or LDS retirement before the
`mbarrier.arrive` plus the producer's acquire is sufficient (the arrive is
issued only by lane 0 after that lane's own loads, so the other 31 lanes' loads
are ordered only by warp lock-step issue, which is what makes the removed
`__syncwarp()` the interesting half). Worth one targeted experiment (padded LDS
+ forced ring reuse at the `BW_E` site) and a KB note, not a blocker for this
submission. Header line 9 states the removal explicitly, which is the right way
to carry it.

### N3 — nit: the four TMA-refill `FENCE_PROXY()` sites are dead in the scored build

The four sites (1247 `skinny_ring`, 1549 `skinny_ring`, 2147 `fat_stream`,
2352 `skinny_ring_ws`) live in the non-WGS epilogue producers. In the judge's
`-DOKC_WGS=1` build the kernels contain exactly **one** `FENCE.VIEW.ASYNC.S`,
at `0x0b70` — the same address, and the same count, as in `cand_vj_base.py`,
i.e. it is upstream's pre-existing shared-proxy fence (the only
`fence.proxy.async.shared::cta` left in h3's WGS half is 3364, which base also
has as its 3332). h3 adds *no* shared-proxy fence to the scored configuration.

They are live elsewhere: tiny / tiny2 / mid go 2 → 4 per kernel, and the
`MAIN_FALLBACK` mma.sync build goes 8 → 12 per kernel against base. So header
line 9 ("Four consumer proxy fences on TMA-refill paths only") is true about
location but reads as if they run in the scored config. Suggest: "Four consumer
proxy fences on the non-WGS TMA-refill paths (tiny/mid/fallback builds only;
compiled out of the WGS build)."

### N4 — nit: `wgs_cta_of`'s `tot == 0` guard is unreachable but harmless

3197. `tot == 0` iff `nj == 0`, and then no unit is ever finished, so no epilogue
calls `wgs_cta_of`. It costs nothing and makes the function total; keep it, just
don't count it as part of the `nj == 0` story (the real guards are `wgr = 0` +
`jrow[0] = 0` + the empty loops).

### N5 — portability nit: `WGS_SLOTS = 160` is not checked against `gridDim.x`

2548 says "fixup slots per phase (>= grid + 1)". Slots are `blockIdx.x` or the
CTA that owns a unit's first stage (3122), both `< gridDim.x`, and
`state["grid"] = multi_processor_count` (4366). On H200 (132 SMs) there is
headroom; on a device with ≥ 160 SMs the fixup/counter region would be written
out of bounds silently. Not h3-specific and not reachable on the judge, but a
`TORCH_CHECK(grid < okc::WGS_SLOTS)` in `prepare()` (or a static_assert-style
comment) would make it a launch error instead of corruption.

Scratch sizing itself is consistent: host `WGS_FIXF` (4392) is textually the
device formula (2550) with `WGS_FIXW = WGS_NT*512 = 4096`; the largest
`doneAs` index is `(JMAX-1)*16 + 7 = 1399 < 136*16 = 2176`, and the largest
`wgs_cnt`/`wgs_fix` index is `slot*4+wg < 532 < 640`.

---

## 3. What else was checked and found clean

**Delta vs upstream.** AST is identical to `cand_vj_base.py` except `CUDA_SRC`
and the `load_inline` name (`okc_moe_w4a16_v216h3_`): 53 top-level nodes (base 53,
hard2 65), so no guards/fallbacks/cooperative code survive. Literal multiset
base→h3 removes 2 / adds 2 (the two strings above). The normalised CUDA diff
base→h3 is exactly: the `FENCE_PROXY()` macro (499–501), `WS_JOIN` → `barrier.sync 2, NTL`,
four `FENCE_PROXY()` refill sites, the `FENCE_PROXY_GLOBAL()` macro + three call
sites, `nj <= 0` (3157), the `nj == 0` early return (3172), `tot == 0` (3197).
Nothing else in the kernel changed, so all remaining behaviour (routing, dq4/PRMT
decode, epilogue math, wgmma k ordering, `L2::cache_hint` policies) is upstream's.

**Other generic-write → TMA-read handoffs.** Complete `cp.async.bulk` copy
inventory in the file: 981, 1709 (weight rings, non-WGS kernels), 2763 (WGS
weight ring), 2815 (WGS x ring), 3379 (the WGS pre-issued weight copy, source
`p.wAu`), 3903/3954/4012 (`bw` dev kernels, separate entry point, never launched
by `kernel_fn`). Sources for the live copies are `p.wAu`/`p.wBu` (prepare-time,
immutable after `prepare`) and `p.xA`/`p.xB` (covered above). `p.ybuf`, `p.ss`,
`p.xready`, `p.doneAs`, `p.ctr`, `wgs_fix` and `out` are generic-proxy only — no
async reader. No other handoff exists.

**Grid barrier without cooperative launch.** hard2's `cudaLaunchCooperativeKernel`
and `okc_occ()` are gone; the barrier is a plain spin on `p.ctr` with `grid ==
multi_processor_count`, and the kernel fits exactly one CTA per SM (96 regs ×
576 threads = 55296 ≤ 65536; smem = 3×36 KB weight ring + 3×32 KB x ring +
`Smem`, ~204 KB, set via `cudaFuncSetAttribute`). All CTAs are therefore resident,
so the barrier is sound. Note `OKC_LAUNCHCHK` is 0, so a failed
`cudaFuncSetAttribute` would only surface as a launch failure — caught by the
tests, not silent.

**No work outside the timed call / no caching.** `kernel_fn` (4402–4427) does all
its work per call: `.contiguous()`/dtype casts, `torch.empty` for `out`, chunking
at `MMAX = 384`, extension selection from total M. `prepare()` does weight
layout only and is untimed (`prepare_s`). All `torch.cuda.synchronize()` calls
are at 4379 (`prepare`) and 4467/4501/4561+ (`_time_graph`, `_diag_bw`, `_diag`,
`__main__`) — none in `kernel_fn`. No imports of `okc`/`reference`, no I/O, no
`.item()`/`.cpu()` in the timed path.

**Host/device build agreement.** `kernel_fn`'s selector (TINY ≤ 4, TINY2 ≤ 8,
MID ≤ 16, else main with `_main_defines(sfx)`) matches exactly what `prepare()`
builds, including the PRMT/`sfx` and `MAIN_FALLBACK` branches.

**Licensing.** Lines 2–15 name upstream (repo, commit
`3fa2f6b8c529a1107581dda54cfbb0b818223437`, file `muse_moe_w4a16.py`, v216x),
carry the copyright line, the base md5 and a change list. The embedded Apache-2.0
text (lines 16–217) is byte-identical to `h200/vjeux_cmp/vjeux/LICENSE`
(11323 chars, APPENDIX included). The change list is a fair summary of the diff,
except N1/N3 above.

---

## 4. Not verified here (residual risk)

* No GPU run and no `okc` submission/check: all SASS evidence is CPU-side, nvcc
  13.4 (judge 13.0), local GPU is sm_120 and cannot execute sm_90a.
* Correctness on the nearby shapes the final review re-runs is not measured;
  the source-level argument (empty ranges + unconditional final pass) covers the
  degenerate cases, not new arithmetic.
* N2 remains an open *team* question about upstream's WGS weight ring, not
  something this review can settle from LDS/TMA first principles.

## 5. Recommendation

Submit hard3 as-is. If there is time for one more edit before the freeze, make it
N1 (one line) and N3 (comment wording); both are zero-risk, and N1 removes the
only place where the file's own header overstates what the code does.

---

## Appendix — reproducing the SASS counts

`CUDA_SRC` extracted from the candidate, trimmed at the first
`#include <torch/extension.h>`, `okc::moe_fused<false>` / `<true>` force
instantiated, then:

```
nvcc -std=c++17 -O3 --use_fast_math -lineinfo \
     -gencode arch=compute_90a,code=sm_90a \
     -DOKC_NS=3 -DOKC_FNST=4 -DOKC_NSF=3 <build defines>
cuobjdump -sass  # count FENCE.VIEW.ASYNC.G / .S per function
```

Build defines: main `-DOKC_NW=16 -DOKC_FAST1=0 -DOKC_EPI4=0 -DOKC_WGS=1`
plus the judge's `-DOKC_PRMTSC=1 -DOKC_DQ7=1`; `tiny`/`tiny2`/`mid` from
`TINY_DEFINES`/`TINY2_DEFINES`/`MID_DEFINES`; `main_noprmt` =
`MAIN_FALLBACK_DEFINES` (mma.sync path). Fences per function (each build has two
instantiations, so total/2):

| build | base | hard2 | hard3 | main regs / spills |
|---|---|---|---|---|
| main (`-DOKC_WGS=1`) | 0 / 1 | 0 / 33 | **11 / 1** | 96 / 0 (all three) |
| tiny | 0 / 2 | 0 / 4 | 0 / 4 | 149 / 0 |
| tiny2 | 0 / 2 | 0 / 4 | 0 / 4 | 149 / 0 |
| mid | 0 / 2 | 0 / 4 | 0 / 4 | 153 / 0 |
| main_noprmt (fallback) | 0 / 8 | 0 / 12 | 0 / 12 | 255 / 8 (280 on `<false>`) |

(G / S = `FENCE.VIEW.ASYNC.G` / `FENCE.VIEW.ASYNC.S`.)
