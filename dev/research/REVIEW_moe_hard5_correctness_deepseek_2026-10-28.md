# Independent correctness review — `cand_vj_hard5.py` (moe_w4a16, NotPellew)

**Reviewer:** DeepSeek V4.1 Flash (independent; did not read any other review of hard5 before writing this)
**Date:** 2026-10-28
**Target:** `problems/moe_w4a16/rebase/cand_vj_hard5.py`
md5 `b5569bc70a0da5ef1d3fef82457d7996`, sha256 `9caecae0fddff6e0b6bb20930c9cba5230054fc0106e6687c8a4f87aeb8591f4`, 4,652 lines / 227,226 B,
tracked clean at HEAD `6217d5b`, mtime 07:59
**Predecessor:** `cand_vj_hard3.py` md5 `f85f44d2770cd576e65f599e93fe8400` (the N1/N2 baseline)
**Base:** `cand_vj_base.py` md5 `4ecfc001c886769d18a650d69516d71a` (vj's kernel; judge-side check `8d31dd9e37164978`)
**Sibling:** `problems/decode_layer/rebase/cand_vj_np1b.py` md5 `5e530be356b7a493b1953cf029dce453` (already reviewed by me)

**Scope:** read-only. No `okc` submission, no edit to any candidate, no GPU execution of the candidate. Evidence
produced here is CPU-side: AST + literal-hash diffs, extraction of the two CUDA strings and byte diffs, stub builds for
each candidate and module (`base`/`hard3`/`hard5`) at `-arch=sm_90a` with local nvcc 13.4 (`V13.4.92`),
`cuobjdump -sass`/`nvdisasm -g` opcode attribution, and the recorded judge and A/B artifacts in the repo. The only file
written is this report.

---

## Verdict: **CLEAN WITH NITS**

The device delta versus the already-reviewed np1b MoE kernel is **only** the read-only fence macro and six renamed call
sites; everything else that is new versus hard3 (the moved TMA-issuer fence, `if (!PB)` on the finisher, the K7 range
restructure, the cooperative launch) is np1b's reviewed form. The two hard3 defects (split-finisher writer fence, WGS
weight-ring fence) are fixed and the fixes are strictly wider than hard3's. All six read-only sites are genuinely
read-only of the weight slot and lane-correct, every writer site keeps the full global proxy fence, and the judge's
check on these exact bytes passes 5/5. The six findings below are documentation, portability and defensive-guard issues;
none of them can produce a wrong result on the judge's H200 / CUDA 13.0 / sm_90a.

| # | Severity | Area | Finding |
|---|---|---|---|
| N1 | NIT (doc/deviation) | `NP_READ_PROXY_FENCE` `#else` | Ships `asm volatile("" ::: "memory")`; `dev/kb/infra.md` §DECISION (revised by the 08:19 UPDATE + CORRECTION) says the 13.0 branch is the *empty* macro and that it must not be the memory clobber. **Measured here: identical SASS**, so the deviation is free — but the macro's own comment ("so emit nothing there") describes the intent, not the text. |
| N2 | NIT (portability) | same macro | Guarded on `__CUDACC_VER_*` only, unlike its neighbours `NP_WAR_FENCE`/`NP_GLOBAL_PROXY_FENCE`, which also require `__CUDA_ARCH__ >= 900`. With CUDA ≥ 13.4 on sm_80/86 the PTX would not assemble. Irrelevant to the judge (sm_90a); a trap for the next person who builds this file on the dev box. |
| N3 | NIT (defensive) | `WGS_SLOTS` | `constexpr int WGS_SLOTS = 160;  // >= grid + 1` has no assert against `gridDim.x`/`multiProcessorCount`. 160 ≥ 132+1 on H200; a ≥160-SM part would index `wgs_fix`/`wgs_cnt` out of bounds. One `TORCH_CHECK` in `prepare()` would make it loud. |
| N4 | NIT (defensive) | coop launch | No prepare-time occupancy check (hard2 had one). The launch is `cudaLaunchKernelEx` with `cudaLaunchAttributeCooperative` and its error is checked with `TORCH_CHECK`, so a bad configuration fails loudly rather than silently — but only at the first timed call. Arithmetic verified in §7.4. |
| N5 | INFO (perf, out of remit) | measured speed | The fence change is **not** a measurable win against base: two independent dev-box A/Bs read REAL LOSS (1.0115 [1.0102, 1.0128]; rerun 1.0062 [1.0032, 1.0091]) and the judge check is 2.3197× vs base 2.3283× (−0.37 %, CIs overlap). Also: the *fallback* main build (selected when any block-scale byte is outside `[0x08, 0x7E]`) is 255 registers with 8–280 B of spills, and `_wgs_on()` still prepares `w[12]`/`w[13]` in that case. Correctness unaffected. For the efficiency reviewer. |
| N6 | INFO (pre-existing) | `wgs_split` | With `g0 == g1 == 0` it evaluates `(g1 - 1) >> 4` on −1 (implementation-defined, result unused and short-circuited by `(g1 & 15) != 0`). Same as in the np1b review; unchanged by this delta. |

---

## 1. What the delta actually is

### 1.1 The CUDA string is np1b's MoE kernel plus one macro

| string | bytes | lines | sha256 |
|---|---|---|---|
| hard5 `CUDA_SRC` | 171,078 | 3,569 | `88391616515cfdc7ab1e44bd45e1f6859ffadcab3c7080350d2ffbeae67ab5e1` |
| hard3 `CUDA_SRC` | 168,324 | 3,528 | `f387ef50fd5ea883ff533e3e4a5fb0caa97000311275c3a1d8f25b833a295b9a` |
| base `CUDA_SRC` | 167,206 | 3,503 | `61d92ce51dbe1b14d50a2de77d86e25d8626bcf628b2f957d8bd05b247f5805a` |
| np1b `MOE_CUDA_SRC` | 170,352 | 3,561 | `9f40dac65ec92aeaf47dca4139874054d3d2f79e47e44c7c5c67d64d807c3eed` |

`diff np1b_moe_cuda hard5_cuda` is **22 lines**: the eight-line `NP_READ_PROXY_FENCE` macro block and six call-site
renames `NP_WAR_FENCE()` → `NP_READ_PROXY_FENCE()`. No other byte of the 171 kB device source differs
(`/tmp/opencode/np1b_to_h5.diff`). So every device-level claim available for np1b's MoE kernel transfers unchanged:
K1 non-aligned `WS_JOIN`, K3 cooperative launch, K6, K7, the gen-double-buffered grid barrier, the WGS fixup protocol.

`diff hard3_cuda hard5_cuda` is 232 lines and contains, besides the macro and the renames, exactly the items §3–§5
audit (the TMA-issuer fence moves after two scalar computations, `pd.kind == 1` becomes `!PB`, `wgs_ranges` collapses
into `wgs_range`).

### 1.2 Host AST / literal diff vs base: six changes, no more

Parsed with `ast` (no import), big strings replaced by their hashes; 4,652 lines, same top-level item order. Exactly six
literal changes versus `cand_vj_base.py`:

1. `CUDA_SRC` (hash above);
2. `CPP_SRC` gains `void okc_set_coop(int64_t m);`;
3. `load_inline` name `..._v216x_` → `..._v216h5_` (cache-busting; occurs once);
4. `functions=[...]` gains `okc_set_coop`;
5. `_ext()` calls `_EXTS[defines].okc_set_coop(1)`;
6. prepare's serial `for d in mods: _ext(d)` becomes `concurrent.futures.ThreadPoolExecutor(max_workers=4)` +
   `list(ex.map(_ext, mods))`.

Nothing else in the host logic moved: `MMAX = 384`, `TINY_MAX_M = 4`, `TINY2_MAX_M = 8`, `MID_MAX_M = 16`,
`OKC_BIGM = 64`, `PRMT_SCALES = True`, `_pack_codes`/`_pack_scales`/`_wgs_copy`/`_fat_order`/`_unit_order`, the LUT and
`post_norm_w` handling are byte-identical to base.

---

## 2. The six read-only sites (the whole risk of this delta)

`NP_READ_PROXY_FENCE` is `fence.proxy.async::generic.release.sync_restrict::shared::cluster::read.cluster` — the PTX 9.4
form that orders **reads only** against the async proxy. It is legitimate exactly where the consumer performed no
generic *write* into the stage it is releasing. Four of the six sites are live in some judge module; two exist only in
the fallback build.

| # | py line | path | release that follows | generic write into the stage? |
|---|---|---|---|---|
| 1 | 1300 | skinny ring, first copy | `CTA_SYNC()` then `tid 0` `ring_issue`/`refill` | no: `uint4/uint2` LDS of the slot, `mma.sync`, store to `S.red[i&1]` (different buffer) |
| 2 | 1602 | skinny ring, second copy (`!OKC_NOLOAD`) | `CTA_SYNC()` then `ring_issue_all` | no: same reads, same `S.red` store |
| 3 | 2200 | fat unit | `CTA_SYNC()` then `fat_issue` | no: `fat_compute`/`fat_compute_wg` only LDS codes/scales (X is a separate descriptor/cp.async stage with its own full fence) |
| 4 | 2405 | WSB (`OKC_WSB=1`, all skinny builds) | `CTA_SYNC()` then `tid 0` `ws_issue` | no: `S.red[bb][warp][lane]` store is outside the slot |
| 5 | 2413 | non-WSB empty arrive | `__syncwarp()`, `lane 0` `mbar_arrive1(S.wse+sl)` | no: `S.red` store is *after* the arrive and is not the slot |
| 6 | 3088 | WGS weight ring | `__syncwarp()`, `lane 0` `mbar_arrive1(S.bars+BW_E+ws)` | no: `cwg`/`scg` register copies are complete before the arrive (comment at 3086) |

Why emitting nothing is sound at these six sites (this is the KB's data-dependence argument, which I re-derived rather
than inherited):

* the LDS reads are consumed by `mma.sync`/`wgmma` or by register copies before the release, and the release asm
  (`bar.sync` / `mbarrier.arrive` / `red.release`) carries a `"memory"` clobber, so the compiler cannot sink a load
  past it — measured, not assumed: `base` (no fence at all at 1300/1602/2200) does not sink the stage loads either
  (identical LDS counts, §6);
* the release is a synchronisation that waits for the reads to have been *performed* (barrier: all participating
  threads; mbarrier: per-thread arrival, with `bar.warp.sync` ordering the warp's shared accesses before lane 0's
  arrival), so when the producer's wait completes and the TMA lands, the reads are already done — the WAR window is
  empty, and a proxy fence would only be re-ordering nothing;
* globally the *other* direction (generic **writes** that a TMA then reads) is exactly the K6 case, and all four K6
  sites keep `NP_GLOBAL_PROXY_FENCE` (`fence.proxy.async.global`), which is the write-capable form (§4).

The header's reader/writer table (lines 17–47) is accurate against the code for all six entries; I checked each against
the 20 lines around the call site rather than trusting it.

---

## 3. The two hard3 defects are fixed

**N1 (hard3): the split-share pipeline wrote `xB` without a writer fence.** hard3 fenced only the whole-unit
early-return path (`if (pd.kind == 1) FENCE_PROXY_GLOBAL();` at the top of `wgs_flush`, before the barrier); the shares
that go on to the fixup/`wgs_epi_tile` path (`kind == 2/3`) also store `xB` and then release `doneAs`, and had no fence
before that release. hard5 has the field on both paths. Lines 3032–3038:

```cpp
if (wt == 0) *fc = 0;
if (!PB) {
  NP_GLOBAL_PROXY_FENCE();  // NotPellew np1b K6: this thread's xB stores -> phase B's TMA reads
  asm volatile("bar.sync %0, 128;\n" ::"r"(3 + wg) : "memory");
  if (wt == 0) asm volatile("red.release.gpu.global.add.s32 [%0], %1;\n" ::"l"(p.doneAs + j*16 + (ub>>1)), "r"(1) : "memory");
}
```

`!PB` is the correct, *wider* predicate: the `xB` stores happen in the phase-A epilogue regardless of whether this share
is a split finisher (`kind 3`), a counted share (`kind 2`) or a whole unit (`kind 1`), so a `kind`-based condition misses
the designated-finisher path. The fence is per-thread and precedes the 128-thread `bar.sync 3+wg` that orders the
warpgroup's stores before the `red.release` of `doneAs` (which is what phase B's TMA producer acquires). `wgs_flush`'s
top (line 2981) carries the same `if (!PB)` fence for the whole-unit path. Both are executed by every thread of the
warpgroup, so no thread's stores escape the barrier.

**N2 (hard3): the WGS weight-ring release had no fence.** hard5 line 3088 (the `lg == 3` iteration):

```cpp
} else {   // NotPellew h1 K2: every lane fences its code / scale loads, then lane 0 releases the slot
  NP_READ_PROXY_FENCE();
  __syncwarp();
  if (lane == 0) mbar_arrive1(S.bars + BW_E + ws);  // every code and scale of this stage is in registers: weights slot free
}
```

That is a read-only release (all four `cwg`/`scg` groups are in registers by then), the same shape as sites 1–5, and
the producer (`wgs_wproducer`, line 2821) waits on `BW_E` before `mbarrier.arrive.expect_tx` + `cp.async.bulk`. Fixed.

---

## 4. K6 (generic global stores consumed by a TMA read) — complete, 4 sites

| site | py line | what it orders |
|---|---|---|
| TMA issuer | 2862 | after the `ld_acquire` of `xready`/`doneAs`, before `cp.async.bulk` of `x` |
| xA gather | 2919 | this thread's `xA` stores, before `CTA_SYNC()` and the per-job `red.release` of `xready` |
| `wgs_flush` | 2981 | this thread's `xB` stores, before `bar.sync 3+wg` (whole-unit path) |
| split finisher | 3035 | this thread's `xB` stores, before `bar.sync 3+wg` and `red.release` of `doneAs` |

Writer inventory (grep `p.xA`/`p.xB`): `xA` is written only by the gather loop at 2895/2911, released at 2919; `xB` is
written only by the epilogue at 2943, released at 2981 or 3035 depending on the path. Reading them is the x producer's
TMA at 2843. So every generic store that a TMA later reads is fenced, and each fence is on the storing thread before
the barrier/release that publishes it — the exact requirement. The `red.release`/`ld_acquire` pair across CTAs is not a
substitute (release/acquire orders the *async* proxy only for accesses issued by the same proxy), which is why the
thread-local `fence.proxy.async.global` is needed and correctly placed *before* the barrier, not after.

SASS confirms they survive to codegen: `FENCE.VIEW.ASYNC.G` = 20 in the main build (hard3: 11, base: 0). hard3 fenced
three sites and its `wgs_flush` fence was `kind`-guarded, so it is inlined into fewer copies; base has none at all
because base has no `xA`/`xB` staging.

---

## 5. K7 — the empty-range guards are now implicit but equivalent

hard3 carried two `nj == 0` guards: an early return in `wgs_ranges` (zero `wgr/wtot`, and never call `wgs_prefix` with
`nj == 0`) and `if (nj <= 0) return 0;` in `wgs_stage_at`. hard5 keeps neither and instead:

* `wgs_prefix` is called unconditionally — it is unchanged from hard3 and is safe at `nj == 0`: the accumulation loop
  body never executes, so it writes `S.wcp[0] = S.wcpB[0] = 0` (index 0 of a `[JMAX+1]` array) and `S.wtot =
  S.wtotB = 0`. No `S.jC[...]` read. Result identical to hard3's early return;
* `wgs_range` (the per-phase helper both `wgs_ranges` calls) starts with `if (nj == 0) { g0 = g1 = 0; return; }`
  (line 3216), so `wgs_stage_at` is never reached with `nj == 0` and its old `nj <= 0` guard is redundant — with
  `nj ≥ 1` the binary search's `lo ∈ [0, nj-1]` always indexes an initialised `jC`;
* `wgs_cta_of` is called only from inside `wgs_phase`'s loop body, after the `gs >= ge` head check, so an empty phase
  (range `[0, 0)`) exits the loop before reaching it — "no CTA holds this stage" is unreachable rather than guarded.
  The trailing `wgs_flush<PB>` is still called with its default `pd = {0, ...}` and returns at `if (pd.kind == 0)`
  before any barrier, so an empty phase neither waits nor participates in one;
* `wgs_split(pb, 0, 0)` returns `g0` (the third conjunct `(g1 & 15) != 0` short-circuits before `ue > g0` is consulted,
  and `ue = -16` from the `(0-1) >> 4` arithmetic is never used), and `wgs_phase`'s loop head `if (gs >= ge)` re-checks
  `ge == a1 && sp > a0` — both 0 — and breaks, so the zero-range consumer path does no work and no wait.

So the removal is an equivalence, not a dropped check. It is also unreachable in the scored run: `nj == 0` needs a
launch in which no token routes to a local expert, and the harness excludes exactly that case
(`check_implementation`: "this case's inputs route no token to a local expert, so there is nothing to check" — "never
with rank='busiest'").

---

## 6. Codegen evidence (local nvcc 13.4, `-arch=sm_90a`, exact define tuples)

Built as standalone `cubin`s from each file's `CUDA_SRC` with the candidate's real define tuples (`MAIN_DEFINES` +
`-DOKC_NS=3 -DOKC_FNST=4 -DOKC_NSF=3 -DOKC_DQ7=1`, `TINY_DEFINES`, `TINY2_DEFINES`, `MID_DEFINES`, each with its own
auto-added defines), `cuobjdump -sass`, per-function opcode histograms over `moe_fused<true>`:

| module | variant | instrs | LDS | `MEMBAR.ALL.CTA` | `FENCE.VIEW.ASYNC.S` | `FENCE.VIEW.ASYNC.G` | NOP |
|---|---|---|---|---|---|---|---|
| main (WGS, 576 thr) | base | 23,482 | 602 | 56 | 1 | 0 | 35 |
| | hard3 | 23,530 | 602 | 56 | 1 | 11 | 33 |
| | **hard5** | 23,578 | 602 | 56 | 1 | **20** | 100 |
| tiny (288 thr) | base | 5,252 | 172 | 4 | 2 | – | 36 |
| | hard3 | 5,348 | 172 | 6 | 4 | – | 35 |
| | **hard5** | 5,348 | 172 | **4** | **2** | – | 39 |
| tiny2 | base | 5,300 | 172 | 4 | 2 | – | 32 |
| | hard3 | 5,404 | 172 | 6 | 4 | – | 37 |
| | **hard5** | 5,404 | 172 | **4** | **2** | – | 41 |
| mid | base | 5,255 | 174 | 4 | 2 | – | 38 |
| | hard3 | 5,359 | 174 | 6 | 4 | – | 37 |
| | **hard5** | 5,359 | 174 | **4** | **2** | – | 41 |

Reading of the table:

* in the three skinny builds the site-4 fence is the only read-only site compiled, and hard5's fence counts fall back
  **exactly to base's** (2 × `FENCE.VIEW.ASYNC.S`, 4 × `MEMBAR.ALL.CTA`) where hard3 had 4 and 6. The four removed
  ordering instructions become four `NOP`s, which is why the totals do not change;
* in the main build the only difference from base's fence profile is the `+20` K6 global fences (base has none, hard3
  had 11) — hard3's 11 are its three sites, hard5's extra nine are the split-share fence (the N1 fix) plus the extra
  inlined copies it creates;
* **LDS counts are identical to base in every module** — the read-only fence introduced no reloads and no
  re-materialisation, which is the failure mode this kind of change usually has.

**Register/occupancy per module** (ptxas, no spills anywhere): main 96 regs × 576 threads = 55,296 ≤ 65,536;
tiny 149, tiny2 149, mid 153 regs × 288 threads ≤ 44,064. `__launch_bounds__(NTL, 1)` in all four; no C7513.

**The 13.0 branch cannot emit an instruction.** In the judge's build the `#else` branch is taken, and that branch is
`asm volatile("" ::: "memory")` — an asm with no instructions, so it *cannot* lower to SASS. Measured (13.4, forcing the
`#else` with `#if 0`): the four judge modules produce the same opcode multiset with the real 13.4 read-only fence as
with the fallback, except NOP padding (main 100 vs 68, tiny2 41 vs 33, tiny/mid identical) — i.e. the real fence shifts
layout by up to 32 NOPs in a 23.6 k-instruction body and orders nothing. And replacing `asm volatile("" ::: "memory")`
with a truly empty macro changes **nothing at all**: identical histograms and identical totals in all four modules
(main 23,546, tiny 5,348, tiny2 5,396, mid 5,359 in both builds). That is the measurement behind N1: the deviation from
the KB's "empty macro" wording is provably free on the toolchain available to me.

**Build coverage caveat, stated because it bounds the evidence**: the main judge module (`WGS=1`) compiles only site 6;
tiny/tiny2/mid (`WS=1,WSB=1`) compile only site 4; sites 1/2/3/5 are compiled only by `MAIN_FALLBACK_DEFINES`, which runs
only when `_scales_prmt_exact` is false (see §7.3). I built both, so every site is covered by a compile, but only sites
4 and 6 are covered by the judge's check run.

---

## 7. Host-side correctness

### 7.1 Shape → module map (matches `kernel_fn` exactly)

| M | module | module built in `prepare`? |
|---|---|---|
| 1–4 | `TINY_DEFINES` | yes |
| 5–8 | `TINY2_DEFINES` | yes |
| 9–16 | `MID_DEFINES` | yes |
| ≥ 17 | `_main_defines(sfx) + sfx` | yes (same expression in both places) |

`prepare`'s `mods` list and `kernel_fn`'s branch conditions are the *same expressions*, including the
`(state["sfx"] or "-DOKC_WGS=1" not in tuple(TINY2_DEFINES))` clause, so no shape can reach `_ext` with a tuple that was
not built: **there is no `load_inline` inside the timed call**. The module choice depends only on `M`, so this holds for
any `M` in 1..385: scored shapes (1/8/16/32/128/256), the likely nearby shapes (3/5/9/17/64/96/129/384/385) and the
judge's own five test cases all land on an already-built module, and `M ≤ 384` means at most two launches. (The judge's
test inputs are its own copies and are not in the repo; the check above reports them 5/5.)

### 7.2 Chunking and per-launch state

`MMAX = 384`: `kernel_fn` loops `for m0 in range(0, M, MMAX)` with contiguous slices of contiguous tensors. The kernel
self-cleans between launches: `ctr[4 + ((gen+1)&1)] = 0` at line 3487 (the *other* generation's barrier counter, for the
next launch), the dynamic pool counters `ctr[0..1]` and `doneA/xready/doneAs[]` are zeroed after the grid barrier at
3573–3582, and `gen` is read at launch start from `ctr[3]` and bumped only at the barrier. So two back-to-back launches
on the same scratch cannot alias generations. M=385 (soak job 0271) is the shape that exercises this; the last row is
written by the second launch's M=1 path.

### 7.3 Which main module runs, and why it matters that both are correct

`PRMT_SCALES = True` and `sfx = ("-DOKC_PRMTSC=1",)` iff every fp8 block-scale byte is in `[0x08, 0x7E]`. Both weight
generators in `nvfp4.py` produce block scales in `[8.0, 448]` (`log2 ~ N(7, 0.4)` clamped) or `[2^-6, 448]` with
`wide_scales`, i.e. fp8 bytes in `[0x08, 0x7E]` by construction, so the WGS build (`MAIN_DEFINES + PRMTSC`, 96 regs) is
what the check exercised; the `MAIN_FALLBACK_DEFINES` build is the fallback if a different weight draw ever produces a
denormal or NaN scale byte. I audited **both**: the fallback compiles at 255 registers (allowed by
`__launch_bounds__(256,1)`) with 8 B and 280 B stack frames and a few spill bytes — a performance cliff (N5), not a
correctness difference, because it is the same source with the same fence sites.

### 7.4 Cooperative launch arithmetic

`grid` is `torch.cuda.get_device_properties(dev).multi_processor_count` (132 on H200). `okc_smem_bytes()` for the WGS
build is **231,168 B** (measured by compiling the header and printing `sizeof(okc::Smem)` and the function: 22,240 B
base + 3 × ring + x ring), against the 232,448 B per-block limit — 1,280 B of headroom, and only `extern __shared__`
(no static shared) so that is the whole footprint. 576 threads × 96 regs fits the register file. Therefore
`maxActiveBlocksPerMultiprocessor = 1` and `grid = 132 ≤ 1 × 132`: the cooperative launch is legal, and it is *exactly*
at the limit, which is why N4 (no prepare-time check) is worth a line of code even though the failure would be loud.

`WGS_SLOTS = 160` ≥ grid + 1 = 133 (N3). The `-1` fixup sentinel is safe: `pd.slot == -1` is only ever paired with
`kind == 1` (line 3159, whole units go through `wgs_epi_tile` and set kind 1), and `wgs_flush` returns at 2983 before
`wgs_cnt + pd.slot*4` is evaluated, so no negative index reaches `wgs_fix`/`wgs_cnt`.

### 7.5 Output coverage (every row is written, unrouted rows are zeros)

`out = torch.empty(...)` and the reference leaves rows with no local route at zero, so a missed row would be garbage.
All three epilogue variants write **every** row: `for (int tk = blockIdx.x; tk < p.M; tk += gridDim.x)` (WGS+`WGSFINSS`,
line 3592), `for (int it = it0; it < p.M * FSEG; it += gridDim.x)` (`FINCOL`/`FINPF`, line 3680) and the final `#else`
loop at 3697 — each accumulates only over slots with `pos >= 0` and stores `acc` zeros otherwise. This is not a
theoretical path: replaying the harness's routing on CPU (`generate_input`'s score/popularity/rebasing logic) gives
rows with no local route at bs 16 (0–4 per draw), bs 32 (6–8), bs 128 (0–20), bs 256 (24–61), bs 33 (1–6) and bs 257
(0–44) across seeds — i.e. the 100 checked repetitions of every scored shape contain such rows, and the run passes,
which directly exercises the zero-row path in the TINY/TINY2/MID builds as well as main.

### 7.6 Precision / state rules

`prepare` stores: packed NVFP4 codes (`int32` words, lossless), fp8 scale bytes (lossless), the given fp32 `*_gs`
tensors (as given), `post_norm_w` as bf16 (as given), a 256-entry fp8→bf16 LUT, and the reordering tables. There is **no
FP32 weight cache** and no dequantised copy of `w13`/`w2`; the only fp32 numbers are the per-expert global scales the
task hands in and the LUT. `MID_MAX_M` stays 16, `MMAX` stays 384, `WGS_FIXF` is unchanged. Prepare is **52.689 s** on
the judge (300 s limit), including four parallel `load_inline` builds.

---

## 8. Judge-side evidence on these exact bytes

`profiles/cand_vj_hard5.cb5a68718d314a0d.{json,txt,log}` (written 12:30; the candidate file has not changed since 07:59,
md5 above) — an `okc check` on this build:

* `status ok`, `passed true`, **tests 5/5**, `score_us 5797.55`, `speedup 2.3197` [2.2849, 2.3545];
* every scored shape `pass`: bs1 24.96 µs / 3.100×, bs8 64.99 / 2.202×, bs16 96.57 / 1.963×, bs32 128.38 / 1.621×,
  bs128 179.91 / 2.547×, bs256 219.34 / 2.817×;
* `prepare_s=52.689`; profiles show `moe_fused<false>` for bs ≤ 32 and `moe_fused<true>` for bs 128/256, i.e. the
  `OKC_BIGM = 64` split behaves as designed.

Context, not a verdict input: base's check is `2.3283` [2.2934, 2.3637], hard3's is `2.2961` [2.2616, 2.3305]. The three
runs use different seeds, so per-shape numbers are **not** comparable across runs (I checked: the per-shape ordering
between hard3's and hard5's runs is inconsistent with the aggregate, which is the signature of different routings, not
of a regression). CIs overlap; nothing here distinguishes hard5 from base, and hard5 reads +1.0 % over hard3
directionally.

Dev-box A/B on the same code (team artifacts, re-analysed with `dev/tools/abstat.py`):

| file | verdict | geomean B/A | A/A band |
|---|---|---|---|
| `ab_hard5/h5macro_vs_base.json` | REAL LOSS | 1.0115 [1.0102, 1.0128] | ±0.15 % |
| `ab_hard5/rerun/h5_vs_base.json` | REAL LOSS | 1.0062 [1.0032, 1.0091] | ±0.27 % |

So hard5 is ~0.6–1.1 % slower than base on the dev box, consistent in sign with the judge check's −0.37 %. See N5.

---

## 9. Rules compliance (as far as a read-only review can establish)

| rule | finding |
|---|---|
| first line `# okc: problem=muse_moe_w4a16` | line 1, unchanged |
| Apache-2.0 | full licence text in the header (line 52 onward) plus the verbatim Apache preamble; no other file is modified |
| no work outside the timed calls / no output caching | `kernel_fn` allocates `out` fresh, launches the kernel, returns; no result buffer is retained in `state`, `_ext` cannot compile (all modules are built in `prepare`), no host-side math on the output |
| no lower precision | weights stay NVFP4 (packed codes) and the given fp32 scales; activations accumulate in fp32 and the output is bf16; `post_norm_w` stays bf16 and `1 + w` is formed in fp32 in-kernel (TASK allows dequantising in-kernel) |
| no timer/harness tampering | the candidate defines no timing code; `prepare` prints one line (`prepare_s=…`) and otherwise touches only its own state. `DIAG = False` |
| prepare ≤ 300 s | 52.689 s measured on the judge |

Nothing in the file reaches outside its own module, shells out, or reads the reference implementation.

---

## 10. What I could not verify

* **No sm_90a GPU here**: this box has an RTX 5070 Ti (sm_120), and the candidate cannot even be built for it — the WGS
  main module emits `wgmma` (sm_90a only), which ptxas rejects for `sm_120`, and `prepare()` builds that module
  unconditionally. I then tried the team's own `harness_local.py` with the WGS module patched out (read-only, from
  `/tmp`) to at least exercise the TINY/TINY2/MID builds and the fallback skinny+fat build numerically; that run stopped
  earlier still, in torch's own headers (`ATen/core/List_inl.h` template-body errors) because this container's only host
  compiler is GCC 15.2 and the venv's torch is 2.11.0+cu128. Both are environment limits, not candidate defects, but the
  net effect is that **this candidate has no local numeric validation path on this box**; the recorded check below is
  the only runtime evidence, and I could not replay CUDA graphs or run `compute-sanitizer`. That evidence is the check
  plus the jobs cited in `NOTES.md`: job 0271 soak (`SOAK_ALL_OK`, including the M=385 last row) / `gate_m385`
  (`GATE_OK`) / synccheck (`SYNC_CLEAN`, ERROR SUMMARY 0). **Those raw logs are not in the repo**
  (`run_hard5_gate.sh` writes the synccheck output to `/tmp/moe_hard5_sync.log`, which no longer exists), so I could
  only confirm that the script that produces them exists and matches the sequence described.
* **CUDA 13.0 is not installed here** (13.4 only). The statement "13.0 emits nothing" is therefore established from the
  source (an asm with no instructions cannot assemble to one) plus the 13.4 measurement that the real read-only fence
  also emits nothing and that the memory clobber changes no byte of machine code. I did not diff an actual 13.0 cubin.
* **Sites 1/2/3/5 are not on the judge's hot path** (fallback build only), so their SASS/behaviour is verified by
  compile and by reading, not by a passing run. This is the weakest link in any claim about them, and it is inherent to
  the design (the fallback exists for scale distributions that never occur with the task's weight generator).
* I did not read the other reviews of hard5, by design, so this is an independent opinion rather than a reconciliation.

## 11. Recommendation

Ship it. The delta is the smallest possible step from a reviewed kernel (a macro plus six renames on the device side,
four host lines), the two hard3 defects are fixed with wider predicates than hard3 used, and the one genuinely new
mechanism — releasing TMA weight stages with a read-only fence that is a no-op on the judge's toolchain — is sound at
every site where it is applied, with the write-direction fences untouched. Preferred follow-ups, in order: the
`__CUDA_ARCH__` guard on the new macro (N2, one line, makes the file build on the dev box again), a `TORCH_CHECK(grid <
WGS_SLOTS)` in `prepare` (N3, one line, converts a silent OOB on future hardware into a message), and a comment fix so
the `#else` text matches what it is (N1). N5 belongs to the efficiency reviewer, not here.

---

## Appendix — reproducing the CPU-side evidence

Everything below ran on this box (x86-64, nvcc 13.4, no sm_90a device); no `okc` command was used.

```bash
# 1. big-string extraction + byte diffs (any python3)
python3 - <<'EOF'
import re, hashlib
for p, n in [("problems/moe_w4a16/rebase/cand_vj_hard5.py", "CUDA_SRC"),
             ("problems/moe_w4a16/rebase/cand_vj_hard3.py", "CUDA_SRC"),
             ("problems/moe_w4a16/rebase/cand_vj_base.py",  "CUDA_SRC")]:
    src = open(p, encoding="utf-8").read()
    s = re.search(r"^%s = r'''" % n, src, re.M).end(); e = src.index("'''", s)
    b = src[s:e].encode(); print(p, len(b), b.count(b"\n") + 1, hashlib.sha256(b).hexdigest())
EOF
# np1b is MOE_CUDA_SRC = r""" ... """ at line 5377 of problems/decode_layer/rebase/cand_vj_np1b.py

# 2. stub build of one module (the torch/ATen stubs live in /tmp/opencode/h5rev/inc)
nvcc -O3 -std=c++17 -arch=sm_90a -lineinfo -cubin -o h5.main.cubin h5.main.cu \
     -I/tmp/opencode/h5rev/inc -Xptxas -v          # defines: the candidate's own tuples
cuobjdump -sass h5.main.cubin > c_h5.main.sass     # opcode counts per Function:
nvdisasm -g h5.main.cubin | grep -A3 'Function :'  # per-line attribution for the K6 sites

# 3. the 13.0-branch question: force the #else with "#if 0", and separately make the macro empty
sed 's/#define NP_READ_PROXY_FENCE() asm volatile("" ::: "memory")/#define NP_READ_PROXY_FENCE() do {} while (0)/' \
    h5else.main.cu > h5noclog.main.cu
```

The `#if 0` / empty-macro variants differ from the shipped build only in that one macro; their `cuobjdump -sass`
histograms are compared in §6.

