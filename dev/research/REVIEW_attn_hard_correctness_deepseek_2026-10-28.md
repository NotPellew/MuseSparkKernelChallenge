# Independent correctness review #2 — `problems/attention_decode/rebase/cand_vj_hard.py`

- **Reviewer role**: independent pre-submit correctness review (deepseek). I did not read any other reviewer's
  report for this file, and I ran no `okc` command.
- **File**: `problems/attention_decode/rebase/cand_vj_hard.py`, md5 `87b4ea6fd6bf4c6d5d80642be7d4565b`
  (verified locally, 5431 lines, `python -m py_compile` clean).
- **Base**: `rebase/cand_vj_base.py`, md5 `5c05547772c26067c09f69a5276f0a09` (verified).
- **Upstream**: `h200/vjeux_cmp/vjeux/muse_attention_decode.py`, md5 `b6fe4c7a60aa863dcccf7e3676c6ed97`
  (vjeux okc-2026 `3fa2f6b8c529a1107581dda54cfbb0b818223437`, Apache-2.0).
- **Recorded judge state**: check `300271652ea243a0`, 16/16, 2.5678× [2.529, 2.606], content hash
  `b910d597b36f544ccf386076265ce1d7c09e5f3f1f04a5e48d20693de8589bd5` (per `rebase/NOTES.md`; not re-run here).
- **VERDICT: CLEAN WITH NITS.** No math or precision change, no new race or deadlock, no invalid path found for the
  scored, test or listed nearby shapes. Seven nits, none blocking.

---

## 1. Method and diff inventory

Three independent diffs, all agreeing:

**(a) Whole-file diff, hard vs upstream** — 8 hunks, +239/−4 lines. Base vs upstream is a single header hunk
(+209 comment lines, no code line touched: `diff` says `@@ -1,4 +1,213 @@`, 0 removed). Hard vs base is the same
8 hunks: the header block (2 base header lines replaced by 12) and seven code hunks. The 4 removed lines vs
upstream are exactly the lines the hardening replaced (`if (cl || pdl) {`, `cudaLaunchAttribute attr[2];`,
`cudaLaunchKernelEx(&cfg, kern, q);`, `name=f"okc_attn_v298{tag}_{arch}"`).

| # | site | change |
|---|---|---|
| 1 | `cand_vj_hard.py:1-18` | attribution/change header (replaces base's header comment) |
| 2 | `:2144` | `fence_proxy_async();` before the producer `bar.sync 2, NP` |
| 3 | `:4873-4875` | `static int g_np_coopl = 0;` |
| 4 | `:4971`, `:4980`, `:4994-4998`, `:5001-5006` | `coopl`, `attr[3]`, cooperative attribute, checked launch result |
| 5 | `:5127` | `g_np_coopl = major >= 9 ? 1 : 0` in `run()` |
| 6 | `:5155` | module name `okc_attn_v298k23{tag}_{arch}` |

**(b) Python AST diff** (`ast.dump(..., include_attributes=False)`, long string constants replaced by their SHA-256):
the two files are **identical** except (i) the `CUDA_SRC` constant hash and (ii) `'okc_attn_v298'` →
`'okc_attn_v298k23'`. Module imports, top-level statement list, all classes and all functions are identical.
String-literal multiset: only those two entries differ. Comments are invisible to the AST, so the header was
checked by the textual diff.

**(c) Literal-value hash of every string/bytes constant** (including the 237,765-byte `CUDA_SRC` and the 623-byte
`CPP_SRC`): exactly two entries differ, the same two as (b). No numeric constant changed anywhere
(`_TUNED`, `OKC_*` Python flags, `_plan`, `_fallback`, `LOG2E`, … all identical).

So the claim "no math or precision change" is established structurally, not by reading: **every** line of scoring
and numerics code is the upstream bytes.

## 2. Compile check for sm_90a (local, `dev/gpurun` + nvcc 13.4)

`nvcc` 13.4.92 is available, but there is no local torch install, so `CUDA_SRC` was extracted (`CUDA_SRC` is
self-contained except for `<torch/extension.h>` / `<ATen/cuda/CUDAContext.h>`) and compiled against a ~25-line
stub of `torch::Tensor` / `TORCH_CHECK` / `at::cuda::getCurrentCUDAStream`.

```
nvcc -std=c++17 -O3 -gencode arch=compute_90a,code=sm_90a --expt-relaxed-constexpr -DOKC_SM90=1 -c
```

- hard: **rc 0**, 0 errors. base: **rc 0**, 0 errors. (The first attempt with `-arch=sm_90a` mis-targeted
  `.target sm_90` and failed on `wgmma`; `-gencode arch=compute_90a,code=sm_90a` is the form the file itself uses,
  `cand_vj_hard.py:5159`.)
- **All 20 kernel instantiations get identical register and barrier counts in base and hard** — e.g.
  `<L=1,FLAT=0,MODE=3>` 124 regs / 1 barrier, `<L=1,FLAT=0,MODE=11>` 120/1, `<L=8,FLAT=0,MODE=15>` 96/16,
  `<L=8,FLAT=0,MODE=3>` 121/16, `<L=8,FLAT=1,MODE=0>` 80/16, `<L=1,FLAT=1,MODE=0>` 128/3. (MODE 11 and 15 are
  the `OKC_SPEC` builds that decode 1 full / verify 1 full / verify 1 sliding actually launch, §6.) So K2 changed
  neither allocation nor occupancy, and the `cudaOccupancyMaxActiveBlocksPerMultiprocessor` values the host uses for
  the `q.coop`/`q.resident` guards (`:4913-4921`) are unchanged from the base file that checked at 2.5530×.
- **`FENCE.VIEW.ASYNC.S` count across the whole SASS**: base 41, hard 42. The single addition is in
  `<L=1, FLAT=1, MODE=0>` (the q_len 1 flat kernel) and nowhere else — exactly the "producer mode, `OKC_TMAPG` on,
  `OKC_TMAPG8` off" claim (`:1979`, `:380-382`).
- SASS placement in that kernel: `ARRIVES.LDGSTSBAR.64.ARVCNT [UR23+0xc580]` → `MEMBAR.ALL.CTA` →
  `FENCE.VIEW.ASYNC.S` (hard `0xb710`) → the three address-arithmetic instructions `UIADD3`/`VIADD`/`UISETP`
  (rotated around the fence) → `BAR.SYNC.DEFER_BLOCKING 0x2, 0x80` (= `bar.sync 2, 128` = NP; base has it at
  `0xb6d0`, hard at `0xb760`). A mnemonic-level diff of the whole `<1,true,0>` function (base 3432 instructions vs
  hard 3440): the only semantic additions are `MEMBAR.ALL.CTA` + `FENCE.VIEW.ASYNC.S`; the other six inserted words
  are four predicated-off `@!PT LDS RZ, [RZ]` padding instructions and two trailing alignment `NOP`s.

A focused API probe (`/tmp/opencode/probe_k2k3.cu`) also compiled `cudaLaunchAttributeCooperative` +
`val.cooperative` + `cudaLaunchKernelEx` in a 3-slot attribute array for `sm_90a`: clean.

## 3. K2 — the producer page-index WAR fence (`:2144`)

Mechanism, from the code: the page-index ring has `PS = 4` slots, `PD = 3` tiles of lookahead (`:1981`).
Iteration `x` does `fetch_pages(x + PD)` (TMA into slot `(x+PD)%PS = (x-1)%PS`), then `load_pages_t(x)` waits on
`pbar[x%PS]` and *reads* it with generic `LDS` (`:2012-2022`), then at the end issues
`bar.sync 2, NP` "slot `x % PS` is free for tile `x + PS`" (`:2145`). Tile `x+PS` is fetched at the top of
iteration `x+1` (`fetch_pages((x+1)+3) = x+4` → slot `x%4`). So the release/refill pair is exactly one iteration
apart and the barrier is the release. `OKC_PGCONT = 0` (`:378`), so `pgb == 0` and the `x % PS` reading of the
comment is exact in the shipped build.

The hazard is generic-read → async-proxy-write on the same shared address (WAR across proxies). The file's own
`fence_proxy_async()` (`:1092-1096`, `fence.proxy.async.shared::cta`, guarded to `__CUDA_ARCH__ >= 900`) placed per
thread before the CTA release barrier is the canonical CUTLASS `fence_view_async_shared()` + barrier shape, and it
is the same idea as `problems/decode_layer/rebase/make_h1.py` K2 (`NP_WAR_FENCE(); CTA_SYNC();`,
`make_h1.py:53-89`). A proxy fence can only add ordering, never remove it, so the worst case is cost, not
correctness.

Which shapes execute it: only the q_len 1 **flat** kernel (`_plan` returns `flat=1` for "full layer, 1 < B ≤ 512",
`:5231-5237`; `TMAPG_ON = OKC_TMAPG && (L == 1 || OKC_TMAPG8)` with `OKC_TMAPG8 = 0`, `:1979`, `:380-382`), i.e. the
scored shapes `decode 16 full` and `decode 32 full` (kernel `<1,true,0>`, judge medians 86.446 vs base 86.819 µs
and 166.223 vs 166.175 µs, both ≤ 0.4 %), plus the five flat q_len 1 test shapes (`batch 4 ctx 3000 full`,
`batch 8 ctx 8192 dp full`, `batch 2 ctx 9000 full`, and both `batch 4 ctx 80000 full` entries). Note the four H200
paired `TIME_RATIO`s in `NOTES.md` are
batch1 sliding q1, batch1 full q1, batch16 full **q8** and batch32 full **q8** (`NOTES.md:117`), so none of them
executes the K2 site (the first two are per-request, the last two are the `TMAPG8 = 0` flat build); the evidence
for K2 being free is the two judge medians above. The fence runs once per 64-key tile — roughly 76 tiles per CTA
at b16 (1.28 M keys / 264 CTAs / 64) and 152 at b32 — against a tile body of one TMA page-index box plus 64-key
attention, i.e. a barrier-adjacent fence on a memory-bound shape.

Not a barrier hazard: K2 introduces no barrier. In the shipped build `bar.sync 2` has two compiled PCs — segment init
`:1991` and tile end `:2145` — both executed by *all* NP producer threads in the same order (control flow there is
thread-uniform: `ntiles`, `PGCONT`, `PTR` are all compile-time or CTA-uniform), so the barrier instances line up.
The two other `bar.sync 2` sites, `:4796` and `:4815`, live in `run_dynamic` under `#if OKC_DYN`, and `OKC_DYN = 0`
(`:508`), so they are not compiled. The `OKC_PTR` site `:2057` needs `L == 8` (and `OKC_PTR = 0`) while
`TMAPG_ON` needs `L == 1` here, so the two cannot co-exist.

## 4. K3 — cooperative launch for grids that already set `q.coop` (`:4873-4875`, `:4971-5006`, `:5127`)

**Does it turn on `q.coop`?** No. `q.coop` still comes only from `p.coop = OKC_COOP ? (tma>>1)&1 : 0` (`:5114`) and
the plan (`:5342-5347`), and is still cleared by the two residency guards (`:4929`, `:4951-4969`). K3 only reads it.
`coopl = g_np_coopl && q.coop && !cl` and `q.coop` is never written afterwards, so the *kernel build* and the
*finalize path* are unchanged: `kern` is selected at `:4934` and the `OKC_ONE`/`OKC_SPEC` upgrades at `:4936-4950`
happen before.

**Does `coopl` imply "this grid actually waits in-grid"?** On the shipped configuration, yes — and the converse
(never waiting when `coopl`) is *not* guaranteed, but is harmless:
- per-request `MODE 3/7/11/15`: `M_COOP` is true and the coop finalize at `:3989-4067` runs;
- flat with `L == 8`: `flat_finalize` runs (`:3986`, from the kernel's tail);
- flat with `L == 1` and `coop=1` (not produced by any current plan: `_launch:5343` defaults `coop` to 0 unless
  `L == 8`) would take a cooperative launch without needing it. Harmless: an extra residency check.
- cluster launches (`cl`) are excluded, which is required — cluster and cooperative attributes are not combined
  here and the cluster build's `M_COOP` is false anyway (`:1925`).
- With the shipped plan tables, `_plan()` returns `cs == 0` on **every** path, so the cluster branch
  (`cl = cs > 1 && clusters`) is unreachable at run time; `pdl` is off (`OKC_PDL = 0`, `tma` bit 16 never set).
  In practice the *only* launches that use `cudaLaunchKernelEx` are the cooperative ones.

**Empirical check of the API semantics** (local RTX 5070 Ti, CUDA 13.4 driver, plain runtime API — no torch;
`/tmp/opencode/probe_coop_graph.cu`):

```
occupancy: 12 blocks/SM -> max coop grid 840
coop launch inside capture                 -> no error
cudaStreamEndCapture                       -> no error
cudaGraphInstantiate                       -> no error
replay 0: launch no error, sync no error, blocks ran 840 (expected 840), total 840
replay 1: ... 840 (total 1680)
replay 2: ... 840 (total 2520)
coop launch, grid = limit + 1              -> too many blocks in cooperative launch (720)
non-coop launch, grid = limit + 1          -> no error (0)
```

Three things this pins down:
1. a cooperative launch is capturable and **replays correctly**, with every block executed on each replay;
2. `cudaOccupancyMaxActiveBlocksPerMultiprocessor * SMs` is exactly the limit the driver accepts (840 ok, 841
   refused), i.e. the host guard at `:4929`/`:4965` agrees with the driver's check to the block — so no shape that
   passes the guard can be refused;
3. the base file's path (no attribute) **silently accepts** the same over-large grid, which is the situation where
   `q.coop == 1` without co-residency and the grid barrier would spin until `SPIN_CHECK` traps (`:622-624`,
   `__trap()` after 2^24 polls). K3 converts that silent case into an immediate, named error
   (`:5001-5006`). That is a net reduction in risk, not an addition.

The judge's own evidence agrees: `0063` shows the host frame `cudaLaunchKernelExC` from `launch<8>`, `0069` soaked
the 12 scored shapes at 2000 graph replays with `ref0=True refN=True`, and the exact-file check passed 16/16.

**Deadlock analysis.** `SPIN_CHECK` → `spin_fail()` → `__trap()` (`:622`, `:624`) bounds every in-grid wait, so
even a violated assumption cannot hang the run; and with the attribute the assumption is now driver-enforced.
`OKC_YIELD` is 0 (`:631`), so the only in-grid sleeps are the three coop/parity spins (`:4021`, `:4048`, `:4064`)
and `flat_finalize`'s (`:4211`, `:4229`, `:4240`).

## 5. Cross-replay state in the atomic-then-zero workspace

Independent read of the mechanism (all upstream; K2/K3 do not touch it):

- `_workspace` (`:5184-5194`) allocates **`torch.zeros`** per device, grows only, and is never host-zeroed again;
  the kernel zeroes what it uses each launch. First-use-from-garbage is therefore impossible.
- Intra-launch ordering: producers `red_v4`/`red_f32` into `ws_acc`/`ws_l` (`:3945-3973`), then
  `csync<WS,NT>()` (`:3984`, `bar.sync 1,NT` for the WS kernels, `__syncthreads` otherwise), then **one**
  `atom.acq_rel.gpu.global.add` by thread 0 (`:4010`, `:4032`, `:4120`, `:4193`, `:4218`). The release side is the
  CTA barrier plus the acq_rel RMW — the CUTLASS semaphore pattern, and `OKC_MERGE2`/`OKC_MERGE3` default to 1
  (`:323-328`), so no per-thread `gpu_fence` is relied on. The finalizer runs only when
  `old + mine == n_keys`, which for a given `bp` requires every split's arrival, hence every split's reds.
- `n_keys` bookkeeping is exact: splits tile `[lo, seq+L)` contiguously (`:4328`, `:4342-4343`:
  `start = lo + split*chunk`, `end = min(seq+L, start+chunk)`), splits with no keys return before the merge and
  contribute 0, so `sum(end-start) == n_keys` for every length draw (including the per-replay varying
  `spread="agentic"` lengths).
- Counters are per `(bp)` and zeroed at the end of the launch that used them: `ws_cnt[bp] = 0` after the last-CTA
  finalize (`:4162`), or, on the cooperative path with `OKC_PARITY` (default 1, `:563-566`), the *other* epoch's
  counter is zeroed and the epoch bumped (`:4029-4036`). Two counters alternate, so the counter a launch uses was
  zeroed by the previous launch that finalized the same `bp` (that launch used the other counter); the epoch store
  is ordered after every other split's increment by the acq_rel RMW, so a split's prologue read of the epoch
  (`:2369-2371`, `:2450-2451`, waited by `cp_wait<0>` + `csync`) cannot race with this launch's own epoch write.
- Cross-launch: plain zero stores by launch *N* are ordered before launch *N+1*'s atomics by kernel-boundary
  ordering on the same stream, and the judge replays candidate and baseline serially on one stream. The t/42 class
  is therefore not present in the strict form (atomics racing a *concurrent* plain-zero in the same kernel); it is
  the "next replay atomics a buffer zeroed by the previous replay" form, which the kernel boundary covers.

Residual (nit N6, not a defect on any passing path): if a launch ever traps or is aborted, the counters and
`ws_acc` are left dirty; the next replay of that parity would see a counter already `>= n_keys`, skip the wait, and
sum stale partials — wrong output rather than a hang. Only reachable *after* a prior failure, which fails the run
anyway.

## 6. Nearby / held-out shapes

`_supported` (`:5365-5369`) admits `head_dim == 64`, `hq == 8*hkv`, `hkv % 2 == 0`, `q_len in (1, 8)`,
`batch <= 512`, power-of-two page size, `batch*(hkv//2) <= 4096`; everything else takes `_fallback` (`:5386-5418`),
pure torch, correctness-safe. `_fits` (`:5421-5425`) keeps 32-bit indexing inside range.

Which shapes end up with `coop=1` (traced through `_plan` → `_launch` → the two residency guards at `:4929` and
`:4951-4969`): 7 of the 12 scored shapes, and both guards keep all 7 of them on a 132-SM H200. The kernels are the
ones `NOTES.md` records for the base medians (`kern` is chosen before K3 and K3 does not change it):

| shape | kernel | grid | occupancy | guard |
|---|---|---|---|---|
| decode 1 full | `<1,false,11>` | 252×1×1 | `occ_sp` 3–4 (120 regs, 57 KiB/CTA) | 252 ≤ 264 (at occ 2) |
| verify 1 sliding | `<8,false,15>` | 33×1×1 | `occ_sp1` = 2 (96 regs, 92 KiB) | 33 ≤ 264 |
| verify 1 full | `<8,false,11>` | 252×1×1 | `occ_sp` = 2 (112 regs, 92 KiB) | 252 ≤ 264 |
| verify 16 sliding | `<8,false,3>` | 8×16×1 = 128 | `occ_c` = 2 (121 regs, 92 KiB) | 128 ≤ 264 |
| verify 32 sliding | `<8,false,3>` | 8×32×1 = 256 | `occ_c` = 2 | 256 ≤ 264 |
| verify 16/32 full | `<8,true,0>` | 264×1×1 | `occ_f` = 2 (80 regs, 112 KiB) | 264 = 264 |

(`sm_n = sizeof(Smem<L,false>) + 1024` and `sm_f = sizeof(Smem<L,true>) + 1024`, `:4882`: 58368 B for L=1,
94208 B for L=8, 114688 B for the flat kernel; `NTX` 128 / 256 / 384. At two CTAs per SM the L=8 build needs
2·94208 = 188416 B ≤ 233472 and 2·121·256 = 61952 regs ≤ 65536; the flat build needs 2·114688 = 229376 B ≤ 233472
and 2·80·384 = 61440 regs ≤ 65536; three CTAs would need 282624 / 344064 B, so `occ = 2` is exact for every L=8
build. The L=1 build's 58368 B fits 4 CTAs by shared memory and 4 by registers (61440 ≤ 65536), so `occ_sp` is 3
or 4 depending on how the driver charges its per-block reserve; `252 ≤ 2·132` holds either way.) The judge's own
`0063` synccheck independently shows the flat `L=8` shape reaching `cudaLaunchKernelExC` from `launch<8>` with
`attn_kernel<8,true,0>`, i.e. `coopl == true` on the H200. All of these are covered by the recorded 16/16 and by the
2000-replay soak.
- listed nearby (`harness_ad.py:52-62`): `batch 8` sliding (`L=1`, 32×8 = 256 CTAs) and full (flat `L=1`, 264) →
  `coop=0`; `batch 48 full` (q_len 1) → flat 264, `coop=0`; `batch 24 full` (**q_len 8**) → flat 264, `coop=1`
  (same `<8,true,0>` 264 = limit as verify 16/32 full); `batch 7 ctx 2100 q8 sliding` → per-request coop,
  33×7 = **231 CTAs** (`occ_c` = 2 → 231 ≤ 264, the nearby grid closest to the limit); `batch 16 sliding page 16
  q8` → per-request coop, 8×16 = 128 CTAs; `batch 1 ctx 1 q8 full` → per-request, **1 CTA** (one tile, `n_splits` 1)
  and `coop=0`; `batch 3 dp full q1` → flat 33×1×8 = 264, `coop=0`; `batch 16 full page 64 q1` → flat 264,
  `coop=0`. For the 264-CTA coop shapes the
  guard margin is zero, i.e. exactly the residency limit; §4's probe shows the occupancy call and the driver's
  cooperative limit agree to the block, so a grid that the guard keeps is not refused.
- `batch 2, ctx 120000, q_len 4` is the only nearby shape routed to `_fallback` (nit N5): correct but slow, and
  identical in base and upstream.

## 7. Rules, harness interaction, state

- No host sync on the timed path: no `.item()`, `.cpu()`, `torch.cuda.synchronize`, `cudaDeviceSynchronize`,
  `cudaStreamSynchronize` or `cudaMemcpy` anywhere in the file; the only `printf` is the `OKC_SPINDBG` give-up
  report inside a device spin (`:4059-4063`, `OKC_SPINDBG = 0` at `:728`, so it is compiled out).
  `cudaGetLastError` appears once, on the extended launch's **error** path (`:5003`).
- No host-side data-dependent work: the Python host branches on shapes/`config`/`tma` bits only, and `out` is one
  `torch.empty` per call (`:5322`); the device kernel reads `seq_lens`/`cache_loc` as inputs, as upstream does.
- No work outside the timed call: no `prepare()`, and the first `load_inline` happens inside the first
  `kernel_fn` (documented; the judge's setup record is `prepare_s`).
- No caching of anything derived from `data`: `_INV_FREQ` is keyed by `rope_theta` (a config constant), `_WS` is a
  zeroed accumulator workspace, `_MOD` is the extension. The kernel does write the new FP8 K/V rows into
  `data["k_cache"]`/`data["v_cache"]`, which is the specified workload and what `reference.collect` reads.
- No harness interaction: no `os`, `sys`, `subprocess`, `socket`, `inspect`, `open`, `environ`, `eval`/`exec`,
  no `sys._getframe`, no timing objects, no imports beyond `math`, `typing`, `torch` (AST-verified identical to
  upstream).
- `OKC_DBGON`, `OKC_MRGDBG`, `OKC_SPINDBG`, `OKC_CLDBG`, `OKC_SEGDBG`, `OKC_SMDBG`, `OKC_COOPGUARD_TEST`,
  `OKC_SPINTEST` are all at their passive defaults (0 / undefined).

## 8. Apache-2.0 compliance

`:1-18` carries the source URL + commit, the file name, "Apache License 2.0", the copyright line, an explicit
change list, and the full license text through `:220`. That satisfies §4(a) (copy of the License), §4(b)
(prominent notices stating that the file was changed — the header enumerates all three changes), §4(c) (copyright
and attribution retained). `h200/vjeux_cmp/vjeux/{LICENSE,SHA256SUMS,ATTRIBUTION.md}` keep the upstream bytes.
One presentational point (nit N1): the header's "Not frozen" sentence is inside the checked bytes while
`rebase/NOTES.md` declares the file frozen — cosmetic, no correctness or licensing impact.

---

## Findings

**N1 — nit, documentation.** `cand_vj_hard.py:2` says "Not frozen" while `NOTES.md` freezes the file. Cosmetic.
Also the header describes K3 as "cooperative launch attribute when q.coop is already 1 and the launch is not a
cluster", which is accurate, but does not say that the launch-result check it adds covers the cluster/PDL path too
(shared `cl || pdl || coopl` block, `:4972`); PDL is unreachable (`OKC_PDL = 0`, `:5216`).

**N2 — nit, inherited pattern.** `cudaLaunchAttribute attr[3]` (`:4980`) is not zero-initialised, so only the
member used for each id is written and the rest of the `val` union is indeterminate. This is idiomatic CUDA (the
driver reads the member for the given id) and the base file already relies on it for
`clusterDim`/`programmaticStreamSerializationAllowed`; K3 copies the pattern exactly. No action needed.

**N3 — nit, reachability.** The checked launch result (`:5001-5006`) is on the shared `cl || pdl || coopl` path,
so it also converts a *cluster* or *PDL* launch error into `TORCH_CHECK`. With the shipped plans `cs == 0` on every
`_plan()` path (the cluster block at `:5279-5295` is unreachable) and PDL is off, so only a cooperative refusal can
fire — and per §4 that cannot happen for a grid that passes the same occupancy guard. `cudaLaunchKernelEx` may also
return a sticky error from an earlier asynchronous launch; the code clears it with `cudaGetLastError()` and raises,
so such a failure would be reported here with a launch-shaped message. Behaviour change is error-path only, and a
run that reaches it has already failed.

**N4 — nit, `coopl && pdl`.** If PDL were ever enabled, one launch would carry both
`cudaLaunchAttributeProgrammaticStreamSerialization` and `cudaLaunchAttributeCooperative` (`:4989-4998`). That
combination is not exercised anywhere in this repository, so it is untested rather than known-bad. Keep PDL off.

**N5 — nit, nearby shape.** `batch 2, ctx 120000, q_len 4` (and any other `q_len ∉ {1,8}`) goes to `_fallback`, a
per-request python loop of torch ops — correct but slow. Upstream behaviour, unchanged; expect the final review's
nearby rerun to show a large local time there.

**N6 — nit, post-failure state.** After a trap/abort, `ws_acc` and the parity counters stay dirty and the next
replay of that parity would finalize from stale partials (wrong output, no hang; see §5). Only reachable after a
run has already failed.

**N7 — nit, single-device assumption.** `major` (`:5107-5112`) and `g_np_coopl` (`:4875`, set at `:5127`) are
process-global statics fixed by the first device probed, and `_WS`/`_CL`/`_NUM_SMS` are keyed by device string
only. On one GPU (the judge) this is exact. On a multi-GPU process, the arch gate and the workspace choice would
follow device 0, and two graphs replayed concurrently on different streams would share counters. Both properties
are inherited from the base/upstream file.

## What I verified, positively

- The only scoring-code difference from upstream is the two hardening edits; Python AST, string-literal hashes and
  the file diff agree.
- The K2 fence exists exactly once in SASS, in the q_len 1 flat kernel, just ahead of
  `BAR.SYNC 2, 128`, and nowhere else; all 20 sm_90a instantiations keep the base file's register/barrier counts.
- The K2 site is the true WAR release point of the page-index ring (slot `x % PS` refilled exactly one iteration
  later, `PS = 4`, `PD = 3`, `PGCONT = 0`).
- K3 does not create `q.coop`; it only changes the launch API where `q.coop` already survived two occupancy
  guards, and it cannot be refused for a grid those guards accepted (occupancy and the driver limit agree to the
  block on CUDA 13.4).
- A cooperative kernel is capturable, instantiable and replay-correct in a CUDA graph (3/3 replays, all blocks).
- No `barrier.sync 0`, no K5, no `prepare()`, 22 `__syncthreads()` in both base and hard, no host sync, no
  harness/environment access, no output caching, no precision change.
- `python -m py_compile` clean; `nvcc` clean for `compute_90a/sm_90a`.

Artifacts of this review (not part of the repo): `/tmp/opencode/{ast_diff2.py,extract_cu.py,probe_k2k3.cu,
probe_coop_graph.cu,hard.sass,base.sass,hard_build.log,base_build.log}`.
