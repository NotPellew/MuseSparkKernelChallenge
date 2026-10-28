# Independent correctness review #2 — `problems/decode_layer/rebase/cand_vj_np1_frozen.py`

**Reviewer:** DeepSeek V4.1 Flash (independent pre-submit reviewer #2)
**Date:** 2026-10-28
**Target:** `problems/decode_layer/rebase/cand_vj_np1_frozen.py`
md5 `eb7250df366ed351cb548c64618dfbe0`, sha256 `080eb104373e89783f88f3b34e2bb4114174bd08fdf8d031cd8d2db2ecbdc942`, 14,289 lines
**Upstream:** `h200/vjeux_cmp/vjeux/muse_decode_layer.py` (v157e, team vjeux)
md5 `fc15652a296e58b59479629cc799cd48`, sha256 `154943490e311b707029894968813e5372434dcbfa65ede868b26449d748a77f`, Apache-2.0
**Base:** `problems/decode_layer/rebase/cand_vj_base.py` md5 `4ecfc001c886769d18a650d69516d71a`, sha256 `c8c98e7016f613fe176d9d6f7c09b418f694d20899d416fc8598f119a64e8d90`

**Scope:** independent correctness / anti-gaming review of the h1 hardening rebase. Read-only in the
repository; no `okc` call was made. Runtime evidence is the judge run `bdc0c72164684603` and the H200
records cited below; the local GPU is sm_120 and cannot execute sm_90a cubins, so every local check is
compile- or source-level.

---

## Verdict: **CLEAN WITH NITS**

No blocker. The rebase is byte-reproducible from upstream, changes no numeric constant and no arithmetic,
every added synchronization waits on the same participant set it did before, and every new fallback path
I could force is correctness-safe (it disables or swaps a component, never produces a different result
silently). The five nits below are documentation, coverage and prepare-time-margin issues, not defects
in the computed layer.

| # | Severity | Area | Finding |
|---|---|---|---|
| N1 | NIT | prepare margin | Worst case can approach ~290 s: a build join can block until 190 s, `_bfp_prepare` (admitted until 200 s) and `_marlin_bank` (admitted until 225 s, and always when the MoE builds are off) have no interior deadline, and `_np_warm`/`_np_attn_selftest` are unbounded. Judge measured 94.8 s vs the 300 s limit. |
| N2 | NIT | fallback corner | `ma_ok=False` **and** `bank=None` ends the expert chain at `"agent"` (pre-existing upstream), so the intended explicit error at 14242–14243 is bypassed: a late build is retried via `load_inline` inside graph capture, and a failed build re-raises there. Unreachable on the judge image (sgl_kernel present). |
| N3 | NIT | warm-up coverage | `_np_warm` exercises `dense` (`gate=None`) only; the `dense_ng` branch used by the FA3 fallback is never warmed. |
| N4 | NIT | untested modes | Attention/MoE coop modes 2 and 0 and the non-PRMT `MAIN_FALLBACK` MoE build are compile-checked but never executed by any record (the judge run chose mode 1 everywhere). |
| N5 | NIT | stale comment | File:14119–14121 says "FA3 keeps every q_len 8 shape" while `agent_attn` has no `L` gate; comment is upstream, code unchanged, misleading only. |
| — | INFO | validation gap | No repeated-replay soak of the frozen file exists; `local_check.graph_check` replays once (`local_check.py:114–132`). See §5. |

---

## 1. Method and reproducibility

Three independent passes over upstream → frozen, not trusting `NOTES.md`'s hunk table:

1. **Byte identity of the base.** `cand_vj_base.py` body (line 2 onward) is byte-identical to upstream
   (`diff` clean); upstream sha256 matches `h200/vjeux_cmp/vjeux/SHA256SUMS`.
2. **Regeneration.** `rebase/make_h1.py` run in a clean directory (`/tmp/opencode/rev2/regen`)
   reproduces all four generations exactly:

   | generation | md5 | matches in-repo file |
   |---|---|---|
   | base | `4ecfc001c886769d18a650d69516d71a` | yes |
   | h1a | `55157377332d19699312f983e7857799` | yes |
   | h1b | `35d6e678477ced0bcbaa651b7984edb6` | yes |
   | frozen | `eb7250df366ed351cb548c64618dfbe0` | yes |

3. **AST diff** (`/tmp/opencode/rev2/astdiff.py`): 238 of 252 top-level items are identical. Changed
   items are exactly the four embedded source strings (`ATT7_CUDA_SRC`, `MOE_CPP_SRC`, `MOE_CUDA_SRC`,
   `bfp_SK2_SRC`) plus `_after_attention`, `_att7`, `_launch7`, `_ma_ext`, `_moe_build`, `bfp__get_ext`,
   `bfp__SK2_DELAY`, `dense`, `kernel_fn`, `prepare`. New items are the `NP_*` tables, `_np_attn_selftest`,
   `_np_moe_build_of`, `_np_moe_check`, `_np_moe_sweep`, `_np_pr_check`, `_np_warm`.
4. **Line hunks** (`hunks.py`): 47 hunks, each added line tagged `NotPellew h1`/`h1b` or structural;
   identical count to `NOTES.md`.
5. **Numeric-literal multiset per definition**: no upstream literal is removed or changed; all additions
   are deadlines (`170/190/200/225/235`), mode numbers, and `<<17`/`&3`. No math, precision, format or
   reduction change.
6. **Compile check for sm_90a** with the judge's own nvcc (13.4) via `rebase/compile_sm90.py`
   (`OKC_NOLOCK=1`, `TORCH_EXTENSIONS_DIR=/tmp/opencode/rev2/ext`): all six builds of the frozen file
   compiled, plus the forced non-PRMT fallback build and the base file for comparison.

Only the four embedded source strings and the ten Python definitions listed above (nine functions plus the
`bfp__SK2_DELAY` pin) carry logic changes; the header is new (Apache-2.0 text + attribution, lines 1–212).
Nothing else moved.

---

## 2. Change inventory (47 hunks, grouped)

Line numbers are the frozen file. `K*`/`B*`/`P*` are the lead tags used in `NOTES.md`.

| Group | Where (frozen) | What changed |
|---|---|---|
| header | 1–212 | Apache-2.0 license text (byte-identical to upstream `LICENSE` after stripping `# `), attribution, change notice (§4(b)); body starts at 213 |
| K1 | 5618 | `WS_JOIN`: `bar.sync 2, NTL` → `barrier.sync 2, NTL` (non-aligned barrier; barrier 2 is reached from two PCs — compute warps and helper warp) |
| K2 MoE | 6366, 6668, 7266, 7471, 7479, 8150; macro 5625–5627 | consumer-side `fence.proxy.async.shared::cta` before the release (CTA barrier or `__syncwarp`) that lets a bulk refill reuse the slot; WGS lane-0 release restructured to fence → `__syncwarp()` → lane-0 arrive (7937–7940) |
| K2 sk2 | 10396, 10477, 10514, 10548 | four more WAR fences in the bf16_proj sk2 ring (the `__syncwarp` release already existed upstream) |
| K2 attn | 2190 | fence between the producer's page-index reads and `bar.sync 2, NP` before the slot's bulk refill |
| K3 attn | 4919–4922, 5017–5053, 5174, 13842, 13863, 13924–13937 | `g_np_coopl` (tma bits 17–18), cooperative attribute in the launch-attribute array, checked `cudaLaunchKernelEx`, mode sweep in prepare |
| K3 MoE | 8806–8811, 8872–8895, 8932, 8962, 8990, 8993, 9010, 13941–13973 | `okc_set_coop`, cooperative launch with checked result, `NP_MOE_COOP`, prepare-time per-build sweep |
| K4 | 5199, 8990, 11654 | extension names `np1_…` (no collision with any cached upstream `.so`) |
| B1 | 286–302, 13724–13725, 13767, 14056–14069 | frozen picks instead of the tuner; `_np_warm` |
| B2 | 14126–14128, 14222 | bucket fallback for `qkv`; `bfp` capped at `BFP_MAX_T=32` |
| B3 | 304–308, 13694–13710, 13724–13725, 13731 | join deadlines, per-component disable, bank deadline |
| B4 | 14026–14027, 13986–14024 | MoE build vs Marlin self-check, `np_moe_bad` |
| B5 | 14027–14053 | fused pooler/router self-check, demote `bfpf` |
| B6 | 9228 | `bfp__SK2_DELAY = 0` pins the debug env knob off |
| P1 | 13678–13778, 13924–13973 | sweeps before any capture; attention coop mode selection |

---

## 3. Correctness analysis of the risky changes

### 3.1 K1 — non-aligned `barrier.sync 2, NTL`

Barrier 2 is entered from two program points: `ws_helper` (helper warp) and the compute-warp release
sites. With the aligned `bar.sync`, that is a PTX contract violation (all named threads must arrive at
the same instruction). `barrier.sync` is the non-aligned form; the participant set is unchanged
(`NTL` = full CTA, `NT`+32 for WS, `NT`+64 for WGS, always a multiple of 32), the hardware instruction is
the same `BAR`, and no control flow around `WS_JOIN` changed. No new deadlock: every `WS_JOIN` site is
reached by all `NTL` threads (loop/compile-time conditions only). ptxas reports the same register/barrier
count as upstream for the main build (§4).

### 3.2 K2 — WAR proxy fences (11 sites)

Each site was checked in source order: **last generic read of the slot → `NP_WAR_FENCE()` →
CTA/warp rendezvous → bulk refill (or empty arrive)**. The fence is executed by every reading thread,
not only by the releaser, which is the CUTLASS `fence_view_async_shared` pattern for a generic-read →
async-write WAR edge.

* MoE 6366 / 6668 / 7266: fence before `CTA_SYNC()` (all `NT` compute threads), then the leader issues
  the `cp.async.bulk` refill. 7471: same before `CTA_SYNC()` then thread 0 refills the released slot.
  7479: fence → `__syncwarp()` → lane 0 arrives; the producer's empty wait counts all `NW*32` readers.
  8150: the WGS code/scale release, rewritten from an early lane-0 arrive to fence → `__syncwarp()` →
  lane-0 arrive (7937–7940); the `lg==3` branch is warp-uniform, so the new `__syncwarp()` cannot diverge.
* sk2 10396 / 10477 / 10514 / 10548: each is before the existing `__syncwarp()` + empty arrive; sk2 is
  sm_90-only at build time (`bfp__sk2_src` returns stubs otherwise), so the raw `fence.proxy.async` is
  never compiled for a pre-sm_90 arch.
* attn 2190: producer-side; `bar.sync 2, NP` already existed, the fence is inserted immediately before it,
  and the refill follows on the next loop iteration.

`NP_WAR_FENCE` is a no-op below sm_90 (5627), where bulk copies are not used on these rings
(`p.tma` requires major ≥ 9). The fence does not change data or ordering of anything except the
read-before-refill edge. The main build's register/spill numbers are identical to upstream (§4), so the
fences did not push the kernel over a resource cliff. These fences are contract-level hardening: the SASS
analysis in `dev/research/ASTRA_lds_tma_war_2026-10-27.md` found no *observed* overtaking schedule in the
comparable ring, and the only H200 replay evidence in the tree (upstream's standalone MoE, §5) shows
drift of ~1e-5 consistent with reduction order, so I treat them as insurance, not as a fix for a
demonstrated output corruption.

### 3.3 K3 — cooperative launches

The central invariant holds by construction: **the cooperative attribute is set exactly when the launched
kernel actually spins on the grid barrier.**

* Attention: `coopl = g_np_coopl && q.coop && !cl` (5017) is computed *after* both host residency guards:
  the per-instance occupancy guard (`grid > occ_k*nsm → q.coop = 0`, `kern = plain`, 4997–5012) and the
  `OKC_COOPGUARD=1` per-instance occupancy query (4959–4967). `p.coop` in the kernel comes from `q.coop`,
  and every grid-barrier site (`flat_finalize` and its callers, 4223/4709/4906/4912) is gated on `p.coop`. So plain launches
  keep the upstream residency invariant, and cooperative launches make the driver enforce it.
* A refused cooperative launch returns an error from `cudaLaunchKernelEx`; the code clears it with
  `cudaGetLastError()` and raises `TORCH_CHECK` (5048–5053), which `kernel_fn`'s `try/except RuntimeError`
  converts into the FA3 path. Nothing is half-captured: only the idempotent qkv projection runs before
  `_launch7`.
* MoE: grid is always `nsm`, `__launch_bounds__(NTL,1)`, and `okc_smem_bytes()` is constant per build;
  the static launch count from `cuobjdump -res-usage` is 96 for the WGS build (576 threads, identical to
  base) and 149–153 for the small builds, i.e. occupancy ≥ 1 per SM for every build, so a cooperative launch of
  `nsm` blocks is always accepted. The checked launch covers both `moe_fused<true/false>` (8872–8895).
  The PDL attribute is only added in mode 1 (`g_okc_coop == 1`), so mode 2 is a pure cooperative launch.
* Mode selection happens before capture (`_np_moe_sweep` 13941–13973, `_np_attn_selftest` 13924–13937);
  the sweep ends with `okc_set_pdl(0)` and `kernel_fn`/`_after_attention` set PDL per call (13960, 14008,
  14263). The selected mode is per extension and is valid for all M because smem/occupancy do not depend
  on M.
* Cooperative launches inside CUDA-graph capture work on this driver: the judge run captured and replayed
  the timed call with mode 1 selected for attention and every MoE build, and passed 13/13.

Mode 0 is the upstream status quo (plain launch + grid barrier, residency guaranteed by the guards). The
only theoretical hazard is a *flat* grid that exceeds residency: the per-instance guard does not cover
`p.flat`, and mode 0 would hang instead of raising. Flat grids are `n_splits × pairs ≤ 132 × 1` at the
supported shapes (`_attn_cfg`), so this is not reachable on the scored/nearby shapes; and the base file
had the same launch mode unconditionally. Not a regression.

### 3.4 Fallbacks B3/B4/B5

* A late or failed build (`_att7`, `_moe`, `_moe_tiny`, `_moe_tiny2`, `_moe_mid`) disables its component
  instead of failing prepare (13694–13710). Late attention → `att_ok=False` → FA3; any MoE build off →
  `ma_ok=False` → Marlin for all T (13724–13725). This is monotone-safe.
* `_np_moe_check` runs *after* the sweep and the picks, compares each build against Marlin with a 2e-2
  relative-L2 tolerance over T = 1…512 (including 385), maps T to the build actually used by
  `_np_moe_build_of`, and disables a build in `np_moe_bad` (13986–14024, 14238–14239). Judge worst was
  7.51e-3, so no valid build was disabled.
* `_np_pr_check` covers every bucket boundary and its neighbours (m = 1,2,3,4,5,8,9,12,16,17,24,32) and
  demotes `bfpf` for the failing bucket only (14027–14053); judge worst 1.68e-3 < 1e-2.
* The `disabled` set is keyed with the same `bfp__route_key` the self-check demotes, and the frozen
  `choice` filter uses it (13755–13757), so a failed self-check actually takes effect at runtime.
* `_bfp_gemm` is only reached with m ≤ 32 (`BFP_MAX_T`, asserted in `bfp_fused_pooler_router`), and the
  tuned picks never route m > 32 through it.

### 3.5 Frozen picks (B1/B2/B6) and nearby shapes

`NP_MM_PICK` covers every tuned T (1…256) with the exact pass-1 values plus `PIN_PICK`; `NP_MOE_PICK`,
`NP_GLUEV2`, `NP_MARLIN_CFG` cover the same set. For untuned T, `_after_attention`/`kernel_fn` fall back
to `_bucket(T)` (≤ 256) and `_moe(M)` re-buckets, so every T has a defined path (verified at 384/385/512
in `_np_moe_check`). `bfp` is capped at 32 in both the qkv path and the pooler/router path (14126–14128,
14222), matching `NP_BFP_CHOICE`. `bfp__SK2_DELAY` is pinned to 0 (9228), so the upstream debug env var
cannot change behaviour and the extension name carries no dynamic suffix.

### 3.6 State, rules, precision, licence

* `kernel_fn` (14115–14186) and `_after_attention` contain no `.item()`, no `torch.cuda.synchronize()`,
  no `os.environ` write and no global write; all such calls are in prepare-side helpers.
* `NP_ATT_COOPL` is written only by `_np_attn_selftest` in prepare; `g_okc_coop`/`g_okc_pdl` are set per
  build/per call, never read from a previous call's data.
* No precision change: the kernel math is untouched; the picks select existing upstream kernels whose
  numerics are the ones the judge's 13/13 and the prepare self-checks validate. Weights are not requantized.
* No harness interaction: no reference to `reference.py`, no output caching, no timing/harness touches, no
  `subprocess`/`ctypes`/import hooks beyond upstream's build-time env set (5198).
* Apache-2.0: license text byte-identical to upstream `LICENSE` (sha256 `c71d239d…` of the stripped text),
  attribution and change notice in the header, no third-party text added.

---

## 4. Probe results

| Probe | Result |
|---|---|
| `make_h1.py` regeneration (clean dir) | all four md5s match the in-repo files |
| sm_90a compile, frozen, 6 builds | **COMPILE OK**, exit 0 |
| sm_90a compile, base, same 6 build names | **COMPILE OK**, exit 0 |
| sm_90a compile, forced `MAIN_FALLBACK` (no PRMT) | **COMPILE OK**; `moe_fused<true>` 255 regs, 8 B spill (expected, documented) |
| resource usage, main WGS build, frozen vs base | `moe_fused<1>/<0>`: 149 regs peak, 3 barriers, 0 spills in both; `cuobjdump` static REG **96 in both** (setmaxnreg peak vs launch-time count) |
| attention instantiations, frozen vs base | 20/20 present on both; **identical ptxas register counts for all 20**, static REG identical (e.g. `<1,true,0>` = 128 in both) |
| ptxas, sk2 instantiations | 10 of ~50 differ by ±4 regs, **0 spills everywhere** (fence scheduling only) |
| `setmaxnreg ignored` / compile warnings | none in any log |
| judge run `bdc0c72164684603` | 13/13, 2.0695× (`ci` 2.038–2.100), prepare 94.8 s; `att_ok True ma_ok True bfp True bank True moe_bad []` |
| judge prepare checks | pooler/router worst 1.68e-3 (< 1e-2); MoE vs Marlin worst 7.51e-3 (< 2e-2) |
| judge coop selection | attention mode 1; MoE mode 1 at M = 1,4,5,8,9,16,17,32,33,63,64,256,384 |

Artifacts: `/tmp/opencode/rev2/{compile_frozen.log,compile_fallback.log,compile_base.log,regen/}`.

---

## 5. Residual validation gap (recommendation, not a blocker)

The judge's graph check captures once and replays **once** (`problems/decode_layer/local_check.py:114–132`),
so "13/13" does not measure replay stability. The only repeated-replay evidence in the tree is the
upstream standalone MoE soak (`h200/results/dev_20261027/session3/jobs/0101,0102,0115`), which reports
bitwise replay drift at small M. The magnitude soak (0115) shows that drift is tiny — median relative L2 ~3e-5 at bs 8 and ~6e-6 at bs 16,
and every sampled mismatching replay passes `reference.check` (worst rel L2 ~2.7e-3) — i.e. it is
consistent with nondeterministic reduction order, not with the WAR race the fences close. It is also upstream's
`muse_moe_w4a16.py`, not this file.

Recommended before the final rerun review, on H200 (I could not run it: read-only review, and sm_90a
cubins do not execute on the local sm_120 GPU):

1. Run the team's own soak/replay harness against `cand_vj_np1_frozen.py` at bs 1/8/16 (the small-M
   builds) for a few thousand replays and compare with **tolerance**, not bitwise.
2. Force `NP_FALLBACK=1` (the non-PRMT main build) and run the nearby shapes once; it is compile-checked
   here but never executed in any record.
3. Force attention/MoE coop mode 2 and 0 (`NP_ATT_COOPL`, `okc_set_coop`) at bs 1/16/32 to exercise the
   retry paths the judge never selects.

None of these can change the verdict from CLEAN WITH NITS on the evidence available; they are the
measurements that would upgrade "compile-checked" to "runtime-verified" for the fallback modes.

---

## 6. Bottom line

The frozen file is a faithful, reproducible hardening of upstream v157e: 47 tagged hunks, no numeric or
control-flow change to the math, no new divergence in any added sync, cooperative launches consistent
with the grids that spin, and every new fallback stays on a validated backend. Ship it; optionally close
N1 (add an interior deadline in `_bfp_prepare`/`_np_warm`) and N3 (warm the `dense_ng` branch) in the next
rebase, and run the H200 checks in §5 before the final leaderboard review.
