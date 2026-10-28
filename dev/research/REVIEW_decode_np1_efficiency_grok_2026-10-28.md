# Efficiency review: `cand_vj_np1_frozen.py` (md5 `eb7250df366ed351cb548c64618dfbe0`)

Reviewer: Grok 4.7, efficiency only. Read-only. No judge submit, no dev-box job. Evidence is the REVIEW GUIDE, `rebase/NOTES.md`, `rebase/HANDOFF.md`, the frozen source, judge profiles `76f9e776` and `bdc0c721`, and the H200 paired runs quoted there (jobs 0028, 0036, 0037, 0038, 0045, 0060). Those A/Bs are one process, median of alternated cold-L2 replays. They predate the 2026-10-28 A/B rule (`dev/kb/infra.md`): no A/A control, no `abstat.py` blocks. A number below is a measured median unless it is marked estimated.

Score weights used below are `ab_vj.py`'s: per load, `46 * sliding + 16 * full`; geomean over the six loads T = 1, 8, 16, 32, 128, 256 (decode batch 1/16/32 and verify batch 1/16/32, `q_len` 1 or 8). That is the same weighting as the 0.6% / 0.26% / +0.4% / +0.1% figures in NOTES.

File under review: vjeux v157e plus K1–K4, P1, B1–B6. K5 is not in the file. Math, dtypes, and frozen picks match the judge tuner (check `51158996`, pass 1 + `PIN_PICK`).

## Ranked proposals

Sorted by what to do next: expected geomean, then risk, then effort. "Real" means it should clear an `abstat.py` REAL WIN on the H200 (95% CI entirely below 1, and larger than the A/A band). Component probes are not that yet.

| rank | proposal | expected geomean | risk | effort | verdict |
|---|---|---|---|---|---|
| 1 | cuBLAS NN unpooler at T128 only. T256 in the same A/B, adopted only if that shape is a REAL WIN | **+0.08%** (T128, −1.3 µs on both verify-16 shapes). **+0.13%** if T256's −1.1 µs repeats | Low. Lossless BF16 permute, one extra ~64 MB tensor, same cuBLAS accumulator. Self-check against the TN product and fall back on mismatch. No new kernel, no sync change | Small. One prepare copy, one branch in `dense()` for `(T, "un")` at bucket 128 | **Do next.** Best win per unit of risk under the new rule. Do not ship on the component probe alone |
| 2 | Prepare: kill nvcc when the build join times out; admit bf16_proj from observed build time; one 290 s failsafe | **0** on the score. Stops a ~3× node from both falling back and still running past 300 s | Low. Forced-fallback already gates 47/47 (job 0068, 15.9 s) | Small | **Do with any prepare edit.** The 94.9 s judge time is fine; the timeout path is not |
| 3 | v18 custom qkv (and o, if the fp32 partial can stay) at T128/T256, as an optional component | **+0.18%** from qkv@128 alone (−3.0 µs, bf16→bf16, dtype-compatible). NOTES' **+0.4%** if o and the T256 kernels survive in-chain | High. 7,193-line MIT module, TMA kernels with no fence/coop/sanitizer audit, +66 s prepare. Mandatory v18 cuts slow-node margin from ~3.2× to ~1.9×. o/un in v18 return bf16; this layer's `dense()` keeps an fp32 partial for the boundary | Large. Audit first, then one in-layer paired A/B, admission `remaining-to-290 > est * 1.35` | **Next round, not this freeze.** Largest measured opportunity. The old 0.97 bar is why it was rejected; the new rule says measure it in the layer and keep it if it is real |
| 4 | One H200 A/B: frozen vs the same file with K1 reverted (fences and coop kept). No code change unless SASS of the unit loop changed | **~0 expected.** Direct `WS_JOIN` is a handful of phase barriers, not the K-loop. Ceiling if ptxas pessimized the loop: the unablated residual, **≤ ~0.3%**, and that residual is not stable across jobs | None for the measurement. Reverting K1 is not safe: aligned `bar.sync 2` is the 11,136-error synccheck failure (jobs 0003/0004) | Small measurement | **One dev-box slot, then stop** unless the cubin diff shows an inner-loop change |
| 5 | Issue each K2 fence only when that slot will be refilled (same predicate as the `ws_issue` / `ring_issue` / `st + NSTAGE < nst` test) | **+0.03–0.06%**, likely under the A/A band | Low if the predicate is copied from the refill. The steady-state fence stays | Small, many sites | **Not its own slot.** Fold in if those lines are already open |
| 6 | PDL on the Triton glue only (boundary, route) at T>32, still off for MoE and attention | **≤ +0.1%**, and it can lose. vjeux measured all-on PDL as about −1% at T256 (`PDL_MAX_T = 32`) | Medium | One flag split plus an A/B | Only with a free slot |

Do not do: delete steady-state K2 fences, drop the cooperative attribute, unfreeze the picks, or remove the scratch guards. The first gives back a spec requirement for ~0.26%. The other three are already free or are not in the base-vs-frozen delta.

## 1. What the 0.6% at T1/T8 actually is

Job 0060, 80 rounds, base vs this file: geomean **1.0061**. Per load: T1 **+1.4 / +1.6%**, T8 **+1.1 / +1.2%**, T16 **+0.5 / +0.7%**, T32–T256 **−0.1 … +0.2%**. A 1.5% hit on an ~80 µs T1 shape is about **1.2 µs**. The 0.6% geomean is that small-T loss diluted by three flat large loads. It is not a 0.6% tax on every shape.

Example that matches 1.006: load ratios 1.015, 1.012, 1.006, 1.000, 1.000, 1.000.

The factor A/Bs, each a different binary, do not add to 1.5% at T1:

| job | what changed | geomean B/A | where it shows |
|---|---|---|---|
| 0036 | h1b vs h1b with every K2 fence compiled out | **0.9974** (fences cost **0.26%**) | T8 **0.5–0.8%**. Every other load inside **±0.6%** |
| 0037 | cooperative attribute off | **1.0008** | every load **±0.9%**, both signs |
| 0038 | live tuner instead of frozen picks | **1.0004** | every load **±0.9%** |
| 0028 | base vs h1b (this set still had K5) | **1.0043** | T8 **+1.5%**, T1 **+0.5–0.8%** |
| 0060 | base vs frozen (no K5) | **1.0061** | T1 **+1.4–1.6%**, T8 **+1.1–1.2%** |

0028 and 0060 disagree on whether T1 or T8 is the worse load, by ~0.8 percentage points. K5 cannot move T1 by that much (attention is ~6% of decode-1). **The T1-vs-T8 split is run noise. The stable fact is: T≤16 pays about 1%, T≥32 pays nothing, geomean 0.4–0.6%.**

Judge checks cannot see this. The four samples of these paths are 2.0784 / 2.0750 / 2.0866 / 2.0695, mean **2.077**. h1a, which already has the fences and the cooperative launches, is the fastest of the four (2.0866). Cross-node, believe ≥1%.

### Fences (the only factor with a central effect): ~0.26% geomean, and they are the required ones

K2 inserts `fence.proxy.async.shared::cta` on the consumer, after the generic read of a TMA/bulk stage and before the release that lets that stage be refilled. `ld.shared` and `ldmatrix` are generic-proxy. A CTA barrier does not order them against the async proxy. The steady-state fence is the PTX WAR, not a belt-and-suspenders copy. T≥32 being flat (±0.2% in the 80-round run) is the pipeline hiding it. T1/T8 are where the stage is short enough that the fence on the empty-arrive is exposed.

What actually runs at T1 (M≤4, tiny) and T8 (M≤8, tiny2):

- **MoE.** Both builds are `OKC_WS=1`, `OKC_WSB=1`, `OKC_FAST1=2`, not WGS. The hot fence is the WSB one at line 7471, once per K-unit, then `bar.sync 1` (compute threads only), then thread 0 refills only if `q + OKC_NS < N` (`OKC_NS` is 4). The non-WS skinny fences (lines 6366, 6668) sit in `skinny_ring` under `SKDYN`; FAST1 does not take that loop. The fat-ring fence (line 7266) runs only for fat experts; at M=1 the jobs are skinny. The WGS fence (line 8150, once per stage on `lg == 3`) runs at T≥32, which did not slow down.
- **sk2, four launches, ~44% of the decode-1 profile.** All four fence once per K-stage. The 18 µs kernel is `<MT=1, TOKR=8, NT=4, NWR=1, WSK=8, UPW=1, NSTAGE=6, COMP>`: `UPW==1`, so the fence at line 10477 is between the last `ld.shared`/`ldmatrix` and the empty-arrive, and the MMA is after the arrive (early release, which is what hides the producer at larger m). qkv is K=8192, stage K = 512, so ~16 stages. The other three are `UPW` 1 or 2, `NSTAGE` 4 or 6, same once-per-stage fence (lines 10477 or 10514) plus the escape-warp fence (line 10396) on the warp that actually read x. Fused pooler/router adds line 10548.
- **Attention page-index fence (line 2190) is T1-only.** `OKC_TMAPG` is on and `OKC_TMAPG8` is 0, so it is compiled for `q_len` 1 and not for verify's `q_len` 8. Attention is 6% (sliding) to 13% (full) of decode-1. Job 0036 did not resolve a T1 fence effect outside ±0.6%, so this site is not the 1.5%.

So the fence bill is the WS unit loop plus four short sk2 pipelines. It is not a fence on a path that does not read TMA smem. The WGS x-stage is already unfenced (wgmma-only). Removing the steady-state fence reopens the bug class this round exists to close. Job 0036 is the measurement of that choice: **0.26% geomean, about half of T8's loss, and not a clean 1.5% at T1.**

Safe subset: skip the fence when the refill predicate is false (last `OKC_NS` MoE units, last `NSTAGE` sk2 stages, last `PS` page-index tiles). That is a few stages out of ~16 on qkv and 4 out of a long MoE K, on top of a 0.26% tax. **+0.03–0.06% geomean.** It will not clear an A/A band by itself. Predicate must be the refill predicate, not a weaker one. Sites: MoE 6366, 6668, 7266, 7471, 7479; WGS 8150; sk2 10396, 10477, 10514, 10548; attention 2190.

### Cooperative launch: not the T1 cost

Mode 1 (cooperative + PDL) was accepted for every MoE build × instance and for the attention grid-barrier grids, on the judge and the dev box. `cudaLaunchKernelEx` is captured into the graph; the failure check runs only when the launch returns an error. Replay does not re-enter that host path. Job 0037 is **1.0008**. A T1-only coop hit large enough to explain +1.5% would have shown up inside a ±0.9% band only by sitting on the edge, and both T1 shapes (sliding and full) lose together while sliding's attention grid is often non-coop (`n_splits < 64` forces `q.coop = 0`). Keep mode 1.

### Frozen picks: not the T1 cost

Job 0038 is **1.0004**. At T1 and T8 the frozen table is sk2 / fused pooler-router on every dense op, which is what the tuner picked and what `PIN_PICK` already forced for `(1, "un")` and `(8, "un")` / `(8, "o")`. Pass 2 disagreed only at T≥64, by ≤1 µs, on `(64, un)`, `(128, un)`, `(256, qkv)`, `(256, pr)`. `PIN_PICK` overrides qkv. At T>32 a stored `"bfp"` pick falls through to cuBLAS in `dense()` (line 12676). That is intentional. Nothing scored is a near-tie we froze the slow way.

### Guards and prepare: not in the replay

`_guarded` (256 KB sentinel tail, view of the original bytes, alignment unchanged) is in `cand_vj_base.py` as well. Both sides of job 0060 have it. The check runs in prepare, not in the captured graph. The 256 MB cold-L2 flush runs before every replay, so a larger prepare allocation does not change the timed working set.

Prepare does not enter `ab_vj.py`'s replay timer. The frozen file's prepare (94.9 s) vs base (99.7 s) is the tuner being skipped, not a device-side change.

### What the residual ~0.3% is

0.61% − 0.26% fences − ~0 coop − ~0 picks ≈ **0.35% geomean unablated**. Candidates, in order:

1. **Between-job noise.** 0028 was 0.43% with the opposite T1/T8 shape. Per-load bands in the factor jobs are ±0.6 to ±0.9%. A 0.3% geomean is one load at ~1% or six loads at 0.3%, and the factor jobs were not powered for that.
2. **K1, unmeasured.** `barrier.sync 2, NTL` replaces `bar.sync.aligned` at six phase joins (lines 7544, 7617, 7865, 7900, 8558, 8585, 8604 — helper and compute, not the unit loop). Tiny / tiny2 / mid are the WS builds; T32+ is WGS and does not use `WS_JOIN`. That matches "cost at T≤16, none at T≥32". Local sm_90a ptxas already showed identical registers and spills on those MoE builds, so occupancy did not drop. Six phase barriers cannot themselves cost 1 µs. The open question is whether ptxas stopped unrolling or scheduling the unit loop. That is a cubin diff, not a reason to put the aligned barrier back (synccheck 11,136 errors, then the tool aborts the launch).
3. **sk2 register delta, −3 … +5, no spills.** `__launch_bounds__(..., 1)` already asks for one block per SM. A few registers do not change occupancy. Any scheduling hit from the fence's memory clobber is the fence cost job 0036 already measured.

No second mechanism in the source accounts for a clean extra 1% at T1. Treat the recoverable safe part of the hardening cost as **the tail-skip, ≤0.06%**, and the rest as the cost of a spec-clean fence on a short pipeline plus an unisolated K1/noise term. Shipping this file is **0.6% behind its own unhardened base on the dev box**, and inside the judge noise of vjeux's 2.0860 (four-sample mean 2.077 vs 2.086).

## 2. The two rejected wins, under "any real win counts"

### v18 qkv / o at T128 and T256 — worth a later round, not this file

Component evidence (jobs 0029 / 0035), cold-L2, isolated, not in the layer:

- qkv@128: 19.2 → 16.2 µs (ratio 0.82). Both sides bf16 out. This is the `torch.mm` at T>32 in `kernel_fn`. Drop-in for dtype.
- o @128/256: ratios 0.88–0.92 in the v18 probe; the absolute probe quoted −0.6 / −0.4 µs on the two custom kernels. `dense()` today stores an **fp32** partial. v18 returns bf16. Those µs are not a drop-in until the boundary is checked on bf16 or v18 grows an fp32 store (which gives some of the µs back).
- NOTES' rollup: **4–5 µs per verify-16/32 shape, ≈ +0.4% geomean.** Checked against the frozen scored times: −4.9 µs on verify-16 (255.61 / 342.90) is a 0.982 load ratio; −4 µs on verify-32 (334.28 / 499.37) is 0.989; geomean over six loads is **+0.47%**. qkv@128 alone (−3.0 µs on both verify-16 shapes) is **+0.18%**.

PDL is off at these T (`PDL_MAX_T = 32`), and the GEMMs are on the serial chain, so an isolated 3 µs should mostly survive in-layer. That still needs one paired layer A/B plus A/A. A 4 µs move on a ~300 µs shape is large enough that a real one will clear the band.

Cost and risk:

- 7,193 lines, MIT, NathenFernandes `muse-bf16-proj` @ `86aff75`. Attribution is required. No NVIDIA text.
- **+66 s prepare** on the judge (NOTES). 94.9 + 66 = **161 s**, still under 300 on this node. A node that is 1.9× slower on nvcc lands on 300 if v18 is mandatory. This file without v18 tolerates about **3.2×** (300/94.9). v18 has to be optional: start it only when time left to a 290 s failsafe exceeds `est * 1.35`, and the fallback is today's cuBLAS.
- The kernels are TMA. This round's whole point is that vjeux's TMA rings were missing the consumer fence and the cooperative attribute. Embedding v18 without that audit repeats the bug. Synccheck, memcheck, and a soak are the bar, same as K2/K3.
- Top-50 at ~2.10× is **+1.5%** from 2.0695. v18's +0.4% is a quarter of that gap, not the gap.

**Verdict:** real enough to schedule, too risky and too much prepare to fold into this freeze. First slice, if a lane picks it up: qkv@128 only (+0.18%, dtype-clean), behind the admission check, after the fence audit. Add o only if an fp32-partial variant still wins.

### Transposed-weight unpooler — worth it at T128, measure T256, do not touch the others

Job 0045, `nn_probe.py`, 50 alternated cold-L2 replays, NN/TN:

| m | qkv | o | unpooler | fused pooler+router |
|---|---|---|---|---|
| 128 | 1.002 | 1.000 | **0.939** | 1.029 (slower) |
| 256 | 1.051 (slower) | 0.997 | 0.990 | 1.122 (slower) |

The v18 pooler NN win (27.6 → 22.6 µs at m128) does **not** survive vjeux's fused pooler+router-hi/lo call. qkv and o at scored sizes do not win. m200 qkv at 0.702 is an unscored bad TN tile. Ignore it.

Unpooler@128 is −1.3 µs inside a call that the frozen profile shows as `nvjet` TN split-K plus a 3.1 µs `splitKreduce` (the probe timed the whole `torch.mm`, so the 0.939 already includes whatever kernel NN picks). On the frozen scored shapes (verify-16 255.61 / 342.90) that is a **0.9953** load ratio, **+0.078% geomean**. Unpooler@256 at 0.990 is −1.1 µs, **+0.05% more** if it repeats, and 1% on a single GEMM is close to noise. Adopt T128. Let the layer A/B decide T256.

Why this clears the new rule and failed the old one: the old bar was a paired ratio ≤ 0.97 on the component or the layer. +0.08% on the layer never could. The new bar is any REAL WIN with no REAL LOSS. Implementation:

- In prepare, `st["unpool_nn"] = st["unpool"].t().contiguous()` (full unpooler, `[8192, 4096]` bf16 ≈ 64 MB; NOTES' "67 MB" is this copy). T≤8 keeps `unpool_slice` on sk2. T=32 stays sk2. Only T>32 cuBLAS unpooler changes.
- Call `torch.mm(x, st["unpool_nn"], out_dtype=torch.float32)` instead of `torch.mm(x, w.t(), out_dtype=torch.float32)` when the bucket is 128 (and 256 only after the A/B).
- Prepare self-check: rel L2 against the TN result, same shape as B5. Mismatch keeps TN.
- Do not transpose pooler, router, qkv, or o.

Risk: cuBLAS accumulation order can differ. The self-check covers that. No third-party code, no extra compile, prepare cost is one transpose. **This is the patch to land.**

## 3. Other cheap speed

**Kernel count.** Decode T≤32 is 9 launches: qkv sk2, attention, o sk2, `_boundary1`, fused pooler+router sk2, `_route_split`, `moe_fused<false>`, unpooler sk2, `_boundary2`. Verify-16/32 is 9–10: `moe_fused<true>`, four nvjet (one of them split-K), sometimes `splitKreduce`, attention, two boundaries, `_route`. The profile orders by time, not launch order. The chain order is data dependence. It does not reorder.

**PDL is already on where it wins.** `_pdl(T)` is `T <= 32` for Triton glue, sk2 (`BFP_PDL_N = 2`), attention (`_decode_attention7`), and MoE (`okc_set_pdl`). vjeux measured about +2% at decode-1 and about −1% at T256 from turning the whole chain on. The frozen profile shows no overlap line at decode-1 (overlap under the profiler's report, or none) and **1–2 µs** of overlap at T8–T32 (`GPU busy` vs the sum). That is the PDL prologue, already collected. A split that leaves PDL on for the ~5 µs glue kernels at T256 and off for MoE/attention is rank 6, and it can lose.

**Fusing a boundary does not return its 5 µs.** `_boundary1` / `_boundary2` are ~4.5–5 µs of GPU time at T1, ~15% of the shape, but that is device work, not a host gap. Inside a graph the launch gap on this chain is the 1–2 µs of overlap already visible, and on our previous layer the largest median gap was 0.74 µs (`D-FZ`). Moving the boundary math into the GEMM epilogue saves a round trip of a 16 KB activation plus that gap, on the order of **1 µs at T1 (~0.2% geomean)**, in exchange for a new kernel. `fuse_boundary`, the megakernel, and the pooler-PDL experiments already lost. Not cheap, not safe relative to the gain.

**Close picks.** Frozen vs the live tuner is 1.0004. The ≤1 µs pass-2 flips are at T≥64 and land on cuBLAS either way. No scored shape is sitting on a pick the tuner almost changed.

**splitKreduce (3.1 µs at verify-16)** is inside the unpooler `torch.mm`. The NN patch is the way to change that kernel. Forcing a non-split algo on qkv or o, which did not win as NN, is an unmeasured cuBLAS heuristic swap. Skip.

## 4. Prepare at 94.9 s

Judge log `bdc0c721`, seconds from prepare start:

| t (s) | phase | duration |
|---|---|---|
| 56.3 | five nvcc threads joined (attention + 4 MoE) | 56.3 |
| 81.4 | `_ma_prepare` + bf16_proj nvcc/pack/selftest | 25.1 |
| 81.4 | MoE coop sweep, mode 1 for every M | ~0 |
| 88.9 | FA3 import + Marlin bank | 7.5 |
| 88.9 | fused pooler/router check, worst rel 1.7e-3 | ~0 |
| 92.7 | MoE vs Marlin, worst rel 7.5e-3, nothing disabled | 3.8 |
| 94.8 | warm-up | 2.1 |

Printed prepare 94.8 s; the judge recorded 94.9 s. Attention self-test (mode 1) is after that print. **Uninterruptible compile is 56.3 + 25.1 = 81.4 s**, and the second starts only after the first join. Headroom to 300 s on this node is **205 s, a factor of 3.16**. The dev-box cold prepare of the unhardened file was ~3.3× the judge (331 s vs 99.7 s). Scaled naively, 94.9 × 3.3 = **313 s**. The deadlines are what keep a slow node legal, not the 95 s average.

The gates today (`NP_BUILD_S = 190`, `NP_BFP_S = 200`, `NP_BANK_S = 225`, `NP_CHECK_S = 170`, `NP_CHECK_END_S = 235`) are absolute timestamps, not "remaining until 290". On a healthy judge they never trip. The hole is the slow path:

- `Thread.join(timeout=NP_BUILD_S)` marks a live thread late and **does not kill nvcc**. The five workers are non-daemon. After the timeout, prepare continues while the compilers run.
- `_bfp_prepare` then starts if `t < 200`. On the path where builds were abandoned at 190 s, bf16_proj's own ~25 s compile still starts, on a machine that has already proved it is slow, and it runs **in parallel with the orphan nvcc**. That is the way a 3× node both falls back (good, job 0068) and still spends past 300 s (bad). CPU steal during the timed region is the same hole if prepare() returns while nvcc is alive.
- `_np_warm` has no deadline. It is 2 s here, ~7 s at 3×. Minor next to the compile.

A 3.4× node whose builds finish just under 190 s (so they are not abandoned) then runs bf16_proj at the same factor (~85 s) and lands near **285 s** with bank and checks skipped. That path is inside 300. The path that is not is the abandoned-join plus a second compile.

Concrete change, no score effect:

1. On a timed-out join, record the nvcc children and kill them (subprocess, or a parent death / process-group kill). Daemon threads alone leave nvcc running. Do not start `_bfp_prepare` while any of those compiles is still alive.
2. Admit bf16_proj from the build that just happened: if builds took `Tb` against a 56 s judge estimate, require `time-left-to-290 >= 25 * (Tb / 56) * 1.35`. The same multiplier for anything optional (bank, checks, a future v18).
3. One failsafe constant at **290 s**, matching the o11a / o12b rule. Skip warm-up past it. Do not raise it.

The degraded path is already correct (job 0068, every deadline 0, GATE ALL OK, FA3 + Marlin + cuBLAS/Triton). Robustness work is about wall clock and about not benchmarking while nvcc is still running, not about a new fallback.

## Bottom line

Keep the fences, the cooperative launches, the frozen picks, and the guards. They are either free or they are the 0.26% the spec costs on the short pipelines, and the rest of the 0.6% is not pinned to a safe edit. The next score change that is actually worth the risk is the T128 unpooler transpose (+0.08%, no new kernel), plus the prepare kill/admission fix so the 81 s compile cannot run away. v18 is the largest real-looking win (+0.2% dtype-clean, +0.4% if the rest holds) and it waits on a TMA audit and optional prepare. None of these, alone, closes the ~1.5% from 2.0695× to a 2.10× top-50.
