# Decode MoE gap lane

Owner: implementation sub-agent. Window opened 2026-10-28 15:24 UTC (five-hour usage window). Freeze base: full-fence `rebase/cand_vj_np2b.py` md5 `37a338910e963c3c0c5640f288f0051c`. Earlier measurement base: np2c md5 `ef265935566ed8d2a51754311754e448` (deltas only, never a freeze base). Opus owns decode; all work and handoff artifacts stay here. No submit/withdraw, git read-only, at most two decode `okc check` runs.

## Safety override — MEASURED H200 0393

`dev/research/FENCE_STRESS_2026-10-28.md` proves the shared-read/TMA-refill WAR hazard is real: 24/41 variants dirty, including read-only fences; full fences are clean across 3–9×10^11 words per cell. **np2c is unsafe and no np2c-derived file in this lane may be frozen.** np2c-based matched/screen/A-B results remain performance deltas only. Any adoptable candidate must be regenerated on np2b full fences, show `war 0` at every consumer release in the updated preflight, and pass gate + A/B against np2b. The currently running np2c-targeted 0427/0428 jobs are allowed to finish as deltas, not as freeze evidence.

## Evidence labels

- **MEASURED (local source/AST comparison, 2026-10-28):** np2c and standalone hard5 `MOE_CUDA_SRC` / `CUDA_SRC` have no WGS algorithmic difference. Their unified diff is macro placement plus comments only. WGS defines match exactly: `OKC_NW=16`, `OKC_FAST1=0`, `OKC_EPI4=0`, `OKC_WGS=1`; both add DQ7 and the weight-dependent PRMT suffix. T=32/128/256 therefore use the same WGS source and build.
- **MEASURED (local source):** np2c uses MID at T=16, WGS at T>=17. Decode MoE uses cooperative mode 1; PDL is on at T=32 and off at T=128/256. Standalone hard5 uses cooperative mode 1 with PDL off. Decode passes already-local ids (`0..31` / `-1`), `lo=0`, `nloc=32`, grid=`nsm`, matching the standalone convention.
- **MEASURED (local judge-compiler preflight reports):** np2c and hard5 WGS both have 96 registers, 23,568 instructions, and identical counts for MEMBAR (113), FENCE.VIEW.ASYNC (21), BAR (61), SYNCS.ARRIVE (66), HGMMA (512), LDS (602), LDG (269), and STG (405). This rules out a hidden WGS build/codegen difference.
- **MEASURED (local source provenance):** the published `8.6 us + bytes/4.08 TB/s` fit used hard3, not hard5. Hard5/np2c add read-only and global proxy-fence changes plus cooperative launch hardening. A hard3 isolated arm on identical inputs is therefore required before treating the fit as a decode-specific zero point.
- **MEASURED (local source):** the decode T=1..4 tiny build omits standalone hard5's `OKC_FINPF=1`; this is outside the T>=32 target and is not being changed in this lane.
- **MEASURED (local source audit of requested candidates):** WGS grid size, post-expert normalization/final combine, scratch and counter resets, and the entry PDL wait are the same code in np2c and hard5. Decode `xm` is a fresh contiguous BF16 tensor and `lids` is a fresh aligned contiguous int32 tensor, so there is no distinct page-layout path. Decode has no additional norm/combine inside the MoE node beyond the standalone kernel's own final pass. These candidates can only differ through input values/L2 state or launch attributes, not through a separate decode implementation.
- **CLAIMED (roofline reports, not yet reproduced by this lane):** decode MoE exceeds the standalone byte fit by about 9–25 us at T>=32. The standalone fit was only claimed for bs 1–128, not bs 256; matched-routing measurements are required before calling the excess decode-specific.
- **MEASURED (remote job status 2026-10-28 16:47 UTC):** the six old constant-candidate verdicts remain invalid because `vj_ab.py` dropped `AB_B_PATH`. Fixed-tool job 0392 was cancelled after 2h19m without a verdict; replacement 0409 is queued behind this lane. There are no new rerun verdicts to use. The fixed local `dev/tools/vj_ab.py` md5 is `6b35cb9b782eaa47ebb95681ee1d6aa9`.

## Experiment plan

1. Capture exact np2c `xm`, local ids, and weights at the MoE call for scored T=32/128/256 inputs; record expert counts, routes, and bucket spread.
2. In one H200 process compare: the MoE node inside the full decode graph; the same decode extension alone on those exact inputs; standalone hard5 on identical tensors; and hard3 on identical tensors/state to audit the fit's provenance. Use cold-L2 CUDA-graph replay and per-kernel timing. Toggle PDL/cooperative mode separately.
3. Separate routing distribution, launch configuration, producer/L2 placement, and scratch/reset effects. Only then change the kernel or dispatch.
4. Any fix: local preflight + localwarm before box, correctness gate, changing-input soak, compute sanitizers, and paired abstat A/B with >=6 blocks plus A/A.

## First matched result — MEASURED H200 0401

T=32 decode sliding, exact captured routing (49 local routes, 12 experts, bucket sizes 14/9/6/4/3/3/2/2/2/2/1/1), two cold-L2 profiles per arm:

| arm | MoE duration us | meaning |
|---|---:|---|
| full decode graph | 104.305 | node duration; 103.841 us incr after `_route_split` |
| decode extension isolated, PDL | 103.952 | exact input tensors |
| decode extension isolated, no PDL | 103.697 | exact input tensors |
| decode extension isolated, warmed activations | 103.888 | clones immediately before MoE |
| decode extension isolated, cooperative no-PDL mode 2 | 104.609 | exact input tensors |
| standalone hard5 isolated | 105.856 | same tensors; output bitwise equal to decode |

The full-versus-isolated delta is 0.35–0.61 us, not the CLAIMED ~10 us excess over the hard3 byte fit. PDL changes only 0.26 us and activation warming 0.19 us here. This is one shape/two profiles, so the full seven-profile run remains necessary. Raw: `results/smoke.json`, `results/exact_4.pt`. Decode and hard5 outputs are bitwise equal, validating the matched harness.

## Full matched run — MEASURED H200 0406

Seven cold-L2 CUPTI profiles per arm. `direct` is np2c's MoE extension alone on the exact captured decode `xm` / local ids / weights. hard5 and hard3 receive those same tensors; native uses the standalone generator and is shown to expose the fit's routing dependence. Decode/hard5 outputs were bitwise equal at every row.

| i / shape | full decode | direct | hard5 direct | hard3 direct | hard5 native | full − direct |
|---|---:|---:|---:|---:|---:|---:|
| 2, T16 sliding | 71.839 | 71.614 | 72.513 | 75.648 | 100.832 | +0.225 |
| 3, T16 full | 83.133 | 84.992 | 85.248 | 89.408 | 64.161 | −1.859 |
| 4, T32 sliding | 104.032 | 104.289 | 104.319 | 104.479 | 122.142 | −0.257 |
| 5, T32 full | 88.897 | 89.569 | 90.623 | 91.392 | 136.577 | −0.672 |
| 8, T128 sliding | 148.448 | 152.800 | 153.221 | 152.608 | 206.303 | −4.352 |
| 9, T128 full | 146.145 | 150.274 | 151.296 | 150.113 | 183.138 | −4.129 |
| 10, T256 sliding | 192.544 | 195.237 | 195.358 | 194.822 | 180.032 | −2.693 |
| 11, T256 full | 183.169 | 188.542 | 189.309 | 188.960 | 207.524 | −5.373 |

All times are microseconds. **The claimed 9–25 us decode-specific penalty is not reproduced.** At T128/256 the in-layer node is 2–5 us faster than the same isolated kernel, not slower. The byte-fit residual is routing- and baseline-dependent, not a decode dispatch defect. Isolated hard3 and hard5 are close on matched routing, so the fit's different code version does not explain the alleged gap either.

Requested-candidate verdicts from source + this run:
- **Build/dispatch — MEASURED:** same WGS source, defines, SASS counts, grid, and cooperative launch at T>=32. No decode-specific build defect.
- **Routing distribution — MEASURED:** native times differ greatly from matched-routing times at the same T. The standalone byte fit cannot be applied across those distributions as a decode-specific baseline.
- **Launch config / PDL — MEASURED:** isolated PDL versus no-PDL changes only tenths of a microsecond at T32; T128/256 use the same non-PDL launch in both hosts. No 9–25 us effect.
- **Input placement / L2 — MEASURED:** full decode is faster, not slower, than cold isolated calls at large T. Simple activation clones do not reproduce the whole chain's L2 state, but there is no decode penalty to fix.
- **Extra epilogue, post_expert_norm, scratch/counter resets — MEASURED (source):** identical code in both hosts; no extra decode epilogue inside the MoE node.
- **PDL wait position — MEASURED (source + timing):** same entry wait; full decode shows no excess at that boundary.

## Variant screen — MEASURED H200 0407

`cand_moegap_wgsbalance.py` versus np2c on exact routing, nine interleaved cold-L2 profiles per shape:

| i | 4 | 5 | 8 | 9 | 10 | 11 |
|---|---:|---:|---:|---:|---:|---:|
| B/A | 0.98929 | 1.00215 | 0.98503 | 0.99340 | 1.00539 | 1.00118 |

Outputs remain close to base (relative L2 4.1e-5 to 7.6e-5). **ESTIMATED arithmetic only:** applying the judge weights to these six ratios gives 0.99733 time, about +0.27% score. This is mixed and small, not an adoption verdict; shapes 5/10/11 regress. Full gate and 6-block A/B + A/A are required and queued as 0416/0417.

The first phase reader (0408) used the wrong 9-slot layout and its JSON was renamed `phase_exact_invalid_layout.json`; those numbers are invalid and unused. **MEASURED H200 0415 (corrected 8-slot reader):** phase-A finish spreads are 6.98/11.94 us at T32, 11.23/14.21 at T128, and 17.57/17.60 at T256 (sliding/full); phase-B spreads are 7.68/9.22, 9.92/12.54, and 14.11/19.20 us. Median final combine is 4.29/4.29 us at T128 and 6.62/6.53 at T256. Raw `results/phase_exact.json`. These are debug-phase locations, not an additive timing decomposition.

## First A/B and shape targeting — MEASURED H200 0417

Six A/B + six A/A independent blocks, 40 interleaved reps, all 12 scored shapes: aggregate B/A **1.0011 [1.0003, 1.0018]**, A/A ±0.36% (geo 1.0017): **NOISE overall, but REJECT under the no-real-loss rule**. Real losses: batch-1 full 1.0071 and verify-32 sliding 1.0076. Real wins: decode-32 sliding 0.9928 and verify-16 sliding 0.9962. Other shapes were noise. The candidate passed every correctness check, but is not frozen.

Follow-up `cand_moegap_targeted.py` md5 `cfab814aa9b658c17b632ae555beea4f`: dispatch the alternate table only for 17 <= T <= 128 with PRMT-exact weights. T >= 256 and every small-M build retain the original np2c source and extension names. Non-PRMT weights retain the original fallback. **MEASURED H200 0427:** the same full gate, both soaks, empty chunk, synccheck and memcheck all passed. **MEASURED H200 0428:** aggregate **1.0007 [0.9996, 1.0018]**, A/A ±0.34%: NOISE overall with real losses at batch-1 full, verify-1 sliding/full, and decode-16 full; decode-32 sliding again won 0.9933. This np2c-derived file is delta evidence only, never a freeze candidate.

## Current status

Matched jobs 0401/0406, screen 0407, corrected phase 0415, gate/AB 0416/0417, and np2c-targeted gate/AB 0427/0428 are complete. Raw artifacts are under `results/` and `results/np2c_targeted/`. **MEASURED (local preflight/warm):** both np2b files PASS and all required full-fence builds completed under the global compile-slot wrappers. Alternate WGS has 96 registers, 23,632 instructions and zero spills. Its three analyzer `war` hits were disassembled individually: all are `SYNCS.ARRIVE.TRANS64` producer `expect_tx` sites, not consumer empty-arrive releases of TMA-refilled stages, so consumer-release WAR is 0. Targeted dispatch is device-identical to np2b at its 94 base-built kernels. No candidate is frozen and no `okc check` has been used.

`cand_moegap_wgsbalance.py` md5 `947af6a86c62303f2f2e2dff04a79101` changes just `OKC_WGSB` and the MoE extension name. **MEASURED (local):** CUDA 13.0.88 preflight PASS versus np2c (23,568 WGS instructions, 96 registers, zero spills, counts otherwise unchanged); `localwarm` PASS and four build dirs pushed to the box cache. `run_ab.sh` and `run_gate.sh` are the validation drivers.

An initial WGSFIT instrumentation attempt produced 140/408 bytes of WGS spill stores/loads in local preflight and was rejected without queueing; its candidate was removed. The phase replacement uses the existing timestamp build and a host-side deterministic stage planner, whose synthetic stage-coverage check passed.

## Dynamic WGS tail investigation (current)

Freeze base is now `rebase/cand_vj_np2w.py` md5 `f94e8b59fd6080533f379383e6506085`; its MoE CUDA source hash matches np2b. **MEASURED H200 0439:** the np2b targeted candidate passed the full gate, both soaks, empty chunk, synccheck and memcheck. **MEASURED H200 0440, Holm-corrected abstat:** aggregate 1.0011 [1.0002, 1.0020], NOISE; verify-1 full-q8 and sliding-q8 losses stand, while decode-32 and verify-16 wins drop to NOISE. It is not frozen.

`cand_moegap_loadonly_np2w.py` plus build-only companion and `v_aa_np2w.py` form the requested control: one duplicate WGS extension is loaded during prepare, with no timed-dispatch change. Both preflights PASS and all binaries are warm. **MEASURED H200 0464 (abstat v2):** aggregate B/A 1.0018, A/A-corrected aggregate 1.0003 [0.9989, 1.0018], p=0.6; no per-shape REAL result. The extra extension load alone does not explain the earlier shape effects. Per-shape A/A normalization is required for all subsequent verdicts.

`cand_moegap_dyntail_np2w.py` is the prototype for per-phase dynamic tail scheduling. The first 80% of cost keeps the existing static stream-K ranges. Complete 16-stage units in the last 20% are claimed through global per-phase tickets, jobs ordered largest-first. The x-producer claims units and publishes them to a 16-slot per-CTA queue shared with the weight producer and consumers; consumers acknowledge completion for backpressure. Static head coverage and dynamic-tail coverage were checked on captured T=32 routing with no gaps or overlaps. An initial wrapper duplicated the phase body and was rejected in preflight (+85.8% instructions, spills, fence changes); the final single-loop producer/consumer structure **passes preflight**: 96 registers, zero spills, 23,950 WGS instructions (+1.35%), and MEMBAR/FENCE counts identical to np2w. Its eight WAR analyzer hits are all producer `expect_tx` sites, so consumer-release WAR is 0. The timestamp variant also passes and is warm. **MEASURED H200 0471 (T=32 direct MoE smoke):** numerically correct, relative L2 1.22e-5, but MoE time 118.945 us versus 104.097 us for np2w (1.1426×). This is an early performance rejection signal, not an A/B verdict. Full phase job 0482 is complete. No performance claim or freeze yet.

## Dynamic tail verdict — REJECT, no freeze

**MEASURED H200 0482, matched exact routing and five cold-L2 phase replays per shape:** the dynamic implementation makes both phase spreads worse at every shape. Values are finish-time max−min in microseconds, base np2w (0415) → dynamic (0482).

| shape | phase A base → dynamic | phase B base → dynamic |
|---|---:|---:|
| T32 sliding | 6.98 → 19.20 | 7.68 → 19.78 |
| T32 full | 11.94 → 19.17 | 9.22 → 24.16 |
| T128 sliding | 11.23 → 24.10 | 9.92 → 23.39 |
| T128 full | 14.21 → 19.52 | 12.54 → 22.02 |
| T256 sliding | 17.57 → 18.85 | 14.11 → 23.17 |
| T256 full | 17.60 → 18.91 | 19.20 → 22.82 |

The 14.26% T=32 smoke regression and these uniformly worse spreads reject the current whole-16-stage-unit dynamic-tail design. Whole-layer spans and A/B were not spent on it. The prototype and timestamp file remain lab artifacts only, not candidates for Opus. Raw: `results/dyntail_smoke.json`, `results/dyntail_phase.json`.

Final lane status: no candidate is frozen, no `okc check`/submit/withdraw was used, and no jobs remain owned by this lane. The useful handoff is the negative matched-input result, the load-only control, and this dynamic-tail rejection; there is no patch to promote.
