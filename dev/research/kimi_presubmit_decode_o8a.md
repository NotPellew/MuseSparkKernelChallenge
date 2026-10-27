CLEAN

## Issues

No BLOCKER, MAJOR, or MINOR issues found. No severity/file:line finding or fix is indicated by this review.

## Scope and provenance

Reviewed `problems/decode_layer/cand_o8a_frozen.py`, SHA-256 `b9aa9bd9932ee94ab3f01e4b4af5740633bccd87dfd7955bad33909955774e71`, against `cand_r4c_frozen.py` (`5c208a556f74605ad1f4511079b16e516b95dd14cfc35f7845e22ad300163889`). The supplied result is judge check `84932a1581d742a4`, 13/13 at 1.672x [1.647, 1.697]; I did not rerun it or invoke `okc`.

- The direct diff is 739 insertions/121 deletions, confined to the MoE block, the frozen plan insertion, and prepare-time O8 tuning code. Attention and its FP8-KV/all-key paths are unchanged from the previously reviewed r4c file.
- The pinned snapshot `problems/decode_layer/o8/ms_snapshot_r15.py` and `problems/moe_w4a16/cand_r15_f1.py` both hash to `e673cf1f28f7c2ac57063ddbef79b119656a7be18e44efd5af53549e546ea058`.
- I regenerated from r4c with `o8/make_r15.py` and `o8/patch_o8.py ... frozen`. Replacing only its O8_PLANS block with the frozen table reproduced the candidate byte-for-byte. This rules out an undocumented edit outside the stated transformation.

## Frozen plans and exact build set

`O8_PLANS` is at `cand_o8a_frozen.py:6581-6585`; `TUNE8=False` at `:7449`, so `O8_MS_EXTRA=False` through `:7454` and the prepare-time tuner at `:7724-7732` is unreachable.

- T1/8/16 use R15 with PDL K1. T17-32 select the R14 M pair with PDL K1: K1 `(8,2,1,1,65,1,3,0,0)` and K2 `(8,1,1,1,25218,0,2,0,0)`. The M override is applied at `:6460-6469`; K1 PDL is selected and the routing side stream is joined before row norm at `:6418-6427`.
- T33-64 use R15 with PDL K1. T72 and above use R15 with K1 launched without PDL; K2/K3 retain their table PDL behavior. `_plan_for` falls back by shape only for T>256 (`:6609-6612`).
- Replaying `_ms_setup`'s filtering at `:3269-3285` gives exactly 14 GEMM variants, not the unfiltered source list and not the extra tuning variants. There are seven K1 and seven K2 instantiations, plus PDL and non-PDL `moe_combine`. The set includes the M pair, fallback3, and generic-scale forms. `_ms_MVARIANTS` is emptied, so no mega kernel is emitted.

The exact audited GEMM tuples `(nw,ks,rb,nt8,dss,gated,minb,sfgen,adapt)` were:

```text
K1: (8,2,2,1,2049,1,2,0,0)  (8,2,2,2,2049,1,2,0,0)
    (8,4,1,1,1,1,3,0,0)      (8,4,2,1,2049,1,2,0,0)
    (8,8,2,1,2049,1,2,0,0)   (8,2,1,2,2,1,2,1,0)
    (8,2,1,1,65,1,3,0,0)     [T32 M]
K2: (8,2,2,1,18945,0,2,0,0)  (8,2,2,2,18945,0,2,0,0)
    (8,4,1,1,513,0,3,0,0)    (8,4,1,1,18945,0,3,0,0)
    (8,4,2,1,18945,0,2,0,0)  (8,2,1,2,514,0,2,1,0)
    (8,1,1,1,25218,0,2,0,0)  [T32 M]
```

Eight variants use the XR2 shared activation ring. No retained variant enables CPA weights, BK/PT, TMA/mbarrier rings, IL/IL2, BO/BR, or a probe mode.

## sm_90 and sm_90a SASS / PDL ordering

I generated source from that exact 14-variant set and compiled it with CUDA 13.4, `-O3`, C++20, relaxed constexpr, and lineinfo for both `sm_90` and `sm_90a`. I parsed every emitted function and asserted that its variant set exactly matched the list above. Both architectures passed the same audit with zero errors:

- Across all 14 GEMMs, every activation load identified from `ldg_xx` or `cp_async_x` is after the first `ACQBULK` (`griddepcontrol.wait`): **zero predecessor-output loads before the wait**. K1 can use post-wait noncoherent loads through volatile assembly; every K2 activation access avoids `.CONSTANT`/`.nc`. This matches the load helpers at `:1234-1246`, the wait at `:2441-2446`, and the activation prologue at `:2203-2229`.
- The newly PDL-launched T32 M K1 has all 12 activation vector loads after `ACQBULK` on both architectures. Its earlier scalar/weight activity does not include `x`.
- The T32 M K2 has ten independent W2 prologue `LDG.E.NA.128` loads before the wait and all 40 activation vector loads after it, with no noncoherent activation load. This matches `PW` decoding at `:2278`, weak weight loads at `:1214-1225` and `:2027-2030`, and XLD2 activation loads at `:1241-1244`.
- In PDL K3, all 16 `y` vector loads are after `ACQBULK`; the 17th vector load (the BF16 norm weight) is also after it in these binaries. Only IDs/top-k weights appear as pre-wait scalar loads. The non-PDL K3 has no `ACQBULK` and is launched without PDL. Source: `:2544-2595`, launch selection at `:2860-2871`.
- IDs read by K1/K2 are complete before row norm: the side stream joins at `:6421-6427`. Static expert weights, the zero row, and routing metadata are the only permitted early inputs. K1's launch attribute and `a.pdl` agree at `:2783-2784`; K1 non-PDL buckets therefore do not take this overlap path.
- The emitted binaries contain exactly 16 MoE functions (14 GEMMs and two combines), no mega function, no GLOBALTIMER, and no TMA/mbarrier instructions.

### cp.async and shared memory

For every one of the eight XR2 variants on both architectures, an unpredicated per-thread cp.async wait precedes the named participant barrier, no vector shared read occurs between that wait and barrier, and cross-thread shared reads follow the barrier. The SASS audit found **8/8 kernels, zero errors** on each architecture.

The source uses `cp_wait` followed by `named_bar(1 + ks, RBG * 32)` at `:1785-1788` and `:1823-1826`, before `lds128` at `:1871`. Each k-slice group has its own ring and barrier ID, so the participant barrier covers exactly the warps that share that ring; a whole-CTA `__syncthreads` is not required for this access pattern. Barrier arrival on the next iteration also orders the preceding reads before slot refill. No retained variant uses the separate cp.async weight-ring path.

## Precision, freshness, graphs, and submission rules

- NVFP4 codes and E4M3 scales are rearranged without an FP32/wider expert-weight copy (`:3042-3087`). Zero-scale groups only have mathematically zero codes cleared. Global scales were already FP32. The final packed code/scales storage retains the original information and precision.
- The live post-expert norm weight remains BF16 at `:3289`; `nw1p4` upconverts and forms `1+w` in FP32 in-kernel at `:2054-2058`, used by combine at `:2577-2580`. The dead SSQ path also reads BF16 at `:1961-1962`, and the dead mega host interface requires BF16 at `:2820-2821`. No FP32 `post_expert_norm` copy or `data_ptr<float>()` for it exists. Other effective norm weights remain BF16 at `:7650-7654`.
- MoE input and inter are BF16, K2 scratch `y` is FP32, and output is BF16 (`:3325-3327`). No activation is narrowed. Attention/KV precision is unchanged from r4c.
- Each call allocates fresh inter/y/out and consumes the current `x`, IDs, and top-k weights (`:3316-3335`). State contains weights, a constant zero row, and shape/device occupancy caches, not previous-input-derived outputs. Plan/variant/grid choice is by T, weights properties, or device/shared-memory shape only (`:3170-3173`, `:3319-3324`).
- `kernel_fn` is only shape-based plan dispatch (`:7753-7755`). The MoE timed path has no `.item()`, `.cpu()`, host synchronize, tensor print, or input-value branch/allocation. Stream waits are graph-capturable stream dependencies. The only layer debug synchronize is under `state["dbg"]` at `:6487-6497`; debug state is used and popped by the prepare-time snapshot helper at `:6733-6744`, not present in frozen timed calls.
- All tuning/self-check flags are false. No reference import, timing/harness access, network, subprocess, or process-launching code exists in the timed path. CUDA extension building is prepare-only. Timing instrumentation in the new MoE source is compiled out, confirmed by no GLOBALTIMER in either SASS build.

## Independent local validation

All local execution used `dev/gpurun` and `.venv-judge/bin/python`; no `okc` command was run and no `PRESUBMIT_*opus*` file was read. No existing candidate or source file was modified.

### Judge-like graph replay matrix

Each case was captured once, then replayed 50 times. Every replay used a newly seeded input copied into the static graph input, a 256 MiB read/write L2 flush immediately before replay, and full `reference.check_implementation` afterward (outputs, routing, residual update, next attention input, and new K/V entries).

Result: **0/900 bad** across these 18 graphs:

```text
T=1   B1 L1 sliding       T=8   B1 L8 sliding       T=16  B16 L1 sliding
T=17  B17 L1 sliding      T=24  B3 L8 sliding       T=32  B32 L1 sliding
T=33  B33 L1 sliding      T=40  B5 L8 sliding       T=64  B8 L8 sliding
T=72  B9 L8 sliding       T=128 B16 L8 sliding      T=136 B17 L8 sliding
T=200 B25 L8 sliding      T=256 B32 L8 sliding      T=264 B33 L8 sliding
T=32  B32 L1 full         T=128 B16 L8 full         T=256 B32 L8 full
```

This covers every requested token count, the M pair at T17/24/32, R15 with PDL K1 at T33-64, and non-PDL K1 through T264. Routing used each input's busiest local expert range via `reference.case_fields`.

I then forced the two non-default built paths and confirmed their exact variant IDs during capture. Each ran at T32 (K1 PDL) and T128 (K1 non-PDL), again with 50 fresh-input/cold-L2/reference-checked replays per graph:

```text
generic-scale: T32 0/50 bad; T128 0/50 bad
fallback3:     T32 0/50 bad; T128 0/50 bad
```

That is **1,100/1,100 passing replay checks overall**.

Local execution was sm_120 (5070 Ti). H200 performance and FA3 execution were not independently rerun; the exact-file H200 evidence is the supplied passing judge check. sm_90 and sm_90a correctness-sensitive load ordering was independently cross-compiled and audited as described above.
