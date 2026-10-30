# round3z: V1z smem-pad mechanism arm (combined plan item C2 / KernelLab 30i K1 "pad arm"), builder Sonnet 5.5, 2026-10-30
Measurement only. No candidate, no okc. Base = `round3/r3_c1b.py` (c1b + dormant probes). Box: `bash problems/moe_w4a16/round3z/jobs_r3z.sh`.

## What it tests
V1z (`OKC_SKSM=1`) cuts the dynamic-smem request of the WS skinny builds (TINY2 bs8 / MID bs16) 214,784 -> 147,200 B
(carveout 228 -> 164 KB, L1 28 -> 92 KB) and measured -0.85 / -0.56..-0.7 us (job 0664). The pad arms keep V1z's flag and
raise only the request back. **MEASURED (preflight, judge nvcc 13.0, `pf/`): V1z, V1zp and V1zq are device-code IDENTICAL to c1b
(10 kernels each).** OKC_SKSM is host-side only, so in this harness "V1z = c1b + a smaller smem request" and nothing else:
a "code" cause is excluded by construction. What the pad arm separates is: **smem/L1 carveout size** (gain disappears when the
request is padded back) vs **everything else that is not the request size** (gain stays: then it is not the carveout; a
host-side or run-order/placement artefact would be left, which the A/A rows V1zp-V1n bound).

## Arms (bs 8 and 16, interleaved, rotating order each round, read-only 256 MB torch.sum flush, CUDA-graph replays, 2 processes x 150 rounds)
| arm | flags on c1b's build | dyn smem | carveout |
|---|---|---|---|
| V1n | none (= c1b) | 214,784 | 228 KB |
| V1z | `OKC_SKSM=1` | 147,200 | 164 KB |
| V1zp | `OKC_SKSM=1 OKC_SKPAD=1` (host returns c1b's request; same device code) | 214,784 | 228 KB |
| V1zq | `OKC_SKSM=1 OKC_SKPAD=180224` (half-way, dose-response point) | 180,224 | 196 KB |
| **V1zc** | `OKC_SKSM=1 OKC_SKCARVE=100` (V1z's request; `cudaFuncAttributePreferredSharedMemoryCarveout` 100 on both moe_fused instances, host side only) | 147,200 | **228 KB forced** (L1 back to ~28 KB) |
| V1s / V1zs / V1zps / V1zcs | V1n / V1z / V1zp / V1zc + `OKC_STP=1` per-CTA %globaltimer stamps (phase table; compared only among themselves) | as above | as above |
The runner prints the exact request per arm (`R3Z_SMEM`, from `okc_smem_q()`) and the carveout the driver holds after the first launch (`R3Z_CARVE`, from `okc_carve_q()` = `cudaFuncGetAttributes(...).preferredShmemCarveout`: 100 for V1zc / V1zcs, -1 = default for the rest). **decide() checks both patterns itself** (H200: 214784 / 147200 / 214784 / 180224 / 147200; relations everywhere) and prints INVALID on any mismatch (KernelLab 30p F2).
Every arm's output goes through `reference.check_implementation` (a failure = rc 1, verdict INVALID).

## Decision rule (REVISED 2026-10-30 ~19:45 CET, still before any box data; KernelLab 30p F1-F3, 30q)
Why revised: V1z, V1zp and V1n have identical device code, and V1zp also has V1n's request, so V1zp is an **A/A of V1n**, not a
mechanism arm: the old `kept / gain` ratio was 1 + A/A / gain, so "CODE/OTHER" could only appear with an invalid A/A (F1).
The real L1-size test is **V1zc**: V1z's request with the carveout forced to max smem, i.e. L1 back to c1b's ~28 KB while the
request stays small (F3). Per bs and per process, paired per-round medians:
- gain = V1n - V1z; A/A = V1zp - V1n; cfrac = (V1zc - V1z) / gain.
- **INVALID**: any ref failure, missing stamps, an R3Z_SMEM / R3Z_CARVE pattern mismatch (F2), or |A/A| > 0.25 us in any process.
- **NO-GAIN**: gain < 0.30 us in any process (the request-size gain does not replicate at this bs: mechanism question moot).
- Otherwise **REQUEST-SIZE GAIN REPLICATES**, and the mechanism from V1zc:
  - **CARVEOUT**: cfrac >= 0.70 in all processes (V1n's carveout, L1 ~28 KB, forced at V1z's request takes the gain away). Read
    as: the carveout configuration is the cause, i.e. L1 capacity, or (not separable here) the SM's L1/smem reconfiguration; V1zc
    and V1n share the same carveout, so they share any reconfiguration from the flush kernel's config before each replay.
  - **NOT-CARVEOUT**: cfrac <= 0.30 in all processes (the gain survives V1n's carveout: the request size itself). In this harness
    PDL is OFF (r3z_c1b.py `PDL = False`, `okc_set_pdl(0)` at load, no runner turns it on; KernelLab 30q) and moe_fused launches
    cooperatively, so no neighbour co-resides: this outcome would be UNEXPLAINED. It may also mean **the driver ignored the
    carveout hint** (the read-back shows the preference we set, not the split the SM used; KernelLab 30r). Before any claim: read the
    phase table, and confirm the split actually used with ncu `launch__shared_mem_config_size` on V1zc vs V1z (a follow-up job).
  - **MECHANISM MIXED**: anything else.
- The overall verdict needs both bs in the same class, else MIXED/DISAGREE. V1zq (L1 ~60 KB) is reported as a dose point, not gated.
- Phase table (`decide.txt` R3Z_STAMPS, V1s / V1zs / V1zps / V1zcs): the phase whose difference carries the V1z saving is where the
  time came from ("time moved, not removed"); stamp arms locate, the un-stamped arms size.
- Not decided here: the decode-layer effect (stack10's s10 A/B stays the end-to-end test).
- If CARVEOUT: KernelLab's follow-up applies (audit every decode kernel's dynamic smem request against its real use: a code-free lever class).

## Local gates (RTX 5070 Ti sm_120, correctness only, no timing meaning): rev 2, 2026-10-30 ~20:19 CET (T3)
- `pf/preflight_{v1z,pad1,pad2,carve}.log`: PASS, device code IDENTICAL vs r3z_c1b.py (10 kernels each).
- `pf/preflight_base_vs_r3.log`: r3z_c1b.py (7ffc579a) vs round3/r3_c1b.py IDENTICAL, so the OKC_SKPAD / OKC_SKCARVE edits are host-only.
- Local run (`.venv-judge/bin/python ... r3z_run.py arms --local`, OKC_MEM=12G; results in `results_local/r3z_local.json`): 8 arms × bs 8/16 built, rc 0.
  - Every output passes the reference.
  - R3Z_SMEM pattern correct (local sizes 93,312 / 76,416: V1zp = V1n, V1zc = V1z).
  - **R3Z_CARVE = 100 for V1zc / V1zcs and -1 for every other arm.**
  - V1zq is skipped locally (99 KB cap).
  - `--decide --local` runs end to end. Its INVALID (local A/A −1.0 µs at 6 rounds, unlocked clocks) is expected and is not evidence.
- Files: r3z_c1b.py (r3_c1b.py + host-only OKC_SKPAD / OKC_SKCARVE + okc_smem_q / okc_carve_q; module prefix r3z_ so no cache collision with round3), r3z_run.py, jobs_r3z.sh, gen_variants.py (+ r3z_{v1z,pad1,pad2,carve}.py preflight variants).
