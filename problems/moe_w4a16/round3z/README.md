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
| V1s / V1zs / V1zps | V1n / V1z / V1zp + `OKC_STP=1` per-CTA %globaltimer stamps (phase table; compared only among themselves) | as above | as above |
The runner prints the exact request per arm (`R3Z_SMEM`, from `okc_smem_q()`); the box job's R3Z_SMEM must show 214784 / 147200 / 214784 / 180224 or the run is void.
Every arm's output goes through `reference.check_implementation` (a failure = rc 1, verdict INVALID).

## Decision rule (written before any data)
Per bs and per process: gain = median(V1n - V1z) paired per round; kept = median(V1zp - V1z); frac = kept / gain.
- **INVALID**: any ref failure / missing stamps, or |median(V1zp - V1n)| > 0.25 us in any process (the A/A of two identical-code modules fails).
- **NO-GAIN** (question moot at that bs): gain < 0.30 us in any process.
- **L1-CAPACITY (carveout)**: frac >= 0.70 ... NOTE the sign: pad restoring c1b's time means V1zp ~ V1n, i.e. kept = V1zp - V1z ~ +gain, so **frac >= 0.70 -> gain is gone -> L1/smem carveout is the cause**, in all processes.
- **CODE/OTHER (not carveout)**: frac <= 0.30 in all processes (the gain survives the pad). With identical device code that means: not the request size.
- **MIXED**: anything else. Overall verdict needs both bs to land in the same class, else MIXED/DISAGREE.
- V1zq is reported, not gated: monotone dose-response (V1z < V1zq < V1zp = V1n in time) supports L1 capacity; a flat V1zq next to V1n means a threshold (carveout 164 vs the next step).
- Phase table (`decide.txt` R3Z_STAMPS, medians of per-CTA-median phase times in us from the replay's first CTA start, V1s / V1zs / V1zps):
  per bs: routed, first_a, a_done, first_b, last_b, b_done, pass, exit, exit_max, barrier, final_exit, spin_sum, b_end_spread.
  Reading ("time moved, not removed"): compare V1zs - V1s and V1zps - V1s phase by phase; the phase whose difference carries the
  V1z saving is where the time came from; the same phase growing back in V1zps shows the pad restores it there.
  Stamp arms perturb timing; they locate, the un-stamped arms size.
- Not decided here: decode-layer effect (PDL co-residency with neighbour kernels needs a different smem footprint story; stack10's
  s10 A/B stays the end-to-end test), and whether the L1 gain is data (weights/x via L1) or tag/other.

## Local gates (RTX 5070 Ti sm_120, correctness only, no timing meaning)
`pf/preflight_{v1z,pad1,pad2}.log`: PASS, device code IDENTICAL vs r3z_c1b.py (10 kernels). `local_run.log`: 6 arms x bs 8/16 built, all outputs pass
the reference, R3Z_SMEM shows the intended request pattern (pad = V1n bytes, V1z smaller), rc 0. V1zq is skipped locally (99 KB cap).
Files: r3z_c1b.py (r3_c1b.py + host-only OKC_SKPAD + okc_smem_q; module prefix r3z_ so no cache collision with round3), r3z_run.py,
jobs_r3z.sh, gen_variants.py (+ r3z_{v1z,pad1,pad2}.py preflight variants).
