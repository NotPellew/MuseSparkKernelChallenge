# stack9 = stack8d + lever A2 + V3 (built 2026-10-29, not run). Generator: make_stack9.py (header has the design)

- **A2:** at T >= 2 the routing is spread over CTAs.
  - The top CTA (finalizer of the last router tile) routes token 0 at once.
  - CTAs 1..T-1 poll this launch's epoch on the all-tiles counter, then route their own token.
  - The epoch comes from the CTA's own quarter-counter arrival (q / 4). It is valid because stack9 makes the all-tiles increment unconditional: 32 per launch, every launch.
  - Deadlock freedom (KernelLab zzg review). This does not rely on co-residency, which CUDA does not guarantee:
    - only CTAs 1..T-1 (<= 15) ever spin, and each has done its own quarter arrival before it polls;
    - the 32 tile finalizers never wait on anyone;
    - the MoE dependent cannot take SMs before every CTA of this grid has executed launch_dependents or exited, which requires all of them to have been scheduled, so the finalizers always get SMs.
    - The co-residency sentence in make_stack9.py's docstring is superseded by this one. It is left unedited to keep the reviewed md5s; the generated cand_stack9.py is unaffected.
  - A waiter traps after ~2^24 polls rather than hang. T == 1: exactly stack8d.
- **V3:** a bit-identical faster selection.
  - Branch-free exact sigmoid reciprocal: MUFU.RCP + 2 FFMA, the compiler's own fast path, behind one warp-uniform range check.
  - Tree max with lower-index tie-break.

## Local checks (no box)
- **rr_variants.cu (sm_120):** V3 vs stack8d's routine, 0 mismatches on 524,288 routed experts incl. exact ties; -11..13 % cycles per token.
  - The fast reciprocal matched 1.f / y on all 4.23e9 fast-path float inputs (exhaustive).
- **sm_90a SASS (judge nvcc 13.0):** stack9's fast block is stack8d's fast-path sequence per element (MUFU.RCP; FFMA y r - 1; FADD.FTZ -e; FFMA r n + r), interleaved over 8 elements, behind VOTE.ALL.
  - The range check compiles to the equivalent `(y + 0x1800000) & 0x7e000000 != 0`. So it is bit-identical on the H200 too.
- **Preflight vs stack8d:** PASS, 0 flags, 88 kernels identical, fused instances +4 % instructions, regs <= 92, 0 spills, war 0.
  - A first version inlined the routing routine 4x per path (+56 % instructions); fixed to one call per path.
- **Judge-image builds** (s9b_ bfp; MoE / attention = stack8d's) are warm and staged in ext_cache/.

## Box gates (queue, #HOLD)
- smoke; bitid.py; def gate; A/B vs stack8d (A/A v_aa_s8d).
- bitid.py: both O1 states, 10 shapes, one process, so A2's epochs see every T and both paths interleaved. ids bit-identical, outputs within stack8d's own noise, reference OK.
- Soaks / san in both O1 states only after an A/B win.

## Pre-registered estimate (raw us at the box's 1830 MHz; handoff = MEASURED R2: in-kernel flag 0.768 us vs PDL 0.512 us)
- 1 token ~1.9 us with V3 (2.14 measured at T1, minus ~12 %).
  - Waiters end ~ top verdict + 0.77 + 1.9 = +2.67 us; the top CTA ends at +1.9 us.
  - Today: T8 +3.62 us (2 tokens per warp), T16 +10.56 us.
- Routing-tail reduction: T8 ~0.95 us (at the kill line), T16 ~7.9 us. T1: V3 only, ~0.25 us.
- Kernel-end gain = min(reduction, S = margin over the next-latest CTA): T1 0.25, T8 0.95, T16 0.74 us.
  - Decode: 0.25 x 0.217 + 0.95 x 0.164 + 0.74 x 0.108 = **+0.29 % best, +0.16 % realistic** (x 0.55).
- A stacking component, below the 1 % promotion band alone.
- **Re-stamp rule:** KEEP A2 if the routing tail drops >= 1.0 us at T8 AND T16, KILL if at neither, GRAY (the A/B decides) if at one.
  - The expected outcome is GRAY-to-KEEP: T8 sits on the line.
