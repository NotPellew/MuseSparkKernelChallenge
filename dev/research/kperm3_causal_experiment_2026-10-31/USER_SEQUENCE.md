# KPERM3 causal experiment — user-directed measurement sequence

Recorded2026-10-31 14:48UTC, BEFORE any KPERM3H200 timing. This is a requested experiment contract/DRAFT,
not implementation, preregistration seal, release or a measured result. It is separate from the current
BLIND Opus/Astra/KernelLab further-optimization research; do not feed this plan or its hypotheses to them.

## Current evidence

`dev/kb/kperm3_portable_2026-10-31.md` and `problems/decode_layer/kperm3_portable/PREREG_KPERM3.md`:
existing evidence is CPU layout/exactness, sm_120 decode arithmetic and sm_90a compile/SASS only.
A/B+A/A is planned; no KPERM3H200 finish-time result or interior timeline is present. Repeated-scaling arm
is not implemented/qualified. XP1 syntheticALUstream cannot substitute for this coupled MoEexperiment.

## User's order, governing the implementation brief

1. FINISH-TIME FIRST: A=unchanged serving-portableWGSbase, B=KPERM3samebase. Measure both expert/MoEcalculation
completion and complete decode-layer completion in clean unprofiled CUDA-graph replay experiments. Keep
those endpoints distinct; expertisolated plus in-layer ranges whenpossible, same inputs/routes/layoutpolicy.
Run A/Abaselinecontrol. Alternate/balance A/B and A/A order across independent process blocks; pin bothfiles,
loadedbinary/sourceflags, shapes, clocks, expectedroutes, samplecounts and finite data. Predeclareestimator,
noise/CI/floors and verdict rules before seeing timings. Report raw and A/A-relative effect on EACHendpoint,
not compilerinstructioncounts as a speedup. Prepare cost/time moved reportedseparately.

2. WHY, IN A SEPARATE PASS: map weight-transferissue/readiness, relevant barrieravailability, activationgather,
unpack/scale completion, and WGMMAissue/commit/wait-visible completion onto one staged timeline. Identify
which are direct observed timestamps and which are proxies/inferences. A WGMMAissue timestamp is not direct
observation of internal tensor-core progress; memoryissue is not dataarrival. Use source/PTXdependency proof
plus suitable instrumentation/counters, retaining limitations. Per-kernel nsys on botharms, per-operation
execution and waits before/after, actualstreamlanes and clockevidence. Stamped/interiorprofiling changes
registers/scheduling; keep instrumenteddiagnostic runs separate from clean endpointtiming and control its cost.

3. THIRD ARM C: keep B's exact new packedlayout, inputgather and remainder ofkernel, but restore precisely
the scale work eliminated by KPERM3 at its original frequency. Derive the repeated work from actual A/Bsource;
verify emitted deviceinstructions ensure the compiler did not CSE/remove it. No artificial unrelated work,
precisionchange, dependencychain or retainedsecondlayout. Check same mathematicalresults. Record any changed
registers/occupancy/dependencyeffects rather than silently attributing all to one instruction class.
Measure B/C and A/C with balanced order and controls. BvsC estimates scale-sharing's effect at fixednewlayout;
AvsC exposes the layout/gather-sideeffect, with interactionlimits explicit. This discriminates cancellation
from memory-hidden savings; unchanged A/B alone proves neither. Timeline+thirdarm explain the finish-time
comparison; do not make their construction a prerequisite for the first sound A/B measurement.

## Execution boundaries

Implementation/measurementdesign goes to a NON-BLIND worker when capacity frees. Root does not write kernels.
Preserve all bases, KPERM3qualificationrepairs and emptyapprovalpolicy; use isolateddiagnostic artifacts, not
candidatepromotion. Bothprepare-time PRMTstates, exactfallback, oneMoElayout, FP32router/BF16boundaries andTP
semantics stay intact. H200 WGS onlyroot-run reviewedpackages underweekendprice/start/clock/exclusivequeue rules.
No H200test is currently released by this document. A/A and botharmprofiles remain required; do not demand
unrelatedfullserving/J2qualification merely to run a controlleddiagnostic. Final candidate/board gates stayseparate.
