# BF16 actual contacts and I4 recipe repair

2026-11-01T01:48:15Z UTC. MEASURED from fetched original receipts:
I1 recovered original CONTACT_PASS (2warm/6contact), no rerun; I2 CONTACT_PASS
(2warm/6contact,m8 mode0/1); I3 CONTACT_PASS (warm+36fresh m1..9 checker cells),
compiler executions UNKNOWN despite five loaders. No speed/serving/scored promotion.
Exact source/binary/receipt pins and actual ops rows:
`dev/research/problem_owners_2026-10-31/bf16/ACTUAL_RESULTS_INTAKE_20261101.json`.

I4 v3 actually invoked nvcc once, rc255. ptxas errors name probe.compute_90.ptx and
reject WGMMA/setmaxnreg against .target sm_90. No raw PTX was fetched and no warm/
contact ran. CUDA13 NVCC documents the sm_90a shorthand's extra generic compute_90
PTX, matching this failure; old NVCC env flags weren't recorded, so they cannot be
retrospectively excluded. Primary source:
https://docs.nvidia.com/cuda/archive/13.0.0/cuda-compiler-driver-nvcc/index.html#gpu-architecture-arch

NEW sealed `bf16/i4_testfirst_v4/` replaces shorthand with explicit
`--generate-code=arch=compute_90a,code=sm_90a` and rejects injected prepend/append
flags before launch. Core, ABI, packing, checker, seeds, numerical/resource guards
and600s caps unchanged; six runtime files byte-identical and worker reverse proof
exact. Manifest SHA256600d24afecc5d0deed74093676de06aeb6f53b27765f2b620d2636ea9954b7f4.
19 stdlib controls and real no-torch INSPECT_ONLY/seal verify pass through actual
1GiB dev/gpurun, private disk caches, stale-cleanup optout/MAX_JOBS1. Independent
NEW exact delta review pending. No native build/GPU actions or local count reset.
Old remote I4 count1; prospectively at most one additional remote invocation under
root release, cumulative at most2. Register pool>=64512words and positive residency
for BOTH variants remain fatal; no dummy force or guard bypass. All old seals/results
retained. REVISIT: native recipe, empirical resource premises and full numerics on
fresh bounded H200 attempt after one clean independent delta review + owner final.
