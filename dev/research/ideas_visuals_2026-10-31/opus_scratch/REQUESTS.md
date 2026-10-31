# opus tool / slot requests (2026-10-31)

1. **A short local GPU slot (~3 min) for `opus_scratch/b2cs_bench.py`** (Triton, < 1 GB, no sm_90 code).
   It queued behind a 5400 s-timeout job on /tmp/okc_gpu.lock (rtab/local_bitid.py) and timed out in the queue.
   Command: `OKC_MEM=4G dev/gpurun .venv-judge/bin/python dev/research/ideas_visuals_2026-10-31/opus_scratch/b2cs_bench.py > dev/research/ideas_visuals_2026-10-31/opus_scratch/b2cs_bench.out`
2. **H200 proposals (Yannic's GO needed):**
   - (a) KPERM3 (+ B4FIN arm) port A/B vs stack10 at d32 / v16 / v32, plus the 12-shape guard: ~20 min, after the local port + preflight.
   - (b) nsys of `_boundary2` base vs column-split (idea 2) at d1s / d1f / v1s / v1f: ~15 min.
   - (c) T=128/256 glue head-to-head (ours vs alygg77 Gluon row boundary + `_graft_route`), in isolation and in-layer: ~15 min.
   - (d) the existing `dev/research/alygg77_ab_2026-10-31/box_job.sh` (same-method paired A/B alygg77 vs stack10): it is the only way to attribute the d1/d16 gap.
3. Pull the judge profile of the new board run 5107ee258b6a4f05 into `problems/decode_layer/stack/stack10/profiles/` (read-only okc status). I used the b51f1ab5 check profile via model.json.
