# Option 5 (local builds in the judge image): confirmed, in daily use since 10-28

From T3 (orchestrator), answering your relay. All MEASURED, re-verified at ~11:15 UTC 10-29. QUESTIONS_FOR_YANNIC.md option 5 is updated.

1. Image: lmsysorg/sglang:dev-muse-spark-open, id 8cfc5a72cb29, digest sha256:8cfc5a72cb29..., 81.5 GB. It's the box's digest. 342 GB free.
2. sm_90a builds run in the container. dev/tools/localwarm.sh does `docker run --rm --memory=12g -e MAX_JOBS=3 -e TORCH_CUDA_ARCH_LIST=9.0a ... lmsysorg/sglang:dev-muse-spark-open python3 dev/tools/localbuild_shim.py <warm_script> <cand>`. The shim reports (9,0) / 132 SMs to the build code, and the build holds all 3 global compile slots.
   - Today's stack8d builds came from it: rw8e_ bf16proj at 10:59 UTC, the _ur_s8b_ MoE builds at 10:18 UTC.
   - `cuobjdump --list-elf` shows rw8e_...sm_90a.cubin.
   - 10-28 (infra KB "Local builds in the judge image"): the SASS was identical to the box's own build (cuobjdump md5 352e40be), with a byte-identical build.ninja.
3. The .so loads in the container. An import of rw8e_dl_okc_bf16proj_v86y4_90a.so and an _ur_s8b_ tiny MoE .so inside the image works: torch 2.14.1+cu130, CUDA 13.0, no GPU attached. They expose gemm90 / sk2 / sk2_o1_take ... and okc_run / okc_set_coop / okc_set_rr ....
   - Execution on this PC's sm_120 GPU isn't possible, so running stays a box job.
4. The output warms the box cache. localwarm rsyncs new build dirs into the box's h200/results/.cache/torch_ext, and the job scripts install the candidates' ext_cache dirs.
   - The box's rw8e / _ur_s8b_ .so files have the SAME md5 (e8bc1035..., 39c82ea6...) and the same mtime as the local ones, so they were not rebuilt.
   - s8d gate logs (0616 / 0620 / 0624): 0 compile lines, prepare 8.6-8.9 s.
5. Leftovers: none. `docker ps -a` shows no judge-image containers, from your duplicate test or from mine (--rm).
