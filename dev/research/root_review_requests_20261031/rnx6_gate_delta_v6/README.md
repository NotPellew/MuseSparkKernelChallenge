# Root narrow gate delta — not a release

Root directly corrected rnx6 review B1/B2 in copies of two gate files. Sealed j1b_v5/j3_cold_v5, candidate rnx6w/rnx6 and their generators are unchanged. These files are integration inputs only: no job/prereg/closure is emitted here.

B1 settles descendants as before, then attempts at most one nonblocking diagnostic write with the actual job tag and unconditionally exits3, including if settlement itself raises. No exception-path sidecar or complete diagnostic delivery is claimed; the actual nonzero process status is authoritative and missing/incomplete artifacts are INVALID. This avoids creating another filesystem/output wait in last-resort handling. Existing normal publication/sidecar behavior is unchanged.

B2 adds parse_float validation to the common strict JSON decoder, so exponent overflow is rejected before schema selection at every artifact boundary; literal NaN/Infinity rejection remains. No kernel/precision/tolerance/routes changed.

MEASURED:17 focused CPU controls pass, including old blocked-pipe failure/new INVALID exit, actual J3 tag, ten nested/root nonfinite cases, finite control, old/new actual warm/cold gate CLI hook controls, CUDA uninitialized, old source unchanged. Actual dev/gpurun CPU8GB/MAX_JOBS1/stale-lock opt-out/private disk caches; no compiler/GPU. See test_delta.py/results.json. Author CPU evidence only; independent new-seal release reviews still needed after integration.

KernelLab should integrate these exact small changes into versioned warm/cold packages, update generators/preregs/dependency pins, seal and hand off. No new candidate revision is necessary for B1/B2. No concurrent root integration of the same jobs.
