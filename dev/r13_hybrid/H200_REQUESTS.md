# H200 requests for the r13 hybrid

Do not block the lab check on these. Read results if they show up.

## Ceilings (use these, not the spec sheet)

Guild t/5, recorded as a single source and treated as the working ceiling until a local bulk copy on the same node disagrees:

- Sustained clocks about 1.70–1.79 GHz.
- Bulk-copy bandwidth about 4.42–4.49 TB/s.

Spec-sheet 4.8 TB/s and the spec clocks are not the ceiling for a roofline of an adopted kernel.

## Judge-image confirmation of the launch-bounds rule (does not block the lab)

`dev/tools/setmaxnreg_check.sh` on local CUDA 13.4: ptxas keeps `SETMAXREG` iff the kernel has `__launch_bounds__(threads, minBlocks)`. Without launch bounds it prints C7508 and exits rc 0. `--use_fast_math` changes nothing.

Both v18 kernels that use `setmaxnreg` declare that form of launch bounds. Local sm_90a cubins (nvcc 13.4, plain and `--use_fast_math`) keep `USETMAXREG` at the designed counts:

- wide2 `ss_gemm` PLAIN false: alloc 224, dealloc 32. PLAIN true: alloc 192, dealloc 64. Bounds `(256, 1)`.
- v10 `projection` PROD=1: alloc 224, dealloc 40. Bounds `((WG+PROD)*128, 1)`.

Our r12 body has no `setmaxnreg`. Details in NOTES section 6.1.

Optional, one minute, not on the critical path:

```bash
bash h200/remote_dev.sh run okc-h200 --timeout 2m -- bash dev/tools/setmaxnreg_check.sh
```

That confirms the judge image's ptxas, which may not be 13.4. Record `nvcc --version` if it is printed. Do not wait for it before the lab check.

## Not this lane

`dev/r13_tma_probe/` is a separate probe (TMA vs LDG on our 12-bit planes). Local 5070 Ti numbers are bandwidth-saturated and are not evidence. Read its H200 log if one appears. Do not wait, and do not fold it into this hybrid.
