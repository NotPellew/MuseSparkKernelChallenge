# M10 probe on the H200 — the exact command

Run from the **repo root** (`/home/yannic/Documents/Repos/MuseSparkKernelChallenge`).

```bash
# 1. push the new folder to the VM's repo copy (no --delete, so it cannot touch other agents' files)
bash h200/remote_dev.sh sync okc-h200 problems/moe_w4a16/m10_probe

# 2. the measurement, as a queue job (exclusive: it is a timing run)
bash h200/remote_dev.sh queue okc-h200 --timeout 25m --label m10-probe -- \
  python3 problems/moe_w4a16/m10_probe/m10_probe.py

# 3. pick it up
bash h200/remote_dev.sh wait okc-h200 <job id>      # job id printed by step 2 (NNNN-m10-probe)
bash h200/remote_dev.sh log okc-h200 <job id> --tail 0
```

Optional, keeps the nvcc build off the GPU lock (the extension lands in the container's
`/okc_cache/torch_extensions`, so step 2 then reuses it):

```bash
bash h200/remote_dev.sh queue okc-h200 --cpu --timeout 10m --label m10-warm -- \
  python3 problems/moe_w4a16/m10_probe/m10_probe.py --compile-only
```

## Expected runtime

| stage | expected |
|---|---|
| nvcc build of the 24 kernel instantiations (fresh cache) | ~30–60 s (measured 30 s for sm_90 here) |
| judge generator, 256 experts (7.2 GB) | ~10 s |
| repack of the 32 local experts | ~1 s (0.7 s local) |
| fidelity check of the 256 B pipeline vs fp32 torch (bs16) | ~5–20 s |
| captures + 60 interleaved rounds × 13 graphs | ~5 s |
| **total** | **≈ 2–3 min**; the 25 m timeout is a guard against a cold container/cache |

Output is one table per bs plus the final `[m10] VERDICT ADOPT|DROP` line, all on stdout (so it is in the
job log). Nothing is written to disk.

If it has to be re-run for a second routing seed, add `--seed 424242`; a full second run costs the same
~2 min and reuses the build.
