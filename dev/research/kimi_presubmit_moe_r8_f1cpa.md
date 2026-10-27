# Independent second-opinion pre-submit review: `cand_r8_f1cpa.py`

**CLEAN** — no correctness, rules-compliance, or frozen-path blocker found in the exact file.

## Issues

None.

## Evidence

### PDL ordering is correct in source and in the exact sm_90 SASS

- K1 is launched without PDL (`problems/moe_w4a16/cand_r8_f1cpa.py:1694`), so normal stream ordering protects its fresh `x`/`ids` inputs. K2 and K3 use the PDL chain at `:1695-1696`.
- K2 performs routing and weight-ring setup before its wait, but does not enter `phase_loop`—and therefore does not load K1's `inter`—until after `griddep_wait` (`:922-925`; first `xc` loads at `:828-833`). This is valid work-before-dependency-wait, not a race.
- K3 reads only `ids`, `topw`, and the prepared BF16 norm weight before its wait. Every dependent `y` load uses `ld_dep_f4` after the wait (`:1060-1074`; helper at `:70-75`). Duplicate/non-local slots are predicated off and initialize to zero.
- Built the exact candidate for sm_90 with CUDA 13.4. `r8/sass_dep.py` reported `K3 hoisted y loads: 0`: for `moe_combine<true>`, 17 total 128-bit global loads (16 `y` plus one norm-weight load), zero before `ACQBULK`.
- I additionally inspected all 10 GEMM instantiations rather than only K3. None has a 128-bit global load before its first `ACQBULK`. In the bs128/256 K2 CPA instantiation, the pre-wait operations are routing and `LDGSTS` weight copies; `ACQBULK` is instruction 763 and the first `inter` `LDG.E.128` is instruction 853.

### The two-stage cp.async ring is coherent across tasks and tails

- The live bs128/256 choices are `dss=18`, hence CPA with two stages (`:1420-1431`, `:1460-1467`). Each stage copies 2 row blocks × (2048 B codes + 256 B scales), with aligned 16 B accesses (`:317-327`). Scale replication and the consume-side lane mapping agree (`:314-325`, `:340-350`).
- `cp.async.wait_group 1`, warp synchronization before and after shared reads, one commit group per stage, and empty tail groups preserve the two-stage ownership discipline (`:339-351`, `:469-485`). `NSS=8` is divisible by two, so slot phase also resets correctly at task boundaries. The final real issue advances the cursor to `my_nt` without decoding a nonexistent next task (`:330-336`).
- Device and host shared-memory layouts match, including per-warp ring offsets and the bs-dependent routing allocation (`:881-921`, `:1152-1159`). Per-bs occupancy is precomputed through bs1024 (`:1627-1636`, `:1899-1907`), so larger nearby shapes do not leave a host occupancy query in `kernel_fn`.

### Duplicate, empty, hot, and chunked routing cases pass

- Routing deliberately emits only the first slot for a repeated `(token, expert)` (`:180-239`); K3 credits all matching gate weights to that slot and disables later duplicates (`:1039-1054`). This matches the reference's single expert norm followed by accumulation of all matching route weights.
- Local eager tests passed 15/15 cases: bs1, 4, 8, 16, 32, 33, 40, 128 skewed, 128, 256, 257, 300, 512, 1024, and 1100. Relative L2 errors were approximately `2.5e-3`, well below `1.5e-2`.
- Fresh-input CUDA-graph tests passed 30/30 replays over those same shapes with two seeds each.
- The existing adversarial duplicate test passed at bs1/4/32/257. An additional 12 graph-replay cases passed: duplicate slots, every slot repeating one expert, one hot expert with all other experts empty, and wholly non-local batches at bs4/128/257/1025. Wholly non-local outputs were exactly zero.
- bs1100 and bs1025 exercise the independent 1024-token chunk path at `:1966-1972`; pair indices therefore remain within the `uint16_t` routing workspace.

### Weight precision and activation precision are compliant

- The live prepared norm weight remains BF16 (`:1812`), K3 enforces BF16 at its host boundary (`:1324-1335`), and `1+w` is formed in FP32 inside the kernel (`:675-680`, `:1056-1059`). The SGLang fallback also stores its effective norm weight as BF16 (`:1742`).
- The FP32 `nw` pointer in the old mega host wrapper (`:1287`) is unreachable in this frozen file: `MVARIANTS=[]` (`:1440`), the driver has no live mega call, and `FEATURES['FUSE']=0` (`:1415`). It is not FP32 weight storage in `prepare`.
- Packed codes and E4M3 scales are only rearranged/copied; the CPA ring dequantizes after shared-memory loads. Global scales stay FP32. Hidden states and SwiGLU intermediates are BF16, MMA/norm reductions use FP32, and the separate K2 `y` is FP32 (higher, not lower, precision than SGLang's BF16 intermediate).

### Frozen behavior and fallback selection are visible and correct

- `TUNE=False` (`:1411`, `:1979`); the tuning and graph-timing functions are absent. Import has no GPU work. `prepare` performs compilation, repacking, correctness self-tests, graph validation, and shape/device occupancy initialization only.
- A main self-test failure is caught by the outer prepare handler, logged with its reason, and selects SGLang or torch with another explicit log (`:1908-1918`). A bucket graph-validation failure logs the bucket and selects `fallback3` (`:1922-1949`); it is not a silent still-reported fused choice.
- I injected a bs128 validation failure locally. The expected warning was printed, `state['table'][128]` became `fallback3`, and the subsequent bs128 output passed against the reference. Forced `fallback3` also passed at bs128/256/1025; forced generic-scale selection passed at bs128/257.
- `kernel_fn` rebuilds routing from current inputs and allocates fresh `inter`, `y`, and `out` each call (`:1686-1697`, `:1952-1972`). No host synchronization, input-value-dependent host branch/allocation, reference import, timing patch, network, or harness access exists in the timed path.

Local execution was correctness-only on sm_120 through `dev/gpurun`; H200 performance was not re-measured. The dependency conclusions above use the exact file's sm_90 SASS, not the sm_120 schedule. No `okc` command was run, and the other reviewer's output was not read.
