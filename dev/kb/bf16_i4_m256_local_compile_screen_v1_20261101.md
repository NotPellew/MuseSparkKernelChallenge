# I4 M256 frozen source: bounded local compile-only screen (actual)

2026-11-01T20:44:26Z–20:44:51Z, ONE top-level `nvcc`. Packet:
`dev/research/problem_owners_2026-10-31/bf16/i4_m256_local_compile_screen_v1/` (README + `results/`).

## What was actually done

Frozen M256 candidate `84736934…`, core `44af3701…`, binding `7cf22a49…` (manifest `83196fba…`)
were re-hashed, the TU `_I4X_CORE + _I4X_BINDING` was extracted from the candidate with `ast`
(never imported or run), and its sha256 `4d4341b93ce7cfe4aa9b02fdfd3431f176128f87da30a2d4143ff9bf603d5edb`
equals the suffix of the frozen extension name `i4_m128_m256_cxx20_4d4341b93ce7cfe4`. The compile
edge was reconstructed by letting the **installed** judge torch (2.14.1+cu130, at
`/usr/local/cuda-13.4`, toolkit 13.4.92) emit its own ninja file, then running that exact `nvcc`
argv (28 args, C++20, `--generate-code=arch=compute_90a,code=sm_90a`) **once** through the actual
`dev/gpurun` GPU path with `OKC_NOLOCK` unset, both locks held, 8 GiB/no-swap, `MAX_JOBS=1`,
private DISK caches, `MemAvailable` read once inside the locks (19 044 156 kB), 180 s timeout.

## Result (MEASURED)

`rc=0`, 24.8 s, 2.86 GB peak RSS, object `d2f33ff8…`, single `sm_90a` fatbin, no sm_120 anywhere.
`cuobjdump -res-usage`: M128 feed/full **168** regs, M256 feed/full **168** regs, `finish` 16 (M128)
and 18 (M256); `LOCAL:0 STACK:0` everywhere; 0 `LDL`/`STL` in the SASS → **no spills**. So
`168×384 = 64 512 ≥ 64 512` satisfies the unchanged guard for all four consumer variants, with
**zero register headroom** (threshold `ceil(64512/384)=168` is also exactly ptxas's launch-bounds
cap `⌊65536/384⌋` rounded to 8). M256 MMA lowers to `HGMMA.64x256x16.F32.BF16` with `gdesc`
descriptors, 4 per iteration; the feed variants carry no MMA.

## Findings worth carrying forward

- The source's `setmaxnreg` 40/232 redistribution is **absent from the emitted SASS** (0
  `SETMAXNREG*`). Arithmetic still balances (`128×40 + 256×232 = 64 512 = 168×384`), so the
  168-register allocation covers the intended split; whether other judge-side toolkits keep the
  hint is UNKNOWN and unrun. Do **not** cite this as a perf or correctness statement.
- The 64 512 guard is satisfied only while ptxas spends the whole launch-bounds allowance. A
  toolkit that allocates ≤167 regs would make the source fall back to BOARD (`rc=-1`), so a
  judge-side register-count readback stays a real gate, not a formality.

## Do-not-retry / still blocked

Compile screen only. Runtime `cudaFuncGetAttributes`/occupancy (the real guard inputs), positive
residency at 180 288 B / 200 816 B dynamic SMEM, cubin load and `dlopen`, the `-shared` link and
libtorch/driver linkage, GPU execution, numerics, CUDA-graph capture, 2000-replay race stress,
timing, H200 equivalence and every BOARD/scored/serving claim remain **UNRUN**. Do not re-derive
the static numbers by rerunning `nvcc`; they are in `results/summary.json` (copied by script from
the raw dumps). One compile attempt was authorised and used exactly one; no source fix, flag
change, toolchain swap or retry was attempted or is implied.
