# Local RTX 5070 Ti BF16 precheck (I4 codec + descriptor32 native), 2026-11-01

**Status:** MEASURED local coverage, no H200 claim, no BOARD claim. Full packet, receipts and
command logs: `dev/research/problem_owners_2026-10-31/bf16/local_gpu_precheck_v1/README.md`
and its `results/` (raw JSON + run logs).

## What was actually measured (RTX 5070 Ti, sm_120, torch 2.11.0+cu128, CUDA 13.4.92)

1. **I4 lossless BF16 packer (full pooler extent).** The exact candidate helpers
   (`_lsk_pack`, `_lskc_pack`, `_lskc_decode_mirror`, `_lskc_exc` + their constants) extracted
   **by AST** from `cand_i4_pooler128.py` (sha 8263338d…834a1), never imported. Bank
   `reference.generate_weights(seed=731004)`, pooler `[4096,8192]` bf16.
   - packs: `q=54`, `Wa=2^-19`, `nexc=4754` (1.42e-4), planes 50 331 648 B = 1.5 B/elem = 75 %
     of raw, pack 0.12 s, peak 1.39 GB.
   - **bit-exact roundtrip PASS** including escape scatter; the decode mirror differs from the
     original at exactly the 4754 escape positions.
   - escape tables at all real geometries: caps 13…92, all far under `LSKC_CAP_MAX=256`.
   - both source rejection paths exercised for real: exponent spread → `exceptions 9.36e-01`;
     304 escapes in one `(bn16,s1)` group → pack admits, `_lskc_exc` returns `None`.
2. **Copy/graph/profiler.** Poisoned `stage.copy_` destination survives capture untouched, 5/5
   replays correct, in-place source mutation seen, fresh-tensor rebind not seen (needs re-capture);
   profiler: replay shows 0 `aten::copy_` CPU events, 5 `cudaGraphLaunch`, 10 device `Memcpy DtoD`;
   capture region shows the `aten::copy_` + `cudaMemcpyAsync` call and no device memcpy.
3. **Descriptor32 o8 native on sm_120.** Same-source build of the pinned
   `generated/i2d32_o8.cu` (`47957fcf…f580`) + `binding.cpp` (`639d8b7c…66b`) with unique local
   module `i2d32_o8_local_sm120_v5` (sha `eee3d0ff…47cb`, private). Assembles for
   `compute_120/sm_120`: 0 spills, 44/57/58 regs (raw/fixed/descriptor), 24
   `HMMA.16816.F32.BF16`, no cluster/mbarrier code in the o8 instantiations (`S=1`, `RED=0`).
   Official adapter + pinned codec + `reference.check_implementation`, bank 731004, layer `o`,
   fresh m8 input: descriptor32 primary `metadata_words=5045`, **PASS rel-L2 2.321e-06**, probe rows
   exact; fixed32 diagnostic PASS; forced raw fallback PASS but declared `primary_valid=False`
   (no credit). Graph: NaN-poisoned output stays NaN through capture, 3/3 replays PASS, in-place
   new input PASS 1.430e-05, re-capture with fresh tensor PASS. Peak 642 MB.

## Do-not-retry / blocked on this box

- **`torch.utils.cpp_extension.load`/`load_inline` cannot build here**: installed torch is
  2.11.0+cu128 and the only toolkit is CUDA 13.4 → `_check_cuda_version` raises on the major
  mismatch. This blocks any reviewed recipe that goes through torch's builder, including the
  candidate's `_lsk_build()`. Do not "fix" with a version shim; the honest precheck for such
  recipes is a hand build of the same sources (as done for descriptor32) or H200.
- **I4 native consumer is H200-only by construction**: `_I4_CORE` is labelled
  "Source diagnostic only: sm_90a", uses `wgmma.mma_async`, `cp.async.bulk.tensor.2d`,
  `cp.async.bulk.shared::cluster.global`, `setmaxnreg`, and `i4_prepare` returns `-1` unless
  `prop.major==9 && prop.minor==0`. No sm120 run is possible without changing guards (forbidden).

## Still H200-only (smallest remaining observations)

1. I4 consumer path/numerics/timing at its real geometry.
2. Descriptor32 cluster (`RED!=0`) reduction, non-o8 shapes, stress, and the reviewed
   `load`-recipe binary identity / `driver_loaded_image_sha256`.
3. Any real BOARD-case correctness or timing.

Local PASS on sm_120 is not H200 binary, resource, numeric or timing evidence, and nothing here
changes the candidate's NOT_PROVEN gain status.
