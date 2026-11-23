# Exact appended I4 codec + LOCAL sm_120 descriptor32, under the installed judge environment (2026-11-01)

**Status:** MEASURED local coverage on `LOCALsm120 + .venv-judge torch 2.14.1+cu130`. No H200
binary/path/resource/timing evidence, no BOARD case, no admission, no speed claim. Packet:
`dev/research/problem_owners_2026-10-31/bf16/local_exact_codec_judge_env_v1/` (README + `results/`).

## Why this packet exists

`dev/kb/local_bf16_precheck_20261101.md` measured `_lsk_pack`/`_lskc_*` from the **original BOARD
prefix**. The successor candidate calls the **appended** `_i4_codec_*` instead, so the old result
was not coverage of the code that ships. This run closes that source-scope gap and does it under
the torch build the judge profiles show, not the old `.venv` (2.11.0+cu128).

## Measured

1. **Exact `_i4_codec_pack` on the full pooler `[4096,8192]`** (candidate sha 8263338d…, five
   helpers + `_i4_codec_SIGN_POS` cut out by AST, source slice sha a16b7755…, zero unresolved
   globals, no `_lsk*` reference): `base=54`, 4 754 escapes (1.42e-4), payload
   `[32,128,8,3,32,16]` uint8 = 50 331 648 B = **1.5 B/element (75 % of raw)**, sidecar
   `[32,4,8,64]` uint32 = 262 144 B, `roundtrip_exact=True` over 33 554 432 elements, pack 0.222 s,
   peak 224 MiB.
2. **Independent re-decode of the returned artefacts** (payload + `base` + `SIGN_POS` + the escape
   records read out of the returned sidecar): **0 wrong BF16 bits over all 32 tiles**. All 1024
   sidecars re-validate through the source's own `_i4_codec_validate_sidecar`.
3. **Capacity boundary is exactly 64 per (rank, warp)**, in two places, both real source:
   `_i4_codec_admit` admits 64 and raises `unsupported_i4_capacity_no_fallback` at 65; a full-extent
   crafted GPU input with 65 escapes in one group makes the packer raise
   `unsupported_i4_capacity_no_truncation`, while the 64-escape twin is admitted and round-trips
   exactly. Real bank maximum is **13** (tile 26, rank 0, warp 4), so the real bank never comes
   near the cap.
4. **Descriptor32 on the existing LOCAL sm_120 `.so`** (sha eee3d0ff…, **not** rebuilt) under
   torch 2.14.1+cu130: imports, `native_identity` pinned, prospective bank **731002**,
   descriptor32 primary `metadata_words=5043` no fallback, **PASS 1.192e-06** (worst row 5.604e-06,
   probe rows exact), fixed32 PASS, NaN-poisoned capture does not execute, 3/3 replays PASS,
   changed-in-place new input PASS 1.416e-05, fresh tensor at a different address → re-capture
   PASS. 17/17 gates with the **original** `reference.check_implementation`; exit 0.

## Two findings that change how the old packet should be read

- **The local bank is not the H200 bank, and it is not a torch-version artefact.** Local
  `generate_weights(seed=731004)` pooler sha256 is `40ead2e2…` under **both** 2.11.0+cu128 and
  2.14.1+cu130; the H200 stage hash is `78636df9…`. Same seed + same torch version + same hashing
  method, different GPU → different bits. Any bank-conditional number measured locally (escape
  counts, window base, per-group histogram) is local-bank-specific; codec logic/overflow/
  roundtrip statements are bank-independent.
- **The LOCAL descriptor32 `.so` links no libtorch at all** (`readelf -d`: `libcudart.so.13`,
  `libcuda.so.1`, `libstdc++`, `libgcc_s`, `libc`, `ld-linux`; its binding is pybind11 + raw
  pointers). So "it imports under torch 2.14" is a **cudart/driver/CPython-3.12-ABI** result, not
  a torch-2.11→2.14 torch-ABI handoff. Don't cite it as torch-ABI evidence.

## Do-not-retry / still blocked

- **No `load_inline`/`load` build was attempted and none is proven.** The old blocker was
  `cuda_ver.major != torch_cuda_version.major` (torch 2.11+cu128 vs toolkit 13.4). In
  `.venv-judge` torch is cu130 against toolkit 13.4, i.e. the majors now match, so that specific
  refusal would not apply — but this brief authorised no compiler, so "it can build" is untested
  and must not be claimed.
- **I4 native consumer is still H200-only by construction** (sm_90a `wgmma`/TMA, `i4_prepare`
  refuses `major!=9||minor!=0`). Unchanged, no local fallback credited.
- Bank 731004 at seed level is reproducible locally (same hash across two torch versions), so a
  local re-run of the codec will reproduce these numbers; do not re-derive them.
- My own harness bugs cost runs r1 (`torch` imported only inside `main`, used by a module-level
  helper) and r2 (`torch.unravel_index` takes no python int in 2.14). Cheap guard now in the
  packet: `--stage selftest` resolves every module-level function's globals against the file's own
  scope and rehearses the whole encode/decode analysis on CPU. Use it before any future GPU run of
  this script.

## REVISIT (needs H200, not local)

I4 native consumer path/numerics/timing, H200 bank identity, H200-compatible resource and image
attestation, descriptor32 cluster (`RED!=0`) path, multi-shape/stress and 2000-replay race
qualification, and whether an exact original `prepare()` fits 300 s.
