# M0e: reshaped serving patch, new self-test and sealed box plan (written 2026-11-05, `date -u` 21:46 UTC)

**Scope.** Local only. There was no box, no VM, no `okc` and no git write in the project repo; a scratch git repository
under `/tmp` was used to produce the diff. No GPU execution happened.

**Unchanged:** `serving/release_m0d_20261104/` (patch `d3dc7926`, module `36e9d2b9`), every sealed file, every old seal
(gate `PINS_v3` / `MD5SUMS_v3` still verify).

**Only existing file changed:** `serving/tools/check_patch.py`.

**Labels:** MEASURED = named file or command. CLAIMED = estimate with its basis.

## 1. The patch

| item | value |
|---|---|
| `patch.diff` md5 / sha256 | `9e74599126d94fee9a000ff19b72415e` / `fab18608...dbef1a8` |
| size | 243,246 B = 59.4 % of 409,600 (MEASURED, `check_patch.py`: CLEAN) |
| lines | +4,743 / -0 in 14 files; longest added line 367 characters (a CUDA line) |
| applies to `a55ab7d5` | yes, with `git apply --whitespace=error-all` (`tests/make_tree.sh`) |
| device code | **byte-identical to M0d** (`tests/out/device_code_proof.json`: IDENTICAL) |

**The device-code proof** (`tests/out/device_code_proof.json`):
- assembled CUDA SHA256 `2db4a3d2...ec527`, which is Sol's value, recomputed;
- C++ text equal;
- equal define tuples for all three scale families;
- every `load_inline` keyword equal for all 6 builds (name, both sources, functions, CUDA flags, verbose);
- equal build-child text and PDL setting.

**Lines by file (MEASURED, `tests/out/line_counts.json`):**

| file | added | role |
|---|---:|---|
| `srt/layers/moe/muse_spark_wgs/__init__.py` | 80 | retained license / NOTICE / changes, package docstring |
| `.../admission.py` | 388 | preconditions, fault policy, prepare flow, per-rank summary |
| `.../build.py` | 222 | source assembly, defines, bounded child build and import (standalone: stdlib + torch) |
| `.../packing.py` | 357 | lossless bank layout and its independent inverse |
| `.../runner.py` | 144 | FastMoe, shared scratch, chunked forward |
| `.../selftest.py` | 407 | FP64 reference, statistics, the load-time checks |
| `.../csrc/wgs_prologue.cuh` | 982 | CUDA part 1: config, types, routing prologue, epilogues, skinny path |
| `.../csrc/wgs_pipelines.cuh` | 1,534 | part 2: fat units, wgmma wrappers, WGS stream-K pipelines |
| `.../csrc/wgs_kernel.cuh` | 438 | part 3: the fused cooperative kernel |
| `.../csrc/wgs_launch.cu` | 126 | part 4: host launcher, extension entry points |
| `.../csrc/wgs_api.h` | 9 | the declarations `load_inline` binds |
| `srt/layers/quantization/muse_spark_nvfp4_moe.py` | 37 | the hook with caller-side protection; restore refusal |
| `srt/layers/muse_spark_fp4_moe.py` | 16 | `fast_moe` dispatch; Marlin layer count |
| `srt/environ.py` | 3 | the master kill switch only |

The csrc files carry 27 header lines (license pointer, part number) that are not compiled.

**Against M0d (MEASURED):**

| | M0d | M0e |
|---|---|---|
| added lines | +4,218 | +4,743 |
| host Python lines | 1,114 | 1,598 |
| of which code | 665 | 1,160 |
| self-test functions | 144 lines | 302 lines |

The growth comes from ruff's 88-column formatting, the independent inverse (about 100 lines) and the new checks. **M0e is
larger, not smaller.** The production check set is 6 checks, not the old design's 8.

## 2. Rules (snapshot `serving/organizer_snapshot_20261105/`, read as data)

| rule | status | evidence |
|---|---|---|
| unified diff vs `a55ab7d5`, only `python/sglang/` | MET | `make_tree.sh` applies it; J8 |
| only `.py .cu .cuh .h .hpp .c .cc .cpp .json` | MET | `.py`, `.cu`, `.cuh`, `.h` |
| nothing under `srt/model_loader/` | MET | J8 |
| no rename, mode change, binary | MET | J8 |
| at most 409,600 B | MET | 243,246 B |
| no added line over 400 characters | MET | 367 |
| forbidden words | MET | `check_patch.py` CLEAN |
| prebuilt sgl-kernel not rebuilt | MET | own readable source through `load_inline` |
| readable source; nothing prebuilt, encoded or obfuscated | MET | plain `.cuh` / `.cu`; the builder only strips a plain-text header and joins the parts |
| 8 routed experts, 2,048 window, every norm | MET in source | device code unchanged; post-expert norm fused, guarded |
| parameter names and shapes SGLang registers; repack after load allowed | MET in source | `create_weights` unchanged; the banks become non-persistent buffers of the layer |
| BF16 activations where stock is BF16; FP8 KV | MET in source | unchanged device code |
| DFlash untouched | MET | not touched |
| output agreement with stock, 220 tokens, TTFT at most 2x | **UNKNOWN** | needs a serving run |
| a reviewable PR; no workload or load-level special-casing; does not break other models or GPUs; not sprawling | **UNKNOWN (organizer and maintainer judgment)** | improved: real CUDA files, split host, dead code and history removed, refusal on other GPUs and EP layouts. **Still at risk:** `SMALL_T = (4, 32)` kept and unjustified; fitted CUDA tables; +4,743 lines; no registered tests in the diff (the path rule forbids `test/`) |
| Apache-2.0, attribution | MET | the M0d NOTICE and attribution lines retained verbatim (J4); change list extended |

## 3. Reviewer findings and what was done

**Mergeability, Sol and Kimi (NEEDS RESHAPE):**

| finding | handling |
|---|---|
| self-test rejects real layers (9 / 32) | **fixed in design**: block and mixed gates replace the row gates. Small-build bounds come from Part A on the box; until then `SMALL_BLOCK_BOUNDS = None` and every layer keeps stock |
| monolith, embedded CUDA, no separation | **fixed in part**: 5 real csrc files (largest 1,534 lines) and 5 host modules (quantization hook / packing / admission / build + runner / self-test). The kernel is not under `kernels/ops`, and the common JIT is not used (later stage) |
| no upstream tests | **cannot be done in this diff** (the path rule). CPU fixtures and offline scripts sit outside the patch; an upstream companion PR is needed |
| import and `Timer.start` escape the fallback; docstring wrong | **fixed**: the caller protects import and call; the timer's construction and start are protected; docstring and fault policy match (F1, F2, F12 to F14) |
| weight lifecycle: plain object, no restore or update contract | **fixed**: non-persistent buffers (no copy, same pointers, G1); `_derived_weight_cache_error` (G2); `restore_weights_before_loading` refuses fast layers (G3) |
| shared per-device scratch, private globals | **accepted with reason**: the scratch is per device and modes that could run two forwards are refused (as M0d). Globals reduced to `_SHARED`, `_GIVE_UP`, `_MIXED_PASSED`, `_LEDGER`, `_EXTS` / `_LOADED` |
| dead helpers, overwritten TINY / TINY2 / MID, unused constants, `ALT_SRCS`, board history, generator paths, `_VARIANT`, trailing whitespace | **fixed** (J2, J3). `_ext` kept (the child calls it). The extension-name prefix `sgl_msfm_m0d` is kept on purpose: it is compiled into the module (`TORCH_EXTENSION_NAME`) |
| two `EAGER_DONE_A*` env knobs | **removed**; defaults kept, so the define tuples are unchanged (proof) |
| fallback inventory not readable | **fixed**: one summary line per rank after the last experts layer (fast / stock counts and reasons, F15) |
| `_SMALL_T` from a board decode file | **kept**, with a truthful comment ("no serving measurement backs them yet"); **open** for the later stage |
| 609 inactive CUDA lines, `OKC_*` / `okc::` names, fitted tables, custom JIT | **left for the later stage** (GPU code or build inputs, section 6) |
| `check_patch.py` 720 KB | **fixed**: 409,600; self-test covers 409,600 ok, 409,601 fail and the 424,365-byte interval |
| `RULES_CHECK.md` stale | superseded by section 2 of this report (not edited: frozen) |
| `os._exit(70)` on a hang | **kept, deliberately**: a device hang is a poisoned state, so fail loudly |

**Design, Sol and Kimi (BUILD AFTER CHANGES):**

| finding | handling |
|---|---|
| no semantic check of mixed routes, slots or chunk handoffs | **fixed**: one loose mixed-route check per build pair per process (T784, every slot, main -> main -> small); bound 2^-4 from first principles. Negative controls: dropped second local route (required), weight pairing, non-neighbor swap (D2 to D4) |
| blind spot wider than stated | **stated openly** (`DESIGN_m0e_selftest.md` section 4, MEASURED): four steps on one row's largest channel and balanced one-step errors pass; Yannic's decision 3 accepts this |
| blanket safe-fallback promise | **fixed**: fault policy, fault injection F4 to F10 |
| X1 overclaims | **narrowed** to what it proves; independent tables checked (B1); run before and after the kernel calls |
| X2 hard-coded values | **fixed**: rank, size, offset and global count derived from the EP group and the layer (H1 to H7) |
| X3 adjacency, X5 tautological, X6 home-made checksum, X8 two calls | **moved offline** (`offline/qualify_offline.py`); no checksum claim remains |
| X4 wrong dtype path | **fixed**: stock's own finalize, FP32 torch path, BF16 weight; zero, sub-eps, sparse, two-slot and dead-slot rows (E1 to E3) |
| empty-route check only on the small build | **fixed**: T8 (small) and T40 (main) |
| fail closed on nonfinite values | **fixed** (C4, D6) |
| width / NTT coverage, independent global-scale reference, device-decode answers | **moved offline** (written, NOT RUN) |
| path-specific calibration; Part A before Part B; failure rule | **fixed in the plan**: hashed artifact; Part B refuses a mismatch; NOT SEPARABLE stops |
| 20 pairs is a smoke test | **labelled so** everywhere (13.9 %) |
| new sealed packet, warm-up, fresh results dir, path checks, scorer on fabricated results | **done** (PREREG_m0e, PINS, MD5SUMS; scorer 25 / 25) |
| agreement-probe precondition | **dropped** per T3, because the probe cannot run before 2026-11-10; PREREG section 4 says what that gives up |

## 4. Evidence (all MEASURED, CPU, this PC)

| run | result | log |
|---|---|---|
| device-code proof | IDENTICAL (6 / 6 builds) | `tests/out/device_code_proof.json` |
| CPU fixtures (packing incl. two full 32-expert banks and mutants, statistics replay, known passes, norm, EP, fault injection, lifecycle, static) | **78 / 78** in 84 s | `tests/out/fixtures_cpu.log`, `.json` |
| scorer on fabricated results (25 outcome classes) | **25 / 25** | `tests/out/fixtures_scorer.log` |
| probe plumbing dry run (stand-in FP32 kernel) | OK: path check, 10 / 10 defects caught, mixed mutants caught | `tests/out/dryrun_probe_cpu.log`, `.json` |
| `check_patch.py --selftest` | PASS | (command output) |
| style | `ruff format` + `ruff check` (F401, F821, F823, UP037, isort rules), ruff **0.16.8** (an existing binary; the pinned hook is 0.15.1) | |

**Not run:**
- clang-format: disabled by the `// clang-format off` header line, because it would rewrite the device text;
- codespell;
- the rest of pre-commit.

## 5. Box plan (sealed, NOT run)

**Seals:**

| file | md5 |
|---|---|
| `PREREG_m0e.md` | `58936cc66a758e6f051b2ee80c6f1ba8` |
| `PINS_m0e.md5` | `cdc3159e00e2ab93dca8d39631b91776` (18 inputs) |
| `MD5SUMS_m0e` | `2cbaffd84b4c8784012c7602b84cf660` (27 files; excludes `tests/out/` and this report) |

**Contents:**
- `box/run_m0e.sh`: derived from the gate launcher; pins first; fresh results dir; the patched tree pinned; the
  container's CUDA SHA256 checked.
- `box/m0e_probe.py`: warm-up, Part A, Part B; hard path checks of both builds by launch counts.
- `box/m0e_score.py`: fail closed.
- `box/operator/`: the session derived from gate start 2 with 15 changed lines, preflight, sampler, sync list, pin-check
  template, `SESSION_DIFF.md`.
- `manifest/`: 24 items, 21.74 GB.

**Budget (PREREG section 5):**
- expected about 8.6 GPU-min (CLAIMED);
- worst case 20.0 (normal path) or about 22.5 (fuse);
- 11.72 + 20.0 = 31.72 of 45. **It fits.**

**What it does not authorize:** a start. That needs Yannic's yes plus reviews of the exact packet.

## 6. Not done with GPU code byte-identical (later stage, each needs Yannic's yes)

| item | measured size |
|---|---|
| prune CUDA inactive in every shipped build | 609 of 2,338 code lines (1,729 active in the union); preprocessor only, reproduces Sol |
| rename `OKC_*` / `okc::` / `okc_run` | 330 lines; 66 distinct `OKC_` macros |
| move to `kernels/jit` / `load_jit` (drops the bespoke child build) | `build.py` 222 lines, of which `_child_build` 36, `_import_built` 19, `load_kernel` 8, `_ext` 20, `_CHILD_SRC` 8 |
| extension-name prefix `sgl_msfm_m0d` | part of the compiled module name; renaming changes the build directory and `TORCH_EXTENSION_NAME` |
| standalone headers instead of four fragments of one translation unit | the namespace opens in part 1 and closes in part 3 |
| CUDA comment cleanup (tuner provenance `OKC_WGSA` / `WGSB`, the dead `OKC_WGSX` debug branch) and clang-format | changes the device text |
| `SMALL_T` second scheduling build: justify or drop | behaviour change, needs serving A/B |

## 7. Unknown

**Nothing of the new host code has run on a GPU.** Unmeasured:
- the inverse's GPU time;
- admission seconds;
- real small-build bounds;
- whether Part A separates;
- the false-fallback rate;
- whether the mixed-check margins hold on real weights.

**Also unknown:**
- token agreement, the 220-token property, TTFT;
- the 60-layer x 8-rank startup;
- the maintainers' and organizers' judgment.

**Open decisions for T3 / Yannic:**
1. a third start for Part A / B;
2. keep the fast path default-on (as M0d) or make it opt-in for an upstream PR;
3. whether the later-stage GPU-code items are worth their requalification;
4. the upstream test-companion PR.
