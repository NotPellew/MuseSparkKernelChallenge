# r13 hybrid — review guide

Two reviewers. This file is the guide. The lab file is generated. Do not hand-edit it.

Lab file: `dev/r13_hybrid/cand_r13_hybrid_lab.py`
Lines: 8527. Bytes: 638342.
MD5: `2ec223d26646668b62ffded11375c62b`
SHA256: `2e5742c71f7eb25d01b7a78b86a0227ece58e0109b86d88cc9a8009ff67e0043`
Board row this starts from: `dev/r12/cand_r12_a.py` MD5 `fb6958060bac55180b4e5bd698186ef2`, scored job `9a6aabaa811e487f`, **1.3763×** (`score_us` 3509.87).

Frozen file: not generated. It is written only after a judge lab log adopts at least one shape.

## 1. What changed (numbered hunks)

All line numbers are in `cand_r13_hybrid_lab.py`.

1. **Lines 1–28. Comment-only header.** Line 1 is `# okc: problem=muse_bf16_proj`. Lines 8–28 are the full MIT notice as `#` comments (Copyright (c) 2026 Nathen Fernandes, permission text, AS IS). No statement sits before the module docstring.
2. **Lines 29–4835. Unchanged r12 body.** Byte-identical to `dev/r12/cand_r12_a.py` lines 2–4808. The module docstring starts at line 29. `from __future__ import annotations` is line 50 and is the first statement. Every r12 kernel, the TUNE/LAB flags (left false), `_graph_time`, and the r12 `prepare` / `kernel_fn` live here. Verified this session: `lab[28:28+4807] == cand[1:]`.
3. **Lines 4837–4848. Hybrid banner and private imports.** `base64`, `hashlib`, `zlib`, aliased so they do not collide with r12 names.
4. **Lines 4850–4856. Lab switches.** `HYBRID_LAB = True`. `HYBRID_ADOPT = ()`. Adopt bar `_HYB_RATIO = 0.97`. Prepare deadline `_HYB_DEADLINE = 260.0` seconds from the start of our prepare. `_HYB_SHAPES` is the 30 scored shapes, largest published cross-run gap first (section 5).
5. **Lines 4858–4878. Second copy of the MIT notice**, stored in `_HYB_LICENSE`. It is a string, not executed.
6. **Lines 4880–8198. `_HYB_V18_B64`.** zlib + base64 of the exact v18 `submission.py` bytes. Pinned sha256 `111630ff363e5988ca57f28434a2e1a7e9c1d524079c64727b52c6aa287dcb44`. Commit `_HYB_COMMIT = 86aff75e6aca72511bf9b41b6dc190bf1e763373`.
7. **Lines 8199–8200. Captures.** `_hyb_prepare_ours = prepare` and `_hyb_kernel_ours = kernel_fn` bind the r12 functions before the redefinitions below.
8. **Lines 8203–8210. `_hyb_load`.** Decompress, check sha256, `exec` into a private namespace `{__name__: nathen_v18}`. v18's own final `prepare` and `kernel_fn` are the entry points. No function is renamed or spliced.
9. **Lines 8213–8358. Checks and timing.** `_hyb_ref` is FP64 `x @ W.T`. `_hyb_err` masks positions where `abs(ref)` exceeds the output dtype max (a correct kernel returns nonfinite there), passes a tiny comparable norm (`rn < 1e-4`), and uses the router 0.01% bar only when `tight=True`. Spike / dense4k / tiny use the 1% bar. `_hyb_poison` captures a graph, fills the output with NaN, replays, and compares. `_hyb_paired` is interleaved cold-L2 CUDA-graph medians (512 MiB flush, order swapped each rep). `_hyb_net_ratio` subtracts one empty-graph median. `_hyb_skip_reason` skips v18 when `OKC_HYB_SKIP=1`, or when the device is not compute capability 9 and `OKC_HYB_FORCE` is unset.
10. **Lines 8364–8465. `_hyb_screen`.** One shape at a time. In frozen mode a shape outside `HYBRID_ADOPT` is skipped before any print. Lab path: 7 paired reps, then 15 more when the first net ratio is `<= 1.0`. Adopt only when the net ratio is `<= 0.97`, synthetic and wide inputs pass the tight check, spike / dense4k / tiny stay finite where the reference fits, and both the synthetic-x poison (tight) and the spike poison (1% bar) pass. A CUDA failure synchronizes; a failed sync stops the screen and leaves the rest on our route. Deadline drops the unmeasured tail to our route.
11. **Lines 8468–8516. Live `prepare`.** Calls our prepare first. Skips v18 on the skip reason, or when our prepare already used more than 220 s. Otherwise clones the weights, loads v18, runs v18 prepare, then the screen. On any exception the adopt list is cleared and `[hyb] v18 arm failed` is printed. Always prints `[hyb-sum] adopt=<list or -> n=k/30 ours_s= v18_s= prep= lab=`.
12. **Lines 8519–8527. Live `kernel_fn`.** If `(layer, m)` is in `state["hyb_m"]` and `x` is CUDA, BF16, contiguous, and 16-byte aligned, call v18's `kernel_fn` with v18's state. Every other call goes to `_hyb_kernel_ours`.

Untouched shapes stay on the r12 kernel. The only behavior change for them is that `prepare` and `kernel_fn` are the wrappers in hunks 11 and 12, and with an empty adopt map the wrapper calls the captured r12 functions.

## 2. Provenance and license

- Source repo: https://github.com/NathenFernandes/muse-bf16-proj
- Branch: `solution`
- Commit: `86aff75e6aca72511bf9b41b6dc190bf1e763373` (v18)
- License: MIT. Copyright (c) 2026 Nathen Fernandes. Full notice in hunks 1 and 5, and in the upstream `LICENSE`.
- What was taken: the whole stacked `prepare` and `kernel_fn` (WGMMA, TMA, cluster reductions, lossless BF16 packing, pinned cuBLASLt, and the historical fallthrough those entry points still call). The blob is the original file bytes, not a rewritten subset.
- Where the clone lives: `/home/yannic/okc_ext/muse-bf16-proj`, outside this repo. The generator reads it. The submission does not import that path. The only execution of v18 Python is `exec` of the pinned blob inside our prepare, in the private namespace.
- Policy: `dev/kb/README.md` public-code rule (MIT, attribute, same gates). No `okc submit`. No output cache, no work outside the timed call, no harness read, no network.

Static read of v18 found no `lru_cache` / `@cache` output cache, no `.item()` in the kernel path, and no `clock64`. `.cpu()` calls are prepare-only histograms. `torch.cuda.synchronize` and the prepare thread pool are prepare-only. v18 already passed the judge with that prepare. Nothing that looks like a cache was kept as a new behavior; the blob is unmodified.

## 3. What to check

- Header is comments only, so the future import stays the first statement (line 50).
- Hunk 2 matches `cand_r12_a.py` from line 2 to the end. A diff there is a generator bug.
- Blob roundtrip: decompress `_HYB_V18_B64`, sha256 equals `111630ff363e5988ca57f28434a2e1a7e9c1d524079c64727b52c6aa287dcb44`, and that digest matches `submission.py` at the pinned commit.
- Adopt rule is paired net ratio `<= 0.97` plus numerics plus the extreme-input guard plus the NaN-poison replay. A published cross-run ratio is not an adopt.
- Shapes left off the adopt list call `_hyb_kernel_ours` only.
- Weights are cloned before v18 prepare, so v18 cannot mutate our tensors.
- `fork_state` is still the r12 shallow copy. v18's workspace is shared if two calls overlap. The judge times one shape at a time. This is an open risk, not a change to our fallback.
- File stays under 900000 bytes (638342 now). The 1 MB figure is v18's own README, not a literal found in the `okc` binary.
- Judge nvcc is strict about brace-init casts. We did not edit v18's CUDA, so that risk is the same one v18 already shipped.
- Fast-math and `setmaxnreg`: section 6. Do not "fix" v18 PTX from the forum note. Do not add `--use_fast_math` to the shipped blob or to our `load_inline` flags. Baking the flag in would change the binary that scored 1.5186× if the judge does not inject it.

## 4. How to regenerate

```bash
python3 dev/r13_hybrid/gen_hybrid.py --mode lab
python3 dev/r13_hybrid/gen_hybrid.py --mode frozen --from-log <judge log with the last [hyb-sum]>
python3 dev/r13_hybrid/gen_hybrid.py --mode frozen --adopt qkv_gate:1,pooler:32
```

Lab mode refuses `--adopt` and `--from-log`. Frozen mode parses the last `[hyb-sum] adopt=` line (`-` means empty) and requires every adopted pair to be one of the 30 scored shapes. The generator `compile()`s v18 and the hybrid, checks the zlib roundtrip, and refuses an output above 900000 bytes or a file whose future-import count is not 1.

Local correctness gate (caller holds the GPU lock; the script sets `OKC_HYB_SKIP=1` so sm_120 does not load wgmma cubins):

```bash
OKC_MEM=8G dev/gpurun timeout 2400 bash dev/r13_hybrid/gate_local.sh
```

Logs: `dev/r13_hybrid/logs/{gate,replay,stress,fastmath}.log`.

## 5. Published cross-run gap (not the adopt decision)

Ours: `dev/r12/profiles/cand_r12_a.9a6aabaa811e487f.txt` "yours" column, two decimals.
v18: `/home/yannic/okc_ext/muse-bf16-proj/results/v18_shapes.csv` `solution_us`.
v18 is faster on 29/30 shapes. We win unpooler m=128 (18.89 vs 19.37, ratio 1.026). Sum of the positive gaps is 28.96 µs on these rounded ours times. Different nodes, so this is a map of where to spend prepare time. The in-prepare paired lab decides.

| gap µs | layer | m | ours | v18 | v18/ours |
|---:|---|---:|---:|---:|---:|
| 2.50 | qkv_gate | 256 | 19.59 | 17.09 | 0.872 |
| 2.22 | pooler | 32 | 18.35 | 16.13 | 0.879 |
| 1.77 | qkv_gate | 128 | 15.76 | 13.99 | 0.887 |
| 1.64 | unpooler | 32 | 17.24 | 15.60 | 0.905 |
| 1.57 | unpooler | 16 | 15.31 | 13.74 | 0.897 |
| 1.57 | pooler | 1 | 14.86 | 13.29 | 0.895 |
| 1.54 | pooler | 16 | 15.52 | 13.98 | 0.901 |
| 1.41 | pooler | 8 | 15.02 | 13.61 | 0.906 |
| 1.29 | qkv_gate | 16 | 11.54 | 10.25 | 0.889 |
| 1.11 | unpooler | 1 | 4.83 | 3.72 | 0.771 |
| 1.09 | router | 16 | 5.32 | 4.23 | 0.795 |
| 1.07 | qkv_gate | 1 | 10.41 | 9.34 | 0.897 |
| 1.02 | o | 1 | 6.12 | 5.10 | 0.834 |
| 1.01 | router | 128 | 7.20 | 6.19 | 0.860 |
| 0.98 | router | 1 | 4.92 | 3.94 | 0.801 |
| 0.91 | qkv_gate | 8 | 10.60 | 9.69 | 0.914 |
| 0.80 | o | 16 | 6.28 | 5.48 | 0.872 |
| 0.77 | qkv_gate | 32 | 12.93 | 12.16 | 0.941 |
| 0.66 | router | 32 | 5.70 | 5.04 | 0.885 |
| 0.54 | unpooler | 8 | 4.82 | 4.28 | 0.888 |
| 0.52 | unpooler | 256 | 23.84 | 23.32 | 0.978 |
| 0.51 | router | 8 | 4.85 | 4.34 | 0.895 |
| 0.47 | o | 128 | 7.36 | 6.89 | 0.936 |
| 0.43 | o | 8 | 5.93 | 5.50 | 0.927 |
| 0.41 | pooler | 256 | 24.60 | 24.19 | 0.983 |
| 0.36 | o | 32 | 6.17 | 5.81 | 0.941 |
| 0.36 | pooler | 128 | 20.85 | 20.49 | 0.983 |
| 0.26 | router | 256 | 8.70 | 8.44 | 0.970 |
| 0.20 | o | 256 | 9.18 | 8.98 | 0.978 |
| -0.48 | unpooler | 128 | 18.89 | 19.37 | 1.026 |

Rows at or above 0.97 on this cross-run view (unpooler 256, pooler 256, pooler 128, router 256, o 256, unpooler 128) are last in the lab order. Expect many of them to stay on our route once the measurement is paired. Empty-graph subtraction makes short-kernel ratios closer to 1, which makes the 0.97 bar harder to clear. That is intentional.

v18's live small-m overrides are a minority of the win. `run_v18` handles `(qkv_gate, 1)`. Bundle and candidate fallthrough cover the other scored shapes, including `wide2` (`setmaxnreg` + WGMMA) when `64 < m <= 256` and nothing earlier returns. A pure SGLang fallback is slower than our kernels on every scored shape, so the 0.97 bar will not adopt it.

## 6. Toolchain checks (forum posts, checked, not trusted)

Sources named by the orchestrator: `dev/research/PUBLIC_RECIPE_beam_discussion_2026-10-27.md`, guild t/37, also `dev/kb/infra.md`. Single-source. Measured here before any route change.

### 6.1 `setmaxnreg` is a launch-bounds rule

Verified locally with CUDA 13.4 by `dev/tools/setmaxnreg_check.sh` (not a judge-only quirk): ptxas keeps `SETMAXREG` when the kernel declares `__launch_bounds__(threads, minBlocks)`, and drops it only when the kernel has no launch bounds. The drop prints info C7508 "`setmaxnreg` ignored; unable to determine register count at entry" and still exits rc 0. `--use_fast_math` does not change that.

Our r12 body (`cand_r12_a.py`, hunk 2) contains no `setmaxnreg`. Nothing on the fallback route depends on it.

v18 has `setmaxnreg` in exactly two CUDA blobs. Both kernels declare launch bounds with a min-blocks argument:

| kernel | blob | launch bounds | designed dec / inc |
|---|---|---|---|
| `ss_gemm` (wide2) | submission.py line 783 | `__launch_bounds__(256, 1)` | PLAIN false: 32 / 224. PLAIN true: 64 / 192 |
| `projection` (v10 tune) | submission.py line 2985 | `__launch_bounds__((WG+PROD)*128, 1)` | 40 / 224 |

Compiled those two translation units with nvcc 13.4 (`-cubin -O3 -std=c++20 -gencode=arch=compute_90a,code=sm_90a`), once plain and once with `--use_fast_math`. rc 0, no C7508. SASS of every instantiation contains `USETMAXREG`, and the immediates match the source:

- `ss_gemm<*, false>` (the `launch_ss` path): `TRY_ALLOC 0xe0` (224), `DEALLOC 0x20` (32). BN 64, 128, and 256.
- `ss_gemm<128, true>`: `TRY_ALLOC 0xc0` (192), `DEALLOC 0x40` (64).
- `projection<128,1,3,...,PROD=1>`: `TRY_ALLOC 0xe0` (224), `DEALLOC 0x28` (40).

Same immediates with `--use_fast_math`. The consumer register budget is the one the kernel was written for. v18 PTX was not edited. A judge-image rerun of `dev/tools/setmaxnreg_check.sh` is still listed in `H200_REQUESTS.md` as a one-minute confirmation, and it does not block the lab check.

### 6.2 `--use_fast_math`

v18's `load_inline` flags are `-O3`, sometimes `sm_90a` gencode and lineinfo. Zero `use_fast_math` in those flags. A count across the decompressed CUDA blobs found no `expf`, `__fdividef`, or `rsqrt`. Our r12 `load_inline` flags are also without `--use_fast_math`, and those routes must stay byte-identical, so their flags are untouched.

The flag was not baked into the shipped blob. The effect that can still apply, if the judge injects the flag, is flush-to-zero. Approx exp/div does not rewrite these kernels. The judge lab's spike / dense4k / tiny cases are the nonfinite-output test under the judge's real nvcc. Locally, `dev/r13_hybrid/fastmath_probe.py` compiles the same BF16 product (and, for information, a divide) with and without the flag. It always exits 0. The `[fm]` lines are the evidence. Denorm FTZ can miss 1% on the divide probe without saying a GEMM is illegal.

### 6.3 H200 ceilings

Judge H200s sustain about 1.70–1.79 GHz and 4.42–4.49 TB/s on bulk copies (guild t/5). Use those as ceilings. The spec sheet (4.8 TB/s and the spec clocks) is not the ceiling. This lab does not change a route from a roofline. Recorded so a later H200 read of an adopted kernel uses the sustained numbers.

## 7. Local gate

Command: `OKC_MEM=8G dev/gpurun timeout 2400 bash dev/r13_hybrid/gate_local.sh`. `OKC_HYB_SKIP=1`. Started 2026-10-27 21:48 UTC, finished 21:50 UTC.

| step | exit | evidence |
|---|---|---|
| gate_r5 --mock | 0 | 9 tests pass, nearby 260 cases 0 failed, graph 0 failed. `[hyb-sum] adopt=- n=0/30 ours_s=10`. Log `dev/r13_hybrid/logs/gate.log`. |
| replay_r11 --mock --force-frozen | 0 | `[replay] ALL OK (3s)`. `[hyb-sum] adopt=-`. Log `logs/replay.log`. |
| stress_local | 0 | 5 layers × 6 scored m × {spike at BF16 max, dense 4096, tiny}, graph replay after a NaN poison. `[stress] fails 0`. Every comparable position stayed finite. `[hyb-sum] adopt=-`. Log `logs/stress.log`. |
| fastmath_probe | 0 on rerun | First run exited 1: `load_inline` rejected integer `data_ptr()` values (wanted tensors). Probe fixed to pass tensors, module names `hyb_fm2_*`, rerun under the same GPU lock. `[fm] fails 0`. Product sums match with and without `--use_fast_math` (`|fast-plain|=0` on normal, denorm, and large). Divide gap on normal inputs is 1.3e-7. v18's blobs have no divide, so the product rows are the ones that apply. |

Fallback routes match cand_r12_a under the skip. v18 itself is not executed on sm_120.

## 8. Judge checks

Quota at the lab return: checks 10/20 used (10 left), scored 2/10 used (8 left). This lane has used one check. Cap for this lane: 3 before 00:00 UTC, then 4 until 12:00 UTC.

| id | file | kind | score | vs 1.3763 | prepare s | adopt |
|---|---|---|---|---|---|---|
| `6862af53d06441cf` | `cand_r13_hybrid_lab.py` | lab | **1.5153×** (3188.05 µs) | +0.139 | ours 103, v18 66, total 176 | 27/30 |
| `3e6185f471614511` | `cand_r13_hybrid_frozen.py` | exact | **1.5286×** (3160.29 µs) | +0.152 | ours 104, v18 66, total 176 | 27/30, none dropped |

Lab check `6862af53d06441cf` (cluster sfo3b, call `sfo3b:kc-6862af53d06441cf`): status ok, 9/9 tests, CI [1.493, 1.538]. Profile `dev/r13_hybrid/profiles/cand_r13_hybrid_lab.6862af53d06441cf.txt`. Log `dev/r13_hybrid/profiles/cand_r13_hybrid_lab.6862af53d06441cf.log`.

Adopted (paired net v18/ours ≤ 0.97, numerics ok, stress ok, poison ok):

| layer | m | ours µs | v18 µs | ratio |
|---|---:|---:|---:|---:|
| qkv_gate | 256 | 22.656 | 20.960 | 0.9038 |
| pooler | 32 | 21.664 | 19.520 | 0.8712 |
| qkv_gate | 128 | 19.264 | 17.120 | 0.8494 |
| unpooler | 32 | 20.288 | 19.232 | 0.9308 |
| unpooler | 16 | 19.040 | 17.248 | 0.8721 |
| pooler | 1 | 18.400 | 17.184 | 0.9091 |
| pooler | 16 | 18.656 | 17.024 | 0.8803 |
| pooler | 8 | 18.624 | 17.248 | 0.8988 |
| qkv_gate | 16 | 15.072 | 13.568 | 0.8503 |
| unpooler | 1 | 8.320 | 7.488 | 0.7476 |
| router | 16 | 8.544 | 7.776 | 0.7818 |
| qkv_gate | 1 | 13.568 | 12.864 | 0.9176 |
| o | 1 | 9.472 | 8.704 | 0.8273 |
| router | 128 | 11.136 | 9.760 | 0.7749 |
| router | 1 | 8.352 | 7.392 | 0.7115 |
| qkv_gate | 8 | 13.824 | 12.864 | 0.8909 |
| o | 16 | 9.312 | 9.088 | 0.9478 |
| qkv_gate | 32 | 16.416 | 15.328 | 0.9045 |
| router | 32 | 9.312 | 8.800 | 0.8806 |
| unpooler | 8 | 8.192 | 7.712 | 0.8485 |
| unpooler | 256 | 27.936 | 26.816 | 0.9511 |
| router | 8 | 8.448 | 7.744 | 0.7944 |
| o | 128 | 10.464 | 10.176 | 0.9471 |
| o | 8 | 9.344 | 8.512 | 0.8074 |
| o | 32 | 9.536 | 9.344 | 0.9574 |
| router | 256 | 12.352 | 11.552 | 0.8908 |
| o | 256 | 12.384 | 12.000 | 0.9478 |

Rejected, route stays r12 (numerics passed; ratio above 0.97, so poison was not required):

| layer | m | ours µs | v18 µs | ratio |
|---|---:|---:|---:|---:|
| pooler | 256 | 27.392 | 27.168 | 0.9900 |
| pooler | 128 | 23.968 | 23.680 | 0.9848 |
| unpooler | 128 | 22.048 | 22.112 | 1.0038 |

Frozen file: `dev/r13_hybrid/cand_r13_hybrid_frozen.py`. 8527 lines, 638762 bytes. MD5 `ff4ddc0f19ab57cd4e536f549a01ca25`. SHA256 `bdeaa73951442ac6a8f69d8ff6821bb740664e5b6d8163b59131d1f5f24f438d`. `HYBRID_LAB = False`. Same v18 sha. Cand body still byte-identical to `cand_r12_a.py` from line 2. Generated with `--mode frozen --from-log` of the lab log. The three rejected shapes are absent from `HYBRID_ADOPT`.

Exact check `3e6185f471614511` (cluster sfo3, call `kc-3e6185f471614511`): status ok, 9/9, CI [1.506, 1.552]. Profile `dev/r13_hybrid/profiles/cand_r13_hybrid_frozen.3e6185f471614511.txt`. The frozen re-stress kept every one of the 27 presets (`[hyb-sum] n=27/30 ... lab=0`). No shape fell back. Prepare 176 s again.

The two scores differ by about 0.9% on two clusters (sfo3b lab, sfo3 frozen) and their CIs overlap. Both clear the board 1.3763× by well more than the 1% noise bar. Public v18 is 1.5186×. These two checks sit in that band. They do not, by themselves, prove a ranking above that public number. Nothing was submitted. The board row is still `cand_r12_a.py` / `9a6aabaa811e487f`.

Lane checks used: 2. One pre-midnight slot left unused. No third check.

## 9. Open risks

- Not submitted. A human decides whether `cand_r13_hybrid_frozen.py` becomes the board file.
- The 1.5153× and 1.5286× draws are different clusters. Treat them as one result near public v18, not as a measured edge over 1.5186×.
- `fork_state` is still the r12 shallow copy. v18's workspace is shared if two calls of an adopted shape overlap. The judge times one shape at a time.
- `setmaxnreg` on the judge image was not re-run. On CUDA 13.4 both v18 kernels declare `__launch_bounds__(threads, minBlocks)` and their SASS contains `USETMAXREG` at the designed counts, with and without `--use_fast_math`. The scored profiles did not land on `ss_gemm` / the v10 `projection` kernel; v18's own dispatch picked other kernels for the adopted shapes.
- Whether the judge injects `--use_fast_math` is still unknown. The judge prepare ran the extreme-input guard and both checks passed 9/9, which is the measurement that matters for this file.
- `dev/r13_tma_probe` has no H200 result. Not on this result.
