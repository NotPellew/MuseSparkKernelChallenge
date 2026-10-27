# Pre-submit review: cand_tune3_frozen.py (= submission.py)

Two passes, 2026-10-23:
- First pass: an earlier reviewer, killed by the host OOM at 18:43 UTC.
- Second pass (this file): a re-check after the restart, finished at about 19:05 UTC. Every finding from the first pass was re-run and confirmed, and new probes were added.

No okc checks were spent and no candidate file was edited.

File: cand_tune3_frozen.py, sha256 4abf1aef7255497e82d2699ea28b125f642b826fe775c37ad0c34e05796e344f. It is byte-identical to submission.py.

## Verdict: clean, OK to propose for submission
- Nothing a challenge reviewer would remove the run for.
- No correctness defect on any routing that top-k can produce.
- Two minor items below. Neither needs a new check.

## Check F1 b8e6315041e5495d (done)
- **Result:** passed, 5/5 tests, **1.589x [1.565, 1.613]**.
- **Per shape (µs, SGLang → ours):**

  | bs | SGLang | ours | speedup |
  |---|---|---|---|
  | 1 | 77.5 | 36.9 | 2.10x |
  | 16 | 191.6 | 133.0 | 1.44x |
  | 32 | 204.8 | 167.8 | 1.22x |
  | 8 | 142.5 | 88.8 | 1.60x |
  | 128 | 460.0 | 279.4 | 1.65x |
  | 256 | 620.0 | 375.5 | 1.65x |

- **Hash:** content_hash is 2169da6e...08f6. That is not the file's raw sha256.
  - I tried about 400 constructions: sha256, sha3, blake2 with problem, filename or JSON prefixes, first line stripped, and so on. None matched.
  - C3's hash (93b2da3a...) doesn't match its file either. The server hash scheme is unknown, so the hash can't prove byte identity.
- **Evidence that the checked file is this file:**
  - The file's mtime is 18:25:45 UTC, and the check was created at 18:28:42 UTC.
  - The check log shows `[build] variants=12`. The `[regs]` line lists exactly the 12 kernels in VARIANTS (10 from `_USED` plus 2 generic-scale).
  - The log has no `[tune]` or `[table]` lines, so TUNE was off.
  - The per-shape profile kernel template arguments match DEFAULTS. For example, bs256 runs `moe_gemm<8,1,2,4,1,true,1,false,true>` and `<8,2,2,2,1,false,2,false,false>`.

## Findings (severity, verified, file:line, fix)

1. **minor, verified: duplicate expert ids in one token's slots give a wrong output, which can be NaN.**
   - Where: cand_tune3_frozen.py:113-121 and 154-172 (`build_routing`), and 670-672 (`moe_combine`).
   - Cause: the per-expert token bitmask merges both slots of the same expert, so only the first slot's y row is written. `moe_combine` still reads the second slot's row, and that row was never written.
   - Measured: rel err 0.437 at bs4 and 0.509 at bs32. With NaN-filled `torch.empty` buffers (poison control in /tmp/moe_review2/poison_ctrl.py) the output contains NaN.
   - Not reachable: `generate_input` takes `topk` of distinct experts and applies a bijective `% 256` rotation. The judge and held-out data from that generator therefore never produce it.
   - Fix: none needed for this submission. For upstreaming, K3 could skip a slot whose expert repeats an earlier slot, with that slot's gate weight added to the first one. Alternatively, routing could keep one entry per (token, slot).
2. **minor, verified: dead tuning and benchmark code remains in the frozen file.**
   - Where:
     - `_graph_time` and `_graph_time_raw` at lines 1335-1364;
     - `_tune`, `_cands` and `XPF_SWEEP` at lines 1014 and 1506-1655;
     - the mega kernel source at 554-643 and its host plumbing.
   - None of it runs:
     - TUNE=False at lines 973 and 1657, and `_tune` is only called under `if TUNE:` at 1436.
     - `_graph_time` is only reachable from `_tune`.
     - MVARIANTS=[], so no mega kernel is instantiated, and `_fused`'s mega branch (v1<0) is never taken.
     - The judge log confirms: no `[tune]` output.
   - Even if it ran, it would only tune on synthetic inputs in prepare, which the rules allow.
   - Fix: optional cleanup at the next freeze. It is not worth a check by itself.

No other findings.

## Integrity / rules lens (whole file read line by line)
- **Imports:** hashlib, math, os, statistics, sys, time, typing, torch, `nvfp4.dequantize` (the judge's helper), torch `load_inline`, and tempfile.
  - sglang and sgl_kernel are imported only inside the fallback functions.
  - No reference import. No subprocess, socket or urllib. No frame inspection and no setattr on foreign modules.
- **Environment variables:**
  - `MOE_ARCH` is read; it is a local compile-only knob and is unset on the judge.
  - `TORCH_CUDA_ARCH_LIST` is set around the build and then restored (1061-1080).
  - The judge's static checker accepted the file, since F1 ran.
- **kernel_fn (1483-1503):**
  - It branches only on config and shapes: mode, local_start/local_count, widths, the log-nearest bs bucket, and the bs>1024 chunking.
  - It has no host syncs.
  - Its allocations are `torch.empty` sized by bs only.
  - It never writes `state` or any module global, so nothing derived from data is cached.
  - K1 is launched without PDL, so it cannot overlap the previous call or chunk. K2 and K3 read only inputs and static data before `griddepcontrol.wait`.
- **prepare:**
  - Lossless repack of the 32 local experts: the same E2M1 codes and E4M3 bytes, reordered, at the same byte size. Codes are zeroed only where the block scale is 0, so the values are unchanged. This is not compression.
  - nvcc build.
  - Self-test against an fp32 torch path on synthetic routings.
  - `_validate_table`: graph capture and replay on synthetic inputs, no timing.
  - Nothing is timed. The `time.time()` calls only stamp log lines.
- **Precision is at least SGLang's:**
  - NVFP4 is dequantized exactly to bf16: code × sf × 2^-8 has at most 6 significant bits. The global scale is applied in fp32 after accumulation.
  - x is bf16, accumulation is fp32, and SwiGLU runs in fp32. inter is stored as bf16, as SGLang's cache2 is.
  - y is fp32 (SGLang: bf16). The norm and the weighted sum are fp32, and the output is bf16.
  - `__expf` and `rsqrtf` are fp32 approximations, far finer than bf16.
- **Every pair is computed:** each local (token, expert) pair runs over the full K=4096.
- **Shape fit:**
  - There are 6 buckets, picked by the nearest log(bs) with ties going to the smaller bucket, so every bs gets a valid config. Above 1024, the batch runs as 1024-token chunks.
  - Boundaries checked: 2→1, 3→8, 11→8, 12→16, 22→16, 23→32, 64→32, 65→128, 181→128, 182→256.

## Correctness / robustness lens (local RTX 5070 Ti sm_120, correctness only; all through dev/gpurun)
| probe | result |
|---|---|
| harness_local.py --shapes all --seeds 3 | 69/69 PASS |
| dev_graphcheck.py --shapes all --seeds 2 | 46/46 PASS |
| /tmp/moe_review/review_check.py eager (tests + scored + 39 nearby, 2 seeds) | 100/100 PASS, rel err 2.47e-3 to 2.72e-3 |
| ... graph (capture on normal, replay skewed and normal; bs 1-512) | 44/44 PASS |
| ... extreme routings, eager and graph | 57/57 PASS |
| ... determinism (30 replays) | 7/7 bitwise identical; eager equals graph |
| ... chunk (bs 1025, 1100, 2048, 2049; graph at 1100) | 5/5 PASS |
| ... sfgen (forced LUT variants) | 15/15 PASS |
| ... stream (side stream, back-to-back, allocator reuse) | 11/11 PASS |
| review_scales.py: wide scales; 2% zero, subnormal and negative E4M3 scales | 14/14 PASS |
| **new** /tmp/moe_review2/review2.py | 98/98 PASS |
| **new** NaN-poisoned `torch.empty`, eager (/tmp/moe_review2/poison.py) | 44/44 PASS |
| **new** NaN fills captured into the graph (poison_graph.py) | 27/27 PASS |
| **new** compute-sanitizer memcheck / racecheck / synccheck, moe kernels only (sanitize2.py) | 0 errors / 0 hazards / 0 errors |

What the extreme routings cover:
- every slot local;
- one hot expert for every token;
- half the tokens with no local expert;
- only the last token local;
- no local pair at all, which gives exactly zero output.

What review2.py adds:
- bucket boundaries, eager and graph;
- fallback3 config on every bucket;
- `_validate_table` with an injected mid-capture failure: bucket 16 falls back to fallback3, the other buckets are unchanged, and later captures still work;
- int64 ids and non-contiguous x, ids and weights;
- inputs are not mutated;
- local_count=16;
- three graphs alive and replayed interleaved, with eager calls between replays;
- eager outputs are independent buffers;
- torch fallback mode, eager and graph.

How the poison probes work:
- Every `torch.empty` in kernel_fn returns NaN-filled memory, so any read of an inter, y or out element that was never written would show up as NaN.
- The probes cover valid routings, extreme routings, sfgen and fallback3.
- The positive control (duplicate ids) does produce NaN, so the probe really detects these reads.
- In the graph version, the NaN fills are captured too, so each replay starts from NaN buffers. This shows no replay depends on data from an earlier replay or from capture time.

compute-sanitizer:
- Shapes 1, 4, 8, 16, 33, 128-skewed, 256 and 257, plus sfgen, fallback3 and one graph replay.
- initcheck was not usable here: with the kernel filter it falsely flags the weights written by torch's own kernels. The poison probes cover what it would have checked.

Code checks by reading:
- KS>1 split-K reduction: parity double-buffered, and race-free because of the next task's `__syncthreads`.
- Shared memory layout: SI_* offsets fit inside SI_N=164, and the `s_ids8` `uint2` reads are 8 B aligned.
- `uint16` pair ids fit, since bs ≤ 1024 per chunk.
- Padded token slots read a 4096-element zero row, so all loads stay in bounds.
- `NRBG` divides `nrb` for every variant.
- `_OCC` is taken at the bs=1024 smem, so it is conservative and the max-smem attribute is set first.
- The 3-kernel path has no grid barrier, so PDL cannot deadlock.

H200-only branches: none. The SGLang Marlin fallback is reached only if the fused build or self-test fails; on the judge it did not ("fused path ok"). It can't be run locally because sglang isn't installed, but it mirrors baseline.py's calls one for one.

## Open risk (not a defect)
- **Nearby batch sizes have no H200 timing.**
  - 48 and 64 run the bs32 config (NT8=1). With about 2-3 tokens per expert at bs64, that is still one tile per expert, so weight traffic is unchanged.
  - Skewed hot experts get more tiles, re-read from L2 by adjacent CTAs.
  - 300-1024 run the bs256 config (adaptive tiles up to 32 tokens).
  - Recommendation for the next non-final check: time about 6 nearby sizes against SGLang in the lab slot.
- **Held-out weights with subnormal, zero or negative E4M3 scales** would switch the whole bank to the single generic-scale variant: correct (verified), but slower.
  - `random_weights`, including `wide_scales`, only produces normal scales, so the fast path stays on (verified: sf_fast=True with wide scales).
