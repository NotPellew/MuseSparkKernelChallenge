CLEAN

Independent pre-submit review of `dev/r13_hybrid/cand_r13_hybrid_frozen.py` for team NotPellew, problem `muse_bf16_proj`. No blocker, high, medium, or low issue was found for submission to the documented single-stream H200 CUDA-graph judge. I did not run `okc check`, `okc submit`, or `okc withdraw`, and made no source changes.

## 1. Frozen artifact and regeneration

Identity re-checked after all tests:

```text
ff4ddc0f19ab57cd4e536f549a01ca25  dev/r13_hybrid/cand_r13_hybrid_frozen.py
bdeaa73951442ac6a8f69d8ff6821bb740664e5b6d8163b59131d1f5f24f438d  SHA256
```

I imported `dev/r13_hybrid/gen_hybrid.py`, redirected only its output directory to a fresh temporary directory, parsed the adopt list from `dev/r13_hybrid/profiles/cand_r13_hybrid_lab.6862af53d06441cf.log`, and ran `build("frozen", adopt)`. Result:

```text
bytes 638762 sha256 bdeaa73951442ac6a8f69d8ff6821bb740664e5b6d8163b59131d1f5f24f438d
v18 sha256 111630ff363e5988ca57f28434a2e1a7e9c1d524079c64727b52c6aa287dcb44
CMP frozen: byte-exact
```

The generator performs the commit check, exact zlib/base64 round trip, Python compilation, future-import count, and size check at `dev/r13_hybrid/gen_hybrid.py:402-497`. The temporary output was deleted after `cmp`.

A separate AST/byte comparison reported:

```text
frozen bytes 638762 ... lines 8527
r12 body byte-exact True bytes 219977
v18 blob byte-exact True bytes 633375 sha256 111630ff363e5988ca57f28434a2e1a7e9c1d524079c64727b52c6aa287dcb44
license exact True
adopt count 27 unique 27
kept [('pooler', 128), ('pooler', 256), ('unpooler', 128)]
```

Thus the diff against r12 + v18 contains exactly the 27-entry route preset and the hybrid loader, validation, preparation, and dispatch plumbing at `dev/r13_hybrid/cand_r13_hybrid_frozen.py:4837-8527`; the r12 implementation is unchanged. The external clone is on branch `solution`, clean at `86aff75e6aca72511bf9b41b6dc190bf1e763373`, and its `submission.py` SHA256 is the same pinned value.

## 2. Routing

The frozen preset is at `dev/r13_hybrid/cand_r13_hybrid_frozen.py:4850-4856`; dispatch is exact `(layer, x.shape[0])` lookup plus CUDA/BF16/contiguous/16-byte guards at `dev/r13_hybrid/cand_r13_hybrid_frozen.py:8519-8527`. Dumping the table and comparing it with the lab log produced:

```text
layer     m    frozen route   lab ratio  lab adopt
o           1  v18            0.8273  1
o           8  v18            0.8074  1
o          16  v18            0.9478  1
o          32  v18            0.9574  1
o         128  v18            0.9471  1
o         256  v18            0.9478  1
pooler      1  v18            0.9091  1
pooler      8  v18            0.8988  1
pooler     16  v18            0.8803  1
pooler     32  v18            0.8712  1
pooler    128  r12            0.9848  0
pooler    256  r12            0.9900  0
qkv_gate    1  v18            0.9176  1
qkv_gate    8  v18            0.8909  1
qkv_gate   16  v18            0.8503  1
qkv_gate   32  v18            0.9045  1
qkv_gate  128  v18            0.8494  1
qkv_gate  256  v18            0.9038  1
router      1  v18            0.7115  1
router      8  v18            0.7944  1
router     16  v18            0.7818  1
router     32  v18            0.8806  1
router    128  v18            0.7749  1
router    256  v18            0.8908  1
unpooler    1  v18            0.7476  1
unpooler    8  v18            0.8485  1
unpooler   16  v18            0.8721  1
unpooler   32  v18            0.9308  1
unpooler  128  r12            1.0038  0
unpooler  256  v18            0.9511  1
ROUTING TABLE OK: 27 v18, 3 r12; every adoption ratio <= 0.97
```

I also executed the wrapper with instrumented v18/r12 functions. It returned the claimed route for every one of the 30 scored shapes, returned r12 for all 155 nearby/non-scored cases tested (`m = 0,2,3,4,5,6,7,9,12,15,17,24,31,33,40,48,64,65,70,96,100,127,129,130,192,200,255,257,300,512,1000` across five layers), and returned r12 for CPU, wrong-dtype, noncontiguous, and misaligned inputs:

```text
nearby/non-scored fallback: PASS 155 cases
CPU/wrong-dtype/noncontiguous/misaligned guards: PASS
dynamic routing: PASS
```

The full numerical nearby sweep is reported in section 8. On the judge, the frozen prepare retained all 27 presets; see the 27 `frozen adopt=1` lines and `n=27/30` at `dev/r13_hybrid/profiles/cand_r13_hybrid_frozen.3e6185f471614511.log:23-50`.

## 3. Numerics, fresh inputs, and rule compliance

The frozen prepare evaluates every preset on synthetic, wide, BF16-max spike, dense-4096, and BF16-tiny inputs (`dev/r13_hybrid/cand_r13_hybrid_frozen.py:8254-8269,8391-8410`), then NaN-poisons the captured output and replays (`dev/r13_hybrid/cand_r13_hybrid_frozen.py:8278-8300,8411-8425`). It only installs shapes that pass. The exact H200 run passed all of these gates and the official 9/9 tests:

```text
3e6185f471614511: status ok, passed true, tests 9/9, speedup 1.5285917996568386
6862af53d06441cf: status ok, passed true, tests 9/9, speedup 1.5152857876332333
```

The official task checks every timed replay against fresh inputs (`TASK.md:80-91`). The judge profile shows one producing kernel per scored call, not a replayed output (`dev/r13_hybrid/profiles/cand_r13_hybrid_frozen.3e6185f471614511.txt:43-191`). Local fresh-input and poison-replay results are in section 8.

Static and call-path review found no output cache, input-derived reuse, work on timed inputs outside `kernel_fn`, lower-precision weight substitution, harness/frame access, network, explicit process launch outside standard `load_inline` builds, or timing manipulation:

- v18 allocates a fresh output in its adopted call paths, e.g. `/home/yannic/okc_ext/muse-bf16-proj/submission.py:888-899,7166-7178`.
- BF16 compression is losslessly unpacked and verified in prepare; router FP32 weights use the permitted BF16 hi+lo representation with FP32 accumulation, e.g. `/home/yannic/okc_ext/muse-bf16-proj/submission.py:876-885,6531-6537`.
- `.cpu()` histogram reads and all `torch.cuda.synchronize` calls are in prepare/build paths, not the final timed `kernel_fn` chain (`/home/yannic/okc_ext/muse-bf16-proj/submission.py:6531-6584,7180-7191`).
- The v18 thread pool is confined to prepare and joined before return (`/home/yannic/okc_ext/muse-bf16-proj/submission.py:6529,6539-6569`).
- All literal `diag` fields in instance constructors are zero. Timed launch wrappers use `query=0`; the judge profile contains no diagnostic launch.
- No `lru_cache`, `@cache`, `.item()`, `clock64`, or CUDA-graph capture exists in the final v18 kernel path. The `%globaltimer` loop in the adopted o32 source is a 20 ms deadlock trap, not harness timing (`/home/yannic/okc_ext/muse-bf16-proj/submission.py:6406`, decompressed CUDA lines 8-16).

## 4. Concurrency and workspace lifetime

The hybrid stores one v18 state in the r12 state at `dev/r13_hybrid/cand_r13_hybrid_frozen.py:8494-8497`. The r12 `fork_state` remains a shallow dictionary copy for most entries (`dev/r12/cand_r12_a.py:173-180`), and r13 does not add a v18-specific fork. Therefore overlapping calls of the same adopted shape on one state are not generally safe outside the judge.

That caveat does not affect this submission's documented judge execution:

- A graph contains one `kernel_fn` invocation for one `(layer, m)`, so there is no in-graph second call or cross-layer overlap.
- Replays are issued on one CUDA stream; stream order serializes successive replays, including alternating baseline/candidate replays (`TASK.md:87-93`).
- The only global v18 workspace found is the 128 MiB cuBLASLt workspace/context created at `/home/yannic/okc_ext/muse-bf16-proj/submission.py:2315-2332` and used by `Plan.run` at `:2365-2376`. It is shared by the adopted qkv256/unpooler256 LT plans, but each call computes only one layer and successive calls are stream-ordered. Reuse is safe in the judge.
- Adopted custom split-K paths use per-launch CTA/cluster shared memory, not a persistent global partial buffer or counter.

No additional concurrency fix is required for the judge. A future multi-stream serving integration would need independent v18 states/workspaces per concurrent stream.

## 5. PTX, TMA, barriers, and reductions

I decompressed all 38 v18 CUDA source strings in memory and scanned the actual adopted families, using the judge profile to restrict the review to kernels that really ran (`dev/r13_hybrid/profiles/cand_r13_hybrid_frozen.3e6185f471614511.txt:43-191`). Results:

```text
PTX/API counts across decompressed v18 sources:
  griddepcontrol: 0
  setmaxnreg: 6
  cudaLaunchCooperative: 0
  atomicAdd: 0
  atomicCAS: 0
  atomicExch: 0
nonzero DIAG literal in instance constructors: []
```

- **PDL:** no `griddepcontrol` occurs in v18, so there are no PDL reads requiring a preceding wait.
- **In-grid waits:** no grid-wide cooperative wait or global atomic semaphore exists. Spins are CTA mbarrier waits or cluster-scoped synchronization. Cluster launches set the cluster dimension through `cudaLaunchKernelEx`, for example `/home/yannic/okc_ext/muse-bf16-proj/submission.py:2394-2397,5424,6586` and their decompressed host launch code. No cooperative launch is required for those CTA/cluster operations.
- **TMA/mbarrier/proxy ordering:** adopted TMA paths initialize barriers before use, issue the relevant `fence.proxy.async.shared::cta` and/or `fence.mbarrier_init.release.cluster`, and wait for transaction completion before reading shared data. WGMMA groups are committed and waited before reuse/epilogue. Representative adopted sources are `/home/yannic/okc_ext/muse-bf16-proj/submission.py:854,1547,2394-2395,3050,4576,5424,6406,6586,6886`.
- **Split-K determinism/reset:** reductions sum cluster partials in fixed rank loops. There is no persistent global counter to reset and no atomic reduction order. The mbarrier tracks completion of each launch's asynchronous remote stores before the fixed-order reduction.
- **setmaxnreg:** it occurs only in `ss_gemm` and the v10 `projection` source (`/home/yannic/okc_ext/muse-bf16-proj/submission.py:783,2985`), both with launch bounds including min-blocks. Neither kernel appears in any adopted scored profile.

The requested toolchain probes were rerun on CUDA 13.4:

```text
$ bash dev/tools/setmaxnreg_check.sh
ptxas info: (C7508) ... 'setmaxnreg' ignored ...   # no-launch-bounds probe
flags='':             with_lb SETMAXREG x2
flags='--use_fast_math': with_lb SETMAXREG x2

$ .venv-judge/bin/python dev/r13_hybrid/check_maxnreg.py
nvcc_rc 0
USETMAXREG.TRY_ALLOC.CTAPOOL ... 0xc0
USETMAXREG.DEALLOC.CTAPOOL ... 0x40
ptx_hits 2
kept
```

This confirms the launch-bounds rule; the two setmaxnreg kernels are not on the adopted routes in any event.

## 6. License and attribution

The header identifies the repository, branch, full commit, reused prepare/kernel stack, and MIT license at `dev/r13_hybrid/cand_r13_hybrid_frozen.py:2-7`. The complete MIT notice and `Copyright (c) 2026 Nathen Fernandes` appear at `:8-28` and again at `:4858-4878`. The `_HYB_LICENSE` bytes plus their terminating newline exactly match `/home/yannic/okc_ext/muse-bf16-proj/LICENSE`. This satisfies `dev/kb/README.md:79-83`.

## 7. Prepare budget and failure behavior

The measured judge prepare time is 176 s against the 300 s cap (`dev/r13_hybrid/NOTES.md:170-173`; `dev/r13_hybrid/profiles/cand_r13_hybrid_frozen.3e6185f471614511.log:50`). The hybrid skips v18 if r12 has already consumed more than 220 s and checks a 260 s deadline between preset validations (`dev/r13_hybrid/cand_r13_hybrid_frozen.py:8377-8379,8468-8479`). Any exception in v18 loading, building, validation, or warmup clears the adopt map and removes `hyb_m`, leaving r12 routes (`:8504-8512`). Per-shape numerical, poison, or CUDA-validation failures keep only that shape on r12 (`:8374-8424`).

I injected a v18 loader/build exception in an isolated CPU test:

```text
[hyb] v18 arm failed (RuntimeError: simulated v18 nvcc failure); every route stays ours
[hyb-sum] adopt=- n=0/30 ours_s=0 v18_s=0 prep=0 lab=0
simulated v18 build failure: clean r12 state, no hybrid keys: PASS
```

This verifies the build-failure fallback. A fatal CUDA-context error cannot be made recoverable by any Python fallback, but ordinary build and validation failures are handled.

## 8. Local RTX 5070 Ti (sm_120) runs

Every GPU job used the required `OKC_MEM=8G dev/gpurun timeout <s> .venv-judge/bin/python ...` form. I used the frozen file, not the lab file.

1. Full harness, scored graph checks, and nearby sweep:

```text
$ OKC_MEM=8G dev/gpurun timeout 2400 .venv-judge/bin/python \
    dev/r5/gate_r5.py dev/r13_hybrid/cand_r13_hybrid_frozen.py --mock
[hyb] skip v18 (sm_120 has no wgmma; v18 cubins stay unloaded); every route stays ours
9 tests: all PASS
[gate] nearby: 260 cases, 0 failed
[gate] graph: 0 failed
[gate] ALL OK
```

2. Fresh normal/outlier inputs on every scored and nearby graph replay (3 scored and 2 nearby repetitions per case):

```text
$ OKC_MEM=8G dev/gpurun timeout 2400 .venv-judge/bin/python \
    dev/r11/replay_r11.py dev/r13_hybrid/cand_r13_hybrid_frozen.py \
    --mock --force-frozen --reps 2 --scored-reps 3
[replay] frozen adopted 9/9; missing []
... every case: 0 bad ...
[replay] ALL OK (3s)
```

3. BF16-max spike, dense-4096, and tiny inputs on all five layers and all six scored `m` values, each after NaN-poisoning the captured output:

```text
$ OKC_MEM=8G dev/gpurun timeout 2400 .venv-judge/bin/python \
    dev/r13_hybrid/stress_local.py dev/r13_hybrid/cand_r13_hybrid_frozen.py
... 90/90 cases ok ...
[stress] fails 0
```

**Coverage limit:** sm_120 deliberately takes `OKC_HYB_SKIP`/non-sm90 fallback (`dev/r13_hybrid/cand_r13_hybrid_frozen.py:8351-8357`), so these local runs validate r12 routes, the hybrid fallback wrapper, and local graph safety; they do not execute adopted v18 sm_90a cubins, their WGMMA/TMA behavior, or their H200 numerics. Independent local evidence for the adopted v18 routes is therefore static source/SASS review plus the two successful H200 judge runs, including the exact frozen run's 27 extreme-input and poison-replay validations. I did not independently rerun those routes on an H200.

## Verdict

CLEAN. No pre-submit issue was found within the documented judge model. The only cautions are coverage and scope, not defects: sm_120 cannot execute the adopted v18 routes, and concurrent multi-stream reuse of one hybrid state is outside the judge's serialized execution and would require separate v18 workspaces.
