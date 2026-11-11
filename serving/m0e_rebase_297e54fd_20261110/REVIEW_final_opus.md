# Final review of 79ee7d9d (M0e rebased onto SGLang 297e54fd), Opus 5.5

- Written 2026-11-11, `date -u` 19:17 UTC at the start, 19:31 UTC while writing. Independent of the other vendor's
  review, which I did not read or coordinate with.
- Target: `serving/m0e_rebase_297e54fd_20261110/patch.diff`, md5 `79ee7d9d931d8658f699fa49fed5a5e9`, 156,598 B
  (MEASURED, `md5sum` and `wc -c` at the start; re-asserted before writing, see section 8).
- Base: SGLang `297e54fd105e974cdf401e5b4d20253a22c16f90`. I fetched it myself at depth 1 from public GitHub
  (MEASURED, `artifacts/base_commit.txt`), archived it and applied the patch with `git apply --check
  --whitespace=error-all`, then the apply: clean.
- Method: CPU only, in my own dev-job session `20261111T191936-opus-final-79ee7d9d-c88b76528c1f` (artifacts under
  `/home/yannic/.local/state/dev-job/jobs/20261111T191936-opus-final-79ee7d9d-c88b76528c1f/artifacts/`). Tests ran from
  a private copy of the needed repo paths, never in place. No GPU, VM, okc command or git write.
- `P:n` = line n of this `patch.diff`. `B:path:n` = the pinned 297e54fd source (`python/sglang/srt/...`).
  MEASURED = I ran, read or counted it here. CLAIMED = reasoning, or a figure from a record I did not re-derive.

## Verdict

**SUBMIT-READY**, for these exact bytes, under the gates the bytes cannot replace: a stage 4 pass of this md5,
the other vendor's review, and Yannic's separate OK.

- No blocking item. Nothing in the bytes has to change before a scored run.
- The largest open risk is not in the bytes: agreement with stock at c = 1, 4 and 32. Stage 4 (c = 16) cannot see it,
  and the final reruns use all four loads on held-out conversations (N1).
- The fast path has never run inside a live SGLang server. Stage 2b's tiny model is all-stock by design, and stage 3
  drives the real hook from a probe process. Stage 4 is the first live run, and its 5 % rule is what will show
  whether admission works in the judge's server (N2).

## 1. Organizer rules (MEASURED unless marked)

| rule | result | evidence |
|---|---|---|
| only `python/sglang/`, not `srt/model_loader/` | 14 files, all under `python/sglang/srt/`, none under `model_loader/` | my scan (`artifacts/rules_scan.py`) and `check_patch.py` CLEAN |
| suffixes `.py .cu .cuh .h` only | yes | same |
| no rename, mode change, binary, deletion | none; all new files `100644` | same |
| size | 156,598 / 409,600 B (38.2 %) | same |
| added line length | longest 367 / 400 (`wgs_pipeline.cuh`); 117 lines exceed 120 | same |
| forbidden words (9, incl. `/kc-root`) | 0 hits, case-insensitive, whole patch | my scan against `organizer_snapshot_20261110T1646Z/serving_api.json` |
| readable source | no binaries, no encoded data; ASCII only, no tabs | my scan |
| 8 experts, every norm, registered names and shapes | top-8 required (P:341-343); post-expert norm applied in the kernel's final pass (P:1100-1170); native parameters freed only after a lossless repack (P:2985-2986), as stock frees them after its Marlin repack (`B:layers/muse_spark/muse_spark_nvfp4_moe.py:150-153`) | source |
| BF16 where stock is BF16 | gate/up rounded like Marlin's write (P:1620-1621), SiLU product to BF16 (P:1622-1624), down output to BF16 before the FP32 norm gain (P:1637-1638), one final BF16 rounding of the weighted sum (P:1165); FP32 accumulation throughout | source, unchanged CUDA (CUDA sha256 `b3a158ce`, tag `738f2613` per the rebase's proof) |
| FP32 router at T <= 8 | untouched (`B:models/muse_spark.py:781-788` path) | source |
| drafter unchanged | the patch touches no DFlash file; `DFlash2DraftModel` builds no `MuseSpark1xFp4Experts` (CLAIMED from REPORT §3 and Sol's audit, consistent with my grep: no other caller of `_forward_marlin`) | grep |

**Licensing (Apache-2.0).**
- The 33-line upstream NOTICE in `__init__.py` (P:52-84) is byte-identical to the retained upstream NOTICE
  (`problems/moe_w4a16/pubbase_20261102/keell/NOTICE`), apart from trailing whitespace on blank lines (MEASURED, `diff`).
  The upstream LICENSE retained there is Apache-2.0 (MEASURED, its first lines).
- Section 4(b): every derived file states "Derived from https://github.com/keell0renz/muse-open-kernel-challenge
  (Apache-2.0); see __init__.py for the retained NOTICE and the list of changes" (`build.py` P:517, `wgs_api.h` P:718,
  `wgs_common.cuh` P:733, `wgs_kernel.cuh` P:1008, `wgs_launch.cu` P:1183, `wgs_pipeline.cuh` P:1265, `packing.py`
  P:1974, `runner.py` P:2337), and `__init__.py` lists the changes (P:24-50). I read that as a prominent change
  notice. `admission.py` and `selftest.py` are original (the earlier review counted 0 and 2 verbatim upstream lines).
- Section 4(c): upstream's copyright line and its own attribution lines are kept (P:53, P:86-91).

**Gaming (MEASURED by reading every Python line and the CUDA control flow).**
- Nothing reads requests, prompts, seeds, concurrency, the harness or the judge's identity.
  - The only environment read is the feature switch (P:3020).
  - Admission reads the device, the layer's shapes, the EP layout, the norm module and three server modes that would
    break the shared scratch (P:310-451).
- Token-count-dependent choices are generic scheduling:
  - the 384-token chunk (P:2350);
  - the `p.M <= 64` weight-ring pacing (P:1489);
  - the stream-K cost tables (P:1321-1333), whose upstream provenance (fitted at 96..256 tokens) is stated in the
    comment.
- No output caching. Precision is at or above stock's (above).
- `seed` appears 8 times: these are the self-test's fixed RNG seeds for synthetic inputs, not workload seeds.
- `okc` / `challenge` / `board` appear only in the retained NOTICE and the upstream repository and function names
  (P:21-91, P:718).

## 2. Correctness on the new base

**Hook placement (MEASURED, `B:layers/muse_spark/muse_spark_fp4_moe.py:528-581`, patched tree).**
- `_forward_marlin` applies `pre_expert_norm`, then the fast path returns before the Marlin experts (P:2937-2944).
- Stock returns `fused_post_expert_norm_weighted_sum(...)` or `finalize_identity_with_post_expert_norm(...)`. Neither
  all-reduces. The all-reduce stays in `_reduce_and_unpool` (`B:models/muse_spark.py:715-724`) for both paths, so
  fast, stock and mixed ranks combine the same partial sums.
- `SGLANG_ENABLE_MUSE_SPARK_FINALIZE_AR` (the fused finalize + all-reduce) requires compute capability 10
  (`B:models/muse_spark.py:1109-1125`), so on H200 it is off and cannot bypass or double the reduction.
- The router runs on a side stream, but `main_stream.wait_stream(side_stream)` precedes the experts call
  (`B:models/muse_spark.py:839-840`), so nothing in the MoE block runs concurrently with the cooperative kernel.

**Admission preconditions on 297e54fd.**
- `_check_shapes` and the attribute reads: 20/20 real-weight items admitted fast in stage 3 on this md5 and image
  (MEASURED from `h200/results/m0e_20261111T104616Z/raw_results/`: 21 `fast path, prmt=1 sc6=1` lines). The
  `expert_tp` read that would have sent every layer to stock is gone (P:332).
- `_check_ep` reads `get_parallel()`. In a live server this works at load: stage 2b's tiny server logged the
  `32 global experts` rejection, which is computed after `get_parallel()` returns (P:383-394; MEASURED in STAGES.log).
- `_check_serving_mode` (P:432-451) reads `get_exec().overlap` and `get_disagg()`. It never ran in a live server:
  tiny was rejected first by `_check_ep`, and stage 3 published the config by hand (`stage_warm.json`
  `"published": "explicit ..."`). From source the reads are safe (CLAIMED from source, high confidence):
  - `ModelRunner.__init__` already reads `get_exec()` before loading (`B:model_executor/model_runner.py:342,408,438`);
  - the scheduler reads `get_disagg().enable_pdmux` (`B:managers/scheduler.py:506`);
  - `publish` builds every namespace at once (`B:runtime_context.py:869-907`);
  - the field paths `exec.overlap.enable_two_batch_overlap` / `enable_single_batch_overlap` and
    `disagg.enable_pdmux` exist (`B:arg_groups/fields/exec_.py:1039-1052`, `disagg.py:173`);
  - role enforcement defaults to `off` (`B:environ.py:275`).
  An `AttributeError` here would have refused every layer quietly, so this is the one admission branch whose live
  behaviour I could only derive. Stage 4's speed rule is the check.
- `_check_norm` / `_kernel_norm_weight`: `_get_effective_weight()` returns `weight + gain_center` whether or not
  `precompute_effective_weight` has run (`B:layers/muse_spark/muse_spark_layers.py:86-98`). On a cold start admission
  runs before `post_load_weights`, so this order-independence matters, and it holds (MEASURED, source).

**Self-test and its bounds (MEASURED, source; and the stage 3 record).**
- Same structure as the reviewed v4: norm known answer against stock's own finalize (now the Triton kernel, P:2578);
  exact zeros at T8 / T40; iso1024 as 32 x 32-row calls and as one call, both against `(0.130, 2.70e-3)`; the mixed
  check once per (device, scale format).
- Stage 3 on these bytes: 200/200 planted defects caught at >= 3.38x their bound; clean max 0.607 of the bound
  (MEASURED, STAGES.log and `OPERATOR_READBACK.json` as cited there).
- The known blind spots are listed in the module docstring (P:2504-2511) and are unchanged.

**Fallback path (MEASURED, source).**
- Any precondition or check failure keeps stock for that layer (P:189-194).
- Build or load failures, and the deadline, latch `_GIVE_UP`, so every later layer of the process stays stock
  (P:190-191, P:229-231).
- Import failure of the package keeps stock (P:3028-3032).
- Detected bank damage and `torch.AcceleratorError` stop loading (P:183-188, P:259-265). That is fail-closed: a
  broken context cannot serve stock either.
- Banks of a rejected layer are local to `_prepare` and freed with it; `exc` is dropped at the end of the `except`
  block, so the traceback does not pin them.

**CUDA graphs (MEASURED, source).**
- `FastMoe.forward` and `runner.run` do host metadata checks, dtype casts, one `torch.empty`, an alignment check on
  the address, and the chunk loop of launches (P:2443-2497).
- There is no sync, no `.item()` and no branch on tensor values.
- `cudaFuncSetAttribute` and the occupancy check run on each module's first launch (P:1231-1240). That launch is the
  layer's self-test at load, outside capture.
- The launch parity is read from a device counter at run time (P:1054-1058), so eager and replayed launches can
  interleave on one stream.
- 297e54fd captures prefill by default with breakable CUDA graphs (`B:model_executor/cuda_graph_config.py:121-125`)
  and decode / verify with full graphs. The runner is capturable in both. Live capture with this path happens first
  at stage 4 (CLAIMED).

**Soak / race evidence for the shipped device code (MEASURED from the retained M0d record; CLAIMED identity chain).**
- M0d's qualification soaked 2,000 queued replays per (config, T), PRMT + SC6, fixed-order merge on. This includes
  the `swapped` config, which ran the main build's eager release at T = 1 and 4. Every queued output was bit-identical
  to the synced one (`h200/results/m0qual_20261104T001640Z/03_soak/run/stage_soak.json`).
- The one build is that main build, by the SASS-identity chain the v2 / v4 reviews verified.
- So the team's 2,000-replay rule is covered by inheritance, on synthetic weights. Nothing replayed the one build in
  a queue at T = 8..32 after the small build was dropped. The arithmetic there is the eager code M0d soaked, which is
  why I do not block on it.

**One MoE layout per layer (MEASURED, source).**
- An admitted layer keeps only its banks: the six native tensors are deleted (P:2985-2986), and Marlin's repack never
  runs (P:2987 returns first).
- A refused layer keeps only Marlin's layout.

**EP8 / TP8 (MEASURED, source).**
- `_check_ep` requires `32 x 8 = 256`, `offset = rank x 32`, and the expert map equal to the rank's contiguous block
  (P:377-401).
- MoE-TP other than 1 is refused by the base (`B:models/muse_spark.py:479`), and the shape check also requires the
  full intermediate size 4096.
- Admission is per rank with no collective. A rank that falls back computes the same partial sum with stock, and
  the all-reduce is shared, so mixed ranks are numerically valid (they differ only in rounding).

**Token counts and loads (MEASURED, source).**
- Per rank, the MoE sees every token (attention is TP8): verify T = 8 x bs, so 8..256 in graphs (bs <= 32), and
  prefill chunks up to 16,384 split into launches of at most 384 (P:2484-2496). T = 0 returns before any launch
  (P:2481-2482, and `B:models/muse_spark.py:778-779`).
- Measured kernel coverage of these widths:
  - the stage 3 self-test on real weights (T = 32 per call, 384 / 384 / 256, 784);
  - the earlier offline qualifier: 92 widths from 1 to 1024 and 11 chunk handoffs, on synthetic weights. Its
    T = 4..32 rows ran the old small build, which the v2 review recorded.
- Speed at prefill widths is not a TTFT risk on the old stock (MEASURED, M0c qualification
  `h200/results/m0qual_20261103T142420Z/REPORT.md:87-89` and `04_timing/run/stage_timing.json`):
  - T = 1024: 717 us against stock's 1009 us (clocks valid);
  - T = 16384: 11.15 ms against 11.22 ms (all rounds, clocks INVALID, so indicative only).
- c = 1 / 4 / 16 / 32 only change T, so the kernel paths are the ones above. Agreement is the open item (N1).

## 3. Operational risk on the judge node

- **Build time.** One cold build of the real weights' format (PRMT + SC6) took 53.0 s on the H200 VM in the judge
  image (MEASURED, `raw_results/01_warm/run/stage_warm.json` `"built": [53.0]`). All 21 real-weight items selected that
  same format (MEASURED), so expect one build per process.
- **Eight ranks at once.** Eight ranks raced one build (M0d, judge-default root container,
  `/root/.cache/torch_extensions`): every rank got the same library and none failed (MEASURED,
  `h200/results/realprobe2_20261104T141417Z/OPERATOR_REPORT.md` §Q5). torch's file lock serializes the compile.
- **Startup cost.** Per layer after the build: repack + verify 0.33-0.44 s, checks 0.20-0.21 s, and the first layer
  1.67 s with the mixed check (MEASURED, stage 3 log lines). That is about 35-40 s over 60 layers plus about 1 min
  of build per rank, in parallel across ranks (CLAIMED sum). Admitted layers also skip Marlin's repack, and the
  rehearsal's prefill capture was 147 s with the port against 364 s with Marlin (CLAIMED, `PORT_PLAN_moe.md` item 12).
  This is small against the 40-min deadline, and none of it reaches TTFT: it all happens before the server is ready.
- **Compiler.** `-gencode=arch=compute_90a,...` is in the flags (P:608), so torch adds no arch flags of its own,
  whatever `TORCH_CUDA_ARCH_LIST` says (CLAIMED, torch's `_get_cuda_arch_flags` returns `[]` when a flag contains
  `arch`). The nvcc comes from `CUDA_HOME` (REPORT §4).
  - If the judge's environment pointed torch at the pip nvcc 13.4, the SASS would differ from stage 3's. The load-time
    self-test still guards the arithmetic, so the failure mode is fallback, not wrong output (CLAIMED).
  - Stock 297e54fd also JIT-compiles CUDA at startup (`sglang.kernels.jit`, e.g.
    `B:../kernels/ops/moe/muse_spark_routing_jit.py:38-50`), so a judge that runs stock already provides nvcc and a
    writable cache (CLAIMED).
- **GPU memory.** Shared scratch is about 165 MB per GPU (MEASURED arithmetic from P:2372-2380: 71 MB FP32 + 93 MB
  BF16 + 32 KB). Banks replace the native tensors, and SC6 stores less than native.
  - The FP64 reference and one layer's bank + native copy are load-time transients.
  - SGLang empties the allocator cache before sizing KV (`B:utils/common.py:446`, `empty_cache=True`), so
    `--mem-fraction-static 0.85` sees them freed.
  - HiCache's 160 GB is host memory. M0d's 8-rank race peaked at 33.6 GiB device memory on synthetic weights
    (MEASURED, Q5). The real-weight peak during admission on a fully loaded rank is not measured (CLAIMED small
    against about 40 GB of headroom on a 141 GB card).
- **One rank fails, others do not.**
  - A build or self-test failure on one rank leaves that rank's layers on stock. No collective runs inside admission,
    so nothing deadlocks.
  - A rank whose build child hangs waits at most 1,200 s (P:556, P:707), while the other ranks wait at their next
    collective. That delay would eat into the 40-min deadline (CLAIMED unlikely: one 53 s build).
  - A failed build makes every rank that waited on torch's lock fail its import too, so the node goes all-stock: a
    speed loss, which stage 4's 5 % rule catches, not a crash (CLAIMED from torch's `_jit_compile` / `FileBaton`
    flow).
  - A device hang during load exits the rank with code 70 (P:462-473). Stock could not run on that device either.
- **Log volume.** One info line per layer per rank (60 x 8 = 480) and one summary per rank. A refused layer logs one
  warning without a traceback (P:476-479). Small.

## 4. Mergeability: what SGLang maintainers would ask to change (all NON-BLOCKING for the scored run)

I ran SGLang's own pre-commit tools at the versions in its `.pre-commit-config.yaml` on the patched files (MEASURED,
`artifacts/lint/`).

| # | item | where |
|---|---|---|
| M1 | **Build and layout.** 297e54fd already has the place and the tool for this: CUDA in `python/sglang/kernels/jit/csrc/muse_spark/` (it has 8 Muse Spark JIT kernels), op wrappers in `kernels/ops/moe/` built with `sglang.kernels.jit.load_jit` (e.g. `kernels/ops/moe/muse_spark_routing_jit.py`), and the README rule "place model-specific implementations inside the operator group". The patch builds its own `srt/layers/moe/muse_spark_wgs/csrc/` with torch `load_inline` in a child process, under a 1,200-s deadline. The PR draft lists the move as later work; a maintainer would likely ask for it now. | P:519-710 |
| M2 | `ruff-format` would reformat one line. | P:2537 |
| M3 | `codespell` flags the variable `ue` twice (pre-commit fails). | P:1467-1468 |
| M4 | `clang-format` flags the header comments of all five csrc files. The bodies are exempt by `// clang-format off`, which the build also uses as its header delimiter, so it cannot be removed without changing `build.py`. | P:550, P:721, P:737, P:1010, P:1185, P:1267 |
| M5 | **Dead code kept for SASS identity:** `unused_*` Params / Smem fields, "no reader" fields, the overwritten `r1` / `r2` assignments in `dq4`. Reviewers will ask to delete it, which changes the compiled kernel and needs requalification. | P:797-850, P:884-890, P:1048-1060 |
| M6 | **Default-on switch that turns off online weight updates** for every Muse Spark Marlin layer on SM90, whether or not that layer is fast. RL users of `update_weights_*` would see a new error by default. | P:11, P:2977-2979, P:2995-2998, P:3009-3023 |
| M7 | **No tests in the diff.** The companion tests are outside it, and their GPU part has never run (Sol's v4 objection, paused until after stage 4). | n/a |
| M8 | **Load-time FP64 self-test with bounds calibrated on this checkpoint.** It is unusual in SGLang, and a maintainer may want it opt-in or in CI. Another checkpoint could fall back layer by layer (with warnings). | P:2526-2541 |
| M9 | **Process-global mutable state** (`_GIVE_UP`, `_MIXED`, `_LEDGER`, `_EXTS`, `_LOADED`, `_SHARED`) and a class counter bumped in `__init__` only to time a summary log line; a watchdog thread that calls `os._exit(70)` from library code. | P:149-152, P:559-560, P:2361, P:2912-2929, P:462-473 |
| M10 | Long lines: 117 added lines over 120 characters, the longest 367. | csrc mostly |
| M11 | **NOTICE text.** It names the kernel challenge, an agent forum user, and files that are not in this PR (`muse_bf16_proj.py`, cuBLASLt plan pins). The retention is legally right; the provenance may draw questions. P:55 says each kernel file keeps the original attribution lines, but here they are in `__init__.py`. P:86 says "unchanged" next to a heavily changed file: that is upstream's wording about its own copy. | P:52-91 |
| M12 | Package placement: upstream moved every Muse file into `srt/layers/muse_spark/`; this package stays in `srt/layers/moe/`. | paths |

**PR description draft (`serving/m0e_20261109_v16/PR_DESCRIPTION.md`) is stale on this base:**
- its header names md5 `8c74d628`;
- it gives the old paths `layers/quantization/muse_spark_nvfp4_moe.py` and `layers/muse_spark_fp4_moe.py`;
- it says real-weight checks are pending, but stage 3 has passed on 79ee7d9d;
- it counts 91 fixtures (now 93);
- its checklist says the code is formatted per pre-commit's ruff selection: that holds for `ruff check` (MEASURED
  pass), but `ruff-format` and `codespell` fail (M2, M3);
- it does not mention that stock's finalize is now a Triton kernel.

It needs an update before any upstream PR. That does not affect the scored run.

## 5. Anything else that could fail a scored run or the organizers' review

- **N1 (largest risk, unchanged since v4): agreement at c = 1, 4 and 32.**
  - The service check measures c = 16 only. The final reruns measure all loads, five times, on held-out
    conversations, alternating with stock. A rerun that fails twice more on another node is disqualified.
  - On the new base, stock's own small-T finalize changed to a Triton kernel with a different reduction order. That
    moves stock's self-agreement, not our arithmetic (CLAIMED).
  - Nothing short of a full-node run measures this. It cannot be fixed in these bytes.
- **N2: first live-server run is stage 4.**
  - No run has yet shown the fast path admitted inside a real SGLang scheduler process: build child under the server's
    environment, `_check_serving_mode` on the published config, BCG prefill capture and full-graph verify capture.
  - Stage 4's "speed gain >= 5 %" rule is the right guard. If the gain is small, read the rank summaries (if the
    result exposes logs) before assuming a fast-but-slow kernel.
- **N3: speed against the new stock is unmeasured.**
  - #45462 reworked Marlin, so the old op ratios (0.34-0.6 against a55ab7d5's Marlin) may shrink (REPORT §2 risk 2).
  - Stage 4 is the first measurement.
- **N4: soak coverage is inherited.** It is M0d's soak, synthetic weights, same device code by the identity chain
  (section 2). It would only become blocking if the one build's T = 8..32 path differed from M0d's eager build, and
  the recorded identity says it does not.
- **N5: Sol's v4 blocker (the unrun GPU companion).**
  - I treat it as non-blocking for the scored run. The companion is test code outside the patch.
  - The properties it would add (graph capture / replay of the runner, static buffers) are covered for the kernel by
    M0d's queued-replay soak and the M0c / M0d graph-replay timing, and the self-test covers it on real weights at
    load.
  - It matters for the PR (M7).
- **N6: watchdog arithmetic.** The per-layer deadline is 1,500 s and the hang exit comes 300 s later (P:144-146).
  Only a genuinely hung device reaches it, and the scheduler watchdog (300 s, `B:arg_groups/fields/device.py:66-69`)
  covers serving time. The comment's claim at P:758-760 is still accurate on 297e54fd (MEASURED).

## 6. What I verified, what failed, what is unverified

- **MEASURED here:**
  - the patch applies strictly to my own 297e54fd archive;
  - an independent rules scan and `check_patch.py` are CLEAN;
  - the NOTICE matches upstream's;
  - SGLang's linters were run: `ruff check` pass, `isort` pass, `ruff-format` 1 line, `codespell` 2 lines,
    `clang-format` header comments only;
  - a full read of every patch line and of the 297e54fd call sites cited above;
  - stage 1 rerun from a private copy: see section 7.
- **Failed:** my first stage 1 runner call (I passed a tree directory that did not exist; the runner requires an
  existing empty one). It was my invocation error, not a patch or runner defect, and I reran it with an empty directory.
- **Read, not re-derived:** stage 2 / 3 verdicts and numbers (STAGES.log, stage 3 raw records), the SASS / compiled
  input identity chain (v2 / v4 reviews and the rebase proof), M0c / M0d timing and soak records, Q5.
- **Unverified (needs a GPU or the judge):** live-server admission, graph capture with the fast path, token
  agreement, TTFT, the speed against new stock, the real-weight device-memory peak during admission, the judge's
  `CUDA_HOME`.

## 7. Stage 1 rerun from a private copy (MEASURED)

Session `20261111T191936-opus-final-79ee7d9d-c88b76528c1f`, `artifacts/stage1_r2/`. The needed repo paths were copied
into scratch (`MD5SUMS` of the rebase directory verified OK before the run), with `SGL_REPO` = my own 297e54fd fetch,
CUDA hidden and the runner's memory caps. Results:

- Python 3.12.14, torch 2.14.1+cu130 (git 5c488690), triton 3.8.0; run 19:26:06-19:32:34 UTC; runner exit 0.
- `STAGE1_SUITES PASS (8 of 8)`:
  - patch md5;
  - `check_patch.py --selftest` PASS and `check_patch.py` CLEAN;
  - `make_tree` strict apply on a full 297e54fd archive, with 14/14 tree md5s;
  - `fixtures_cpu` 93/93 (mixed margins: clean 0.0012, weakest control 0.375, bound 0.0625);
  - `dryrun_probe_cpu` `DRYRUN OK`, 10/10 defects caught, mixed and self-test controls true;
  - `schema_vs_dryrun` 8/8;
  - `prove_device_code` IDENTICAL.
- This is a third independent reproduction (after the builder's and Sol's). It shows the CPU-side contract and the
  build-input identity, not device behaviour.

## 8. Identity at the end

- `md5sum patch.diff` = `79ee7d9d931d8658f699fa49fed5a5e9`, 156,598 B, at 19:34 UTC (MEASURED).
- The rebase directory's `MD5SUMS` verifies OK.
- `git status` shows only this new file in the directory: the tests ran from a private copy, and nothing in the
  directory changed.
