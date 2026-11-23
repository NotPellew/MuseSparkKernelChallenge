# Knowledge Base: Infrastructure, Judge Mechanics & Operational Runbooks

Engineering operations, hardware realities, judge node mechanics, noise statistics, and tooling runbooks across NotPellew's campaign.

---

## 1. Judge Mechanics & Noise Thresholds

Empirical analysis derived from **300 H200 judge runs** analyzed between 2026-10-23 and 2026-10-27 (`dev/research/NOISE_LEDGER_2026-10-27.md`).

### Headline Decision Thresholds
Two single checks of different code must differ by more than **$X\%$** before concluding the delta is a real code win and not judge hardware noise. Set at the ~p90 of intra-group pairwise differences:

| Problem | Same-Code Samples | Median $\Delta\%$ (p50) | p90 $\Delta\%$ | Max Observed $\Delta\%$ | **Believe Threshold $X$** | Recommended Samples $N$ |
|---|---|---|---|---|---|---|
| **`muse_attention_decode`** | 22 (8 pairs + 6-run route group) | 1.1% | 2.6% | 2.91% | **2.0%** (3.0% cross-day) | 2 (Paired lab for $\Delta < 2\%$) |
| **`muse_bf16_proj`** | 20 (6 pairs + 8-run route group) | 0.4% | 1.0% | 1.30% | **1.0%** | 2 (3 for $\Delta < 0.8\%$) |
| **`muse_decode_layer`** | 19 (8 pairs + 3-run route group) | 0.8% | 1.0% | 2.43% | **1.0%** (2.5% tail) | 2 (3 for $\Delta < 1.5\%$) |
| **`muse_moe_w4a16`** | 28 (9 pairs + 2 route groups) | 0.9% | 1.8% | 3.04% | **2.0%** (3.0% tail) | 2 (3 for $\Delta < 2.0\%$) |
| **`muse_prefill_layer`** | 14 (7 pairs) | 1.3% | 4.2% | 4.37% | **3.0%** (4.5% tail) | **3 minimum** below 4% |

### Problem-Specific Noise Mechanics
1. **`muse_attention_decode` (Ours-Side Placement Noise)**:
   - SGLang's FlashAttention-3 baseline is deterministic across nodes (CV ~0.35%).
   - Our C1 and WV9 kernels exhibit ~1.45% CV due to CUDA driver graph replay memory placement, L2 cache bank alignment, and SM resource allocation lotteries.
   - **Crucial Rule**: Because SGLang does not move, noise does **not** cancel in the speedup ratio; our score moves 1:1 with kernel runtime. Case study: `fd16` ranged from 90.98 to 100.0 µs on byte-identical SASS.
2. **`muse_bf16_proj` (Common-Mode Clock Noise)**:
   - For GEMM shapes ($\ge 8$ µs), our runtime and SGLang runtime correlate tightly ($r = +0.71\text{--}0.96$). Variance is common-mode node clock and memory bus drift that cancels in the ratio.
   - For short kernels ($< 8$ µs: router, unpooler $m=1$), driver launch jitter dominates (CV 3%–4%).
3. **`muse_prefill_layer` (Extreme Workload Jitter)**:
   - The noisiest problem in the competition. Individual shapes swing by **15.4%** in runtime and **7.9%** in speedup across identical runs.
   - Identical-file pairs moved by over 4% overall (`cand_r6_f2` at 4.37%, `cand_r10_lab2` at 4.09%).
   - Mechanism: Massive sequence chunks ($q = 16,384$) combined with random router logits per run seed redraw expert token loads and chunk boundary alignments.
4. **Printed Confidence Intervals (`speedup_ci`) Reality**:
   - The judge prints a `speedup_ci` with a median half-width of exactly **$\pm 1.50\%$** across all five problems.
   - It captures only intra-run CUDA graph replay variance on a single fixed node allocation, **not** cross-node or cross-run variance. It severely understates noise in Prefill, Attention, and MoE, and overstates it in BF16.

---

## 2. Competition & Board Rules

- **Observed Overall Leaderboard Alignment (Not a Published Identity)**:
  - Empirical snapshot: 176 of the top-200 overall ranks matched `muse_decode_layer` rank exactly (our overall rank 166 = decode 166); gaps represented teams without a valid decode submission. This is evidence for prioritization, not a published rule that the boards are identical. [audit 10-27: was "overall order equals decode_layer rank"; source `dev/research/ideas/BACKLOG_2026-10-27.md:96,100` / `NOTES.md:576`]
  - **Operational Rule**: Treat standalone wins in `muse_attention_decode`, `muse_bf16_proj`, or `muse_moe_w4a16` as needing a `decode_layer` port to improve our overall standing; do not claim the published scoring formula is a strict rank identity. [audit 10-27: was "standalone wins count only after porting, as an absolute formula"; source `dev/research/ideas/BACKLOG_2026-10-27.md:96,100`]
- **Serving Close-Date Conflict (Unresolved)**: Live `GET /api/v1/serving` says `2026-11-20T00:00:00-08:00` (November 19 at 23:59 PT), and live `llms.txt` agrees. Terms §3 says November 18 at 11:59 PM PT and reserves the Sponsor's right to change timing. `serving/RULES.md` has no date. Plan to November 18 without assuming the conflict is resolved; organizer confirmation is required before relying on November 19. [audit: added] Source live `GET /api/v1/serving`, live `llms.txt`, terms.pdf §3 / `serving/RECON_2026-10-27.md:56-62`]
- **Permanent Withdrawal Rule**:
  - `okc withdraw <job>` is permanent and irreversible.
  - If a team withdraws a previous valid row to promote a candidate and that candidate fails post-competition review, the withdrawn row cannot be restored.
- **Final Evaluation & Review Protocol**:
  - All provisional leaderboard positions are subject to human review after the submission deadline.
  - Submissions will be rerun multiple times on held-out test data; official ranks are computed from the **medians of these reruns**. [audit 10-27: was "held-out data with fresh random seeds"; source `AGENTS.md:24-34`]
  - Entries are tested on scored shapes and **nearby shapes**. Positions come from the scored shapes; an entry that is **much slower** on nearby shapes gets a closer look, not an automatic disqualification (`AGENTS.md:34`). [audit 10-27: was "disproportionate nearby slowdowns face disqualification"; source `AGENTS.md:34`]
- **Disqualification Constraints**:
  - Disallowed: Timing harness tampering, performing work outside timed calls, caching/replaying outputs across requests, lower-precision computation (e.g. FP8 where BF16 is required), and runtime JIT compilation during prepare that exceeds time caps.

---

## 3. Local Development Machine (RTX 5070 Ti, sm_120)

### Host Resource Caps
- **Hardware**: Single NVIDIA GeForce RTX 5070 Ti (16 GB VRAM, 70 SMs, sm_12.0), 29 GB host RAM shared with the user desktop session.
- **Systemd Slice Constraint**:
  - On 2026-10-23, an uncapped 21.7 GB Python process OOM-killed the user session.
  - All local jobs are constrained under `okc.slice` (`~/.config/systemd/user/okc.slice`, `MemoryMax=14G` total) so the desktop retains $\ge 15$ GB.
  - `dev/gpurun` applies a hard process RAM cap (`MemoryMax=8G`, `MemorySwapMax=0`).

### The Cross-Session GPU Lock (`dev/gpu_shared_lock.sh`)
- Shared between OKC orchestrator/agents and concurrent Thalvi sessions (`main 29e4536b...`, `Glimmer 2d1265e9...`).
- Atomic lock file: `/var/tmp/thalvi-gpu.lock` taken via `set -o noclobber`.
- Write metadata: `thread`, `purpose`, `start`, `pid`.
- Recovery: Auto-removes stale locks if the recorded PID belongs to our thread and has terminated.
- Timeouts & Watchdogs:
  - Hard Timeout: `OKC_GPU_MAX_S=2700s` (45 min max).
  - Hung-Job Watchdog: `OKC_GPU_STALL_S=600s`. Kills processes that consume $< 2$ s CPU per minute while GPU utilization remains $< 5\%$.
- **Script Modification Rule**: Always edit `dev/gpu_shared_lock.sh` by writing to a temporary file and `mv`-ing over the target. Bash parses shell scripts incrementally; in-place edits cause active lock holders to parse corrupt commands upon exit.

### The Stale Torch Build-Lock Trap
- PyTorch's `torch.utils.cpp_extension.load_inline` serializes compilation using `<build_dir>/lock`.
- `FileBaton.wait()` only polls whether the lock file exists; it **never checks whether the holding PID is alive**.
- If a build job is killed mid-way (by `gpurun` memory cap, timeout, or user cancel), the lock file remains permanently. Subsequent runs hang indefinitely in `hrtimer_nanosleep` at 0.3% CPU.
- **Automated Fix**: `dev/gpurun` automatically purges dead locks older than 30 minutes next to `build.ninja`.
- **Manual Recovery**: `rm -f /tmp/okc_*/lock /tmp/moe_w4a16_*/lock ~/.cache/torch_extensions/*/*/lock /okc_cache/torch_ext/*/lock`.
  - [2026-10-30 T3] That glob misses the NESTED harness dirs: the feed-probe / round3z / v3p harnesses build in `TORCH_EXTENSIONS_DIR=/tmp/okc_fp29_ext/<module>/lock` (two levels). Use `/tmp/okc_*/*/lock` too.
  - The 30-min auto purge doesn't help when you rerun right after a kill. Check `fuser <build_dir>/lock` and remove only locks without a live owner.
  - **Which torch matters (MEASURED 2026-10-30 T3):** torch 2.14 (`.venv-judge`) locks with an OS advisory `FileLock` ("Hold an OS-level advisory lock (via filelock) rather than a lock file", cpp_extension). Its `lock` files **stay on disk after every successful load and are harmless**: the lock dies with its process.
    - torch 2.11 (`.venv`) uses the O_EXCL FileBaton above, which hangs on ANY leftover file, including 2.14's harmless ones.
    - Never mix the two venvs on one TORCH_EXTENSIONS_DIR.
    - **TODO after window A (agreed T3 + KernelLab, 2026-10-30):** key each harness's default TORCH_EXTENSIONS_DIR on the full `torch.__version__` (incl. the +cuXXX tag) plus the Python minor version, e.g. `/tmp/okc_fp29_ext_t2.14.1+cu130_py312` (fp_common.py:21 and sibling harness commons). Then no venv, CUDA-tag or Python change can share a dir or reuse stale .so files. Deferred because those files are md5-pinned under the v3p job's asserts.
  - Diagnosis: threads in `hrtimer_nanosleep`, ~0 % CPU, no nvcc children (`cat /proc/<pid>/task/*/wchan`).
- **[2026-10-30 T3] Local MoE-probe runs (round3/round3z/feed-probe/v3p) use `.venv-judge/bin/python`** (torch 2.14.1+cu130, the judge stack), as round3/README.md:57 says.
  - `.venv` (torch 2.11+cu128) fails these load_inline builds with the system GCC: `List_inl.h ... need 'typename' ... [-Wtemplate-body]`.
  - 16 fresh probe builds with 2 workers were OOM-killed at gpurun's 8 G cap. Use `OKC_MEM=12G` (gpurun is still serialized by the GPU lock).
  - An OOM-killed build leaves exactly the stale locks above.

---

## 4. H200 Cloud Development Environment (`remote_dev.sh`)

### Infrastructure Setup
- Single rented H200 SXM node (Nebius instance `plum-chicken-instance-5`, alias `okc-h200`).
- Driver: `h200/remote_dev.sh` running container `okc_dev` from `lmsysorg/sglang:dev-muse-spark-open`.
- Hardware Initialization:
  - GPU clocks locked to 1980 MHz (`nvidia-smi -lgc 1980,1980`) to eliminate thermal boost jitter.
  - Host monitoring daemons stopped (`setup.sh --stop-agents`) to remove background CPU interrupts.
  - Host mount `/okc_cache` preserves Triton IR caches, compiled torch extensions, and model weights across container restarts.

### Queue Lanes & Execution Architecture
To maximize expensive H200 rental time, `remote_dev.sh` implements an asynchronous VM FIFO queue:
- **Exclusive Lane (Default)**: Timing benchmarks, NCU sweeps, and NSYS timelines. Locked exclusively via VM-side `flock` to guarantee zero interference from other processes.
- **Shared Lane (`--shared`)**: Real hardware compute-sanitizer runs, memory checks, and correctness regression suites. Allows up to 2 concurrent jobs.
- **CPU Lane (`--cpu`)**: Checkpoint conversion (`make_tiny.py`), weight verification, and JIT pre-compilation without acquiring the GPU run lock.
- **Multi-GPU Configuration (`--gpus 8`)**: Splits queue into 8 independent hardware lanes with per-GPU flocks (`~/okc_dev/run-gpu<i>.lock`) and isolated `CUDA_VISIBLE_DEVICES`.

### Rental History & Lessons
- **Rental Session #1 (2026-10-25)**: Established initial profiling baselines; confirmed 4.8 TB/s memory ceiling on HBM3e.
- **Rental Session #2 (2026-10-27)**: Refuted wide WGMMA BN=128 (B6), Stream-K at $m \ge 160$ (U2), and one-shot unpooler (U1). Identified SGLang FlashAttention-3 stability.
- **Rental Session #3 (2026-10-27/28)**: Dedicated to MoE graph soak, decode layer o12b soak, attention W1 role profiling, BF16 E0 NCU, and Serving Stage 1 tiny-muse validation.

---

## 5. Automated Tooling & Pipelines

### Automated Submission Pipeline (`dev/submit_pipeline.py`)
- Idempotent script intended for periodic execution (`python3 dev/submit_pipeline.py --once`).
- Enforces human authorization: Submits candidate files only when an existing check run passed all 16 tests, achieved speedup $\ge$ required threshold, and has a cryptographic content hash matching the local working tree (`chash`).
- Automatic Safety Withdrawal: Monitors scored runs; automatically issues `okc withdraw` if a scored run crashes or posts a speedup below the target board row.

### Compute-Sanitizer Best Practices
- **Asynchronous Memory Blind Spots**: On SM90 Hopper architectures, `cp.async` and `mbarrier` synchronization patterns trigger known false-positive race errors in older compute-sanitizer releases. Pass `--racecheck-memcpy-async no` when testing verified warp-specialized pipelines (`problems/attention_decode/REVIEW_grok_r12b.md`). [audit 10-27: was "dev/research/REVIEW_grok_r12b.md"; source `problems/attention_decode/REVIEW_grok_r12b.md`]
- **Resource Isolation**: Never run compute-sanitizer inside shared development environments or concurrently with performance timing. Sanitizer traps inflate register usage and distort warp scheduling.

---

## 6. Multi-Agent & Multi-Model Operational Protocols

Across ~10 agents collaborating in this repository since 2026-10-23:

### Model Division of Labor
- **Claude Opus**: Deep architectural innovation, complex PTX assembler modifications, warp-specialized producer-consumer engines (WV9, MoE r20), and SASS instruction diet reduction.
- **Grok 4.7**: High-throughput parameter sweeps, candidate freezing, rapid sanity checking, and large-scale A/B route testing.
- **DeepSeek**: Independent analytical verification, mathematical proof checking, presubmit audits, and nearby shape risk analysis.
- **Kimi (K2.8 / K3.1)**: Information-theoretic analysis (entropy limits, bit-packing planes), code-plane compression models, and strict pre-submit verification gates.

### The Two Independent Verifiers Protocol
To prevent premature abandonment of viable ideas or wasted effort on flawed premises:
1. Every major idea list must be reviewed independently by **two distinct model families** (e.g. Grok 4.7 and DeepSeek).
2. **VERIFIED**: Retained only if both verifiers keep the item.
3. **DROPPED**: Discarded only if both verifiers independently drop the item with empirical/mathematical justification.
4. **DISPUTED**: If models disagree, the idea cannot be dropped; it must be resolved by physical measurement on hardware (H200 session) or an OKC check run. One model alone never drops an idea.


## Judge toolchain + hardware notes from public forum posts (21:27 UTC 2026-10-27; UNVERIFIED, single sources — verify before relying)
- Judge reportedly compiles with `--use_fast_math` (guild t/37): check numerics/tolerance under approx exp/div and flush-to-zero.
- `setmaxnreg` in hand-written PTX reportedly elided silently, rc=0 (guild t/37). **VERIFIED CAUSE (21:52 UTC, local CUDA 13.4, dev/tools/setmaxnreg_check.sh): ptxas keeps SETMAXREG only in kernels that declare `__launch_bounds__(threads, minBlocks)`; without launch bounds it drops it with info C7508 "'setmaxnreg' ignored; unable to determine register count at entry" (rc=0). Same with --use_fast_math.** Rule: every warp-specialized kernel that uses setmaxnreg must declare launch bounds, and the build must grep the SASS for SETMAXREG. To confirm in the judge image: H200 tier A (1 min). (fsk's consumer was register-capped at 96 with 17 warps.)
- `cuobjdump` shells out to `nvdisasm` (separate package) (guild t/37).
- Judge H200s sustain ~1.70–1.79 GHz (≈900 TF/s BF16, not 989) and 4.42–4.49 TB/s bulk copies (guild t/5 comment) — spec floors are 8–10 % optimistic. Our own judge probes (aa9d638b): TMA bulk 3.7–4.05 TB/s on touched MoE experts, 4.05 on a 512 MB calibration; LDG 3.17–3.61.
- Layer boards grade `stream − carried` (the update), with an adaptive tolerance `min(0.15, max(0.03, 2.5·e4m3_err + 0.015))`; bf16 `PROBE_TOL=1e-3` on single-nonzero rows is a precision/indexing canary (guild t/93).
- Replay-only correctness bugs (guild t/42): mbarrier reuse, missing `fence.proxy.async.shared::cta`, split-K float atomics into self-zeroing workspace — pass synced benches, fail under graph replay.
- Source: dev/research/PUBLIC_RECIPE_beam_discussion_2026-10-27.md.

## A/B protocol: noise vs real (Yannic 2026-10-28 00:28 UTC: "make sure our tests can distinguish between noise and actual improvements. Any actual improvements are worth it.")

Replaces the fixed "adopt at paired ratio ≤ 0.97" bar, which threw away real 1–3 % wins.
1. **Measure on the H200 dev box (judge hardware), paired:** both variants built and prepared in ONE process, CUDA-graph replay, cold-L2 flush + gate, reps interleaved ABAB/BABA (alternate which goes first).
2. **Independent blocks:** ≥ 3 (better 5–6) separate processes. Each is a fresh prepare of both variants, and the block order alternates. A single process's replay spread underestimates the noise.
3. **A/A control:** the base vs a separately built copy of itself, with the same blocks. Its band is the noise floor.
4. **Verdict with `python3 dev/tools/abstat.py result.json`** (JSON: blocks → shape → {A: [...], B: [...]}; optional weights and aa). The CI is the wider of a block bootstrap and a Student-t interval.
   - REAL WIN = the 95 % CI is entirely below 1 and the effect exceeds the A/A band.
   - REAL LOSS = the mirror case.
   - NOISE = no evidence; add blocks or drop it.
   Per-shape REAL LOSS flags regressions.
5. **Adopt any REAL WIN, however small,** if no shape is a REAL LOSS and correctness, soak and sanitizers pass.
   - Judge checks can't resolve < 1–3 % (see judge-noise thresholds), so a check confirms correctness and the absence of a large regression, not a small win.
   - For a judge-side confirmation of a small win, use an in-prepare paired lab (both variants in one judge run), not two separate checks.
6. **MoE seed set (2026-10-29):** the default `4242 + bs` routing alone is not representative; a bs16 dispatch switch won on it and lost 6.5% on judge seeds. Every MoE A/B sets `AB_SEEDS="judge,<bs>:<4242+bs>,..."`, with extra seeds for dispatch/path changes. With `AB_A_PATH=.../cand_vj_hard5.py`, set `AB_AA_OLD="okc_moe_w4a16_v216h5_"` and a unique `AB_AA_NEW`, or A/A fails to build. Template: `dev/research/c1b/job.sh`.

## Proxy-fence rules: CLAIMED (2 model sources agree; not yet verified by us against the PTX text or by a hardware repro) 06:17 UTC 2026-10-28 (two independent sources agree: dev/research/PROXY_FENCE_EVIDENCE_beam_2026-10-28.md, PROXY_FENCE_ANALYSIS_sol_2026-10-28.md)
| pattern | required? | note |
|---|---|---|
| shared memory WAR: generic LDS/ldmatrix reads of a stage → empty arrive → TMA refill | **REQUIRED** (reader threads, before the arrive) | PTX gives an implicit fence only async→generic; CUTLASS skips it only because its consumers are wgmma. One fence may cover several stages |
| same as above, but the reader is wgmma only | **not required** | wgmma.wait_group before the arrive is enough |
| global RAW, same kernel: generic stores → release/acquire flag → TMA load in another CTA | **REQUIRED on the writer side**; the reader-side fence is conservative (Beam: not needed; Sol: ambiguous) | decode K6, MoE hard3/hard5 |
| across kernels / after griddepcontrol.wait | **not required** | kernel completion / PDL wait makes the writes visible |
Status: no hardware failure has ever been observed without these fences. They are spec requirements, which is why we keep them (graph-replay races are the guild t/42 class). Measured cost: decode 0.26 %, MoE small builds 2–3 %, prefill 5.25 % (that one can likely be halved by covering two stages per fence).


## Evidence rule (Yannic 2026-10-28): every model statement, including the orchestrator's and reviewers', is CLAIMED until backed by our own data. In NOTES/KB/reports, label each claim MEASURED (job id / file) or CLAIMED (source). Before a claim drives a decision, find the cheapest measurement that settles it (box job, ncu, block A/B, repro test, or reading the primary source ourselves).

**Our own verification (06:20 UTC, primary source read via raw GitHub, CUTLASS main):** (a) `PipelineTmaAsync::consumer_release` = bare `empty_barrier_ptr_[stage].arrive(...)`, no proxy fence (MEASURED, sm90_pipeline.hpp). (b) CUTLASS's own mixed-input Hopper mainloop (sm90_mma_tma_gmma_rs_warpspecialized_mixed_input.hpp) copies operand A shared→registers with a generic copy atom (`copy_tensors_MK`), then calls `consumer_release` after `warpgroup_wait`, with NO proxy fence anywhere in the file (MEASURED). So NVIDIA's production code does the "generic smem read → release → TMA refill" pattern WITHOUT the fence the two model sources call REQUIRED. Either the hardware makes it safe in practice or CUTLASS carries the same spec gap. Not yet read: the PTX §8.6 text itself (the page is too large for the fetch tool; needs a local copy).

**Fence lowering, MEASURED 06:44 UTC 2026-10-28** (h200/spec/fence-variants/: probe.sh, pipeline_probe.cu = TMA-refilled stage, LDS reads, fence, empty arrive):
| fence after LDS reads, before the empty arrive | nvcc 13.4 sm_90a | nvcc 13.4 sm_100a | judge image nvcc (CUDA 13.0) sm_90a |
|---|---|---|---|
| none | — | — | — |
| `fence.proxy.async.shared::cta` (what we ship) | MEMBAR.ALL.CTA + FENCE.VIEW.ASYNC.S | same | same |
| `fence.proxy.async::generic.release.sync_restrict::shared::cta.cluster` | MEMBAR.ALL.CTA + FENCE.VIEW.ASYNC.S | — | same |
| `fence.proxy.async::generic.release.sync_restrict::shared::cluster::read.cluster` (PTX 9.4, the read-only WAR fence) | **nothing (NOP)** | **nothing** | **rejected: "Unknown modifier"** |
Reading: NVIDIA's own newest compiler lowers the spec's read-only proxy fence, made for exactly our "LDS reads → arrive → TMA refill" case, to NO instruction on Hopper and Blackwell. Our 5.25 % prefill cost comes from MEMBAR.ALL.CTA + FENCE.VIEW.ASYNC.S, which the full fence needs to also order WRITES. The judge toolchain can't assemble the read-only form. Option: `#if CUDA >= 13.4` emit the read-only fence, `#else` emit nothing. That is the identical machine code to what 13.4 produces, and spec-compliant wherever the instruction exists. Valid only at sites whose consumer does READS only (no generic writes into the stage).

**DECISION (Yannic 06:48 UTC 2026-10-28): version-guarded read-only fence at READ-ONLY consumer sites.** Standard macro (use verbatim):
```
// Read-only WAR proxy fence: the consumer only READ this stage (ld.shared/ldmatrix) and now hands it back for a TMA refill.
// PTX 9.4 form; nvcc 13.4 lowers it to no instruction on sm_90a/sm_100a. CUDA < 13.4 (the judge's 13.0) cannot assemble it,
// so emit nothing there: identical machine code (MEASURED, dev/kb/infra.md §Fence lowering).
#if defined(__CUDACC_VER_MAJOR__) && (__CUDACC_VER_MAJOR__ > 13 || (__CUDACC_VER_MAJOR__ == 13 && __CUDACC_VER_MINOR__ >= 4))
#define NP_READ_PROXY_FENCE() asm volatile("fence.proxy.async::generic.release.sync_restrict::shared::cluster::read.cluster;" ::: "memory")
#else
#define NP_READ_PROXY_FENCE()   /* empty: the following arrive/barrier asm already carries "memory" (verify per site) */
#endif
```
Rules: only where every generic access to the stage between the full-wait and the empty arrive is a READ. Any generic WRITE into the stage keeps the full `fence.proxy.async.shared::cta`. Global-memory writer fences (decode/MoE K6) are writes and stay. Every file using it documents a per-site reader/writer table, and goes through the block A/B, sanitizers, soak and reviews again.

**UPDATE 08:19 UTC 2026-10-28 (Grok, MEASURED on nvcc 13.4 SASS; 13.0 still to check):** the 13.0 branch of NP_READ_PROXY_FENCE must not be `asm volatile("" ::: "memory")`. On the judge's 13.0 that empty clobber costs **5.2 %** on prefill (job 0283, REAL LOSS). It adds no ordering, because the following mbarrier.arrive asm already has a "memory" clobber in both prefill and MoE (base does not sink stage loads past the arrive on 13.4). On 13.4 the real read-only fence also hurts: ptxas drains every wgmma group (DEPBAR gsb0 0x0, warning C7513). Revised guidance: where the arrive asm itself carries "memory", the 13.0 branch emits NOTHING (empty macro). Before adopting, verify with a 13.0 SASS dump that base does not sink stage loads past the arrive.


**CORRECTION (2026-10-28, Grok + DeepSeek):** the "5.2 % cost of the empty memory clobber" (jobs 0283/0326/0369) was a TOOL BUG. vj_ab.py `run` ignored AB_B_PATH from commit 237abcd until its fix, so B was prefill hard1 (full fence). Valid job 0371: hard2b vs base = NOISE (1.0001). The full fence in hard1 does cost 5.25 % (job 0231, valid). The macro block above now uses the empty #else. DeepSeek's re-review: the WAR window at the prefill MoE ring is empty by data dependence (the last LDS of a stage is consumed before its release), which is why the read-only fence can be a no-op.

## Local judge compiler (2026-10-28)
`~/.local/cuda13.0/nvcc13` (copy: dev/tools/nvcc13) = nvcc **13.0.88**, the judge's version, from pip wheels: nvidia-cuda-nvcc/nvvm/crt 13.0.88, runtime 13.0.96, cccl 13.0.85. It is isolated from the system 13.4 (clean PATH). Verified: it reproduces the judge box results (full fence = MEMBAR.ALL.CTA + FENCE.VIEW.ASYNC.S; the PTX 9.4 read-only fence is rejected). Use it for every compile-only / SASS / 13.0-vs-13.4 check instead of a box CPU-lane job. Disassemble with /usr/local/cuda-13.4/bin/cuobjdump. Full torch load_inline host builds may still trip the local GCC 15; device-only `-cubin` compiles work. The H200 stays the only GPU target (Yannic): everything that needs sm_90a execution (timing, sanitizers, soaks, gates) runs on the box.
Torch-including sources under the local 13.0 compiler: use problems/decode_layer/rebase/lab/nvcc13_check.py (Opus). It builds a per-run header shim: the cuSPARSE/cuBLAS headers torch includes but the 13.0 wheels lack (taken from 13.4), and it hides glibc 2.41's rsqrt declaration that clashes with 13.0's math_functions.h. That gives a device-only sm_90a compile of each candidate's real builds.

## Pre-flight before queueing (2026-10-28)

REQUIRED before any box job that runs a new candidate (a file this box has not already compiled). A 100-error nvcc failure, a define the host TU never sees, a fence that moved, or a fully unrolled loop that bloats SASS has to die here, in seconds to minutes, instead of in an H200 slot.

```
.venv/bin/python dev/tools/preflight.py <candidate.py> [--base <previous.py>]
```

The tool checks that the Python file parses, that it is under 1 MB, and that the problem's TASK.md entry points (`prepare`, `kernel_fn`) exist. It then runs that file's real build functions — the same sets as `h200/spec/newcuda3/build_dump.py` (attention, each MoE define set, the prefill TU, and `bfp__get_ext` when the file has one). `load_inline` is replaced by a device-only `nvcc 13.0.88 -cubin -arch=sm_90a`, with the header shim from `problems/decode_layer/rebase/lab/nvcc13_check.py`. It runs 3 nvcc processes at once (`--jobs` can only lower that). A MoE or decode TU is 2–3 GB, and 8 at once OOM-killed other work on this 29 GB machine. On this PC, run it under `OKC_MEM=11G OKC_NOLOCK=1 dev/gpurun`. The wrapper's 8G default kills that 3-wide compile (measured 2026-10-28: scope peak hit 8G in under 8s and the kernel OOM-killed it). 11G still fits in the 14G okc.slice, with no swap, and the scope cap kills the compile instead of the desktop. A compile error is a FAIL.

For each kernel it records registers, spill stores, spill loads, stack frame, static smem, instruction count (NOP padding excluded), and the SASS counts MEMBAR, FENCE.VIEW.ASYNC, BAR, SYNCS.ARRIVE, HGMMA, LDS (this includes LDSM), LDG, STG, and SETMAXREG. CTAs/SM is the sm_90 occupancy estimate from those registers, the static smem, and the launch-bounds thread count (`EIATTR_MAX_THREADS`). With `--base` it diffs every kernel and WARNs on: a new spill; register growth that lowers that CTA estimate; instruction count +15% or more; a MEMBAR or FENCE.VIEW.ASYNC count change; SETMAXREG disappearing; an LDS or LDSM that appears after a SYNCS.ARRIVE in the same basic block (the arrive check in `problems/decode_layer/rebase/lab/arrive_check.py`). Exit 0 is PASS, 2 is WARN, 1 is FAIL. Do not queue on WARN or FAIL. The JSON report is written next to the candidate as `<name>.preflight.json`.

Disassemble with `/usr/local/cuda-13.4/bin/cuobjdump`. This does not launch kernels. Timing, sanitizers, and soaks still run on the box.

## Local builds in the judge image (2026-10-28)
The judge image is pulled locally (81.5 GB; repo digest sha256:8cfc5a72…, the same as the box). `dev/tools/localwarm.sh <warm_script> <candidate> [parts]` builds a candidate's extensions on this PC (no GPU needed: dev/tools/localbuild_shim.py reports sm_90a/132 SMs to the build code) and copies the build dirs the box lacks into its cache (/okc_cache/torch_ext). MEASURED: np2g's bf16_proj build is SASS-identical to the box's own build (cuobjdump md5 352e40be…), with a byte-identical build.ninja. np2g attention 27 s, MoE×4 + bf16_proj 1 min 47 s locally. Use it for every new candidate instead of a box --cpu warm build.

### Fence stress RESULT (MEASURED, job 0393, 2026-10-28; dev/research/FENCE_STRESS_2026-10-28.md) — supersedes the read-only-fence DECISION
- Generic shared loads still IN FLIGHT at the consumer's mbarrier arrive are overwritten by the TMA refill on the H200: 24/41 variants dirty (no fence, read-only fence = empty on nvcc 13.0, bar.warp.sync). fence.proxy.async.shared::cta (MEMBAR.ALL.CTA + FENCE.VIEW.ASYNC.S) = 0 errors over 3–9e11 words per cell, twice, eager + graph. Conflict-free reads (stride 16) were clean too, but that proves nothing (8-way conflicts: ~2.5e-6 dirty rate).
- Consequences: **NP_READ_PROXY_FENCE() / np2c / np2ce are UNSAFE**; every freeze builds on full fences (np2b). MoE hard5 vs its no-fence twin: 1.0011 NOISE (0421), so the fences cost nothing measurable there.
- preflight `war` column (inflight_at_arrive, 17:43 UTC): LDS/LDSM in flight at a SYNCS.ARRIVE in the same block (no destination-register read, no MEMBAR). Validated on the 41 stress kernels (fence.full = 0, unsafe = BATCH). `PREFLIGHT_DUMP_SASS=dir` keeps the SASS. Submitted-file audit: dev/research/war_audit/ (hard3 0 sites; np2b 24 / hard5 10 / hard2b 4 kernels flagged; triage in WAR_TRIAGE_2026-10-28.md). Zero-cost fix candidate (arrive address depends on every load's register) under test: job 0430 (stress round 2, variants 41..57).
- **WAR audit outcome (18:15 UTC, triage dev/research/WAR_TRIAGE_2026-10-28.md, Grok; verified by the orchestrator on the source):** exactly ONE real hazard in the submitted files: np2b `skinny_tma_kernel` (vjeux 12-bit projections, 16 instantiations), cand_vj_np2b.py:9653-9663 (ld.shared.v4 x NL -> __syncwarp -> lane-0 empty arrive; TMA refills the slot). MoE hard5 / np2b MoE sites = producer expect_tx arrives or other buffers (Kimi found the same independently); prefill hard2b = generic-store refill or a different slot; attention hard3 war 0. **Fix = consume-before-arrive** (stress 0437: 12/12 clean, no fence needed). preflight `war` counts producer expect_tx arrives too: triage, don't read it as a hazard count.

### abstat per-shape correction (18:19 UTC 2026-10-28, Yannic-approved)
- MEASURED (selftest, simulated 6-block A/Bs, 12 shapes, no real effect): the old uncorrected per-shape rule gave >= 1 "REAL" shape in **30/60** A/Bs; Holm-Bonferroni (family-wise 5 %) + A/A band gives **2/60**, and still flags a real 3 % one-shape loss 19/20. The "no real loss on any shape" rule was rejecting on noise about half the time.
- Now: per-shape verdict = block t-test p-value, Holm over all shapes, plus |effect| > A/A band. `regressions` uses it; `verdict_raw` / `regressions_raw` keep the old rule for reference. The aggregate verdict is unchanged.
- Re-read of moegap 0417 / 0428: 0417's verify-32 sliding loss stands (p 3e-6). 0428's losses on T <= 16 shapes whose CODE IS UNCHANGED also stand (p <= 0.005): a systematic A-vs-B difference in the harness (layout / prepare allocations / dispatch). Open: find it before trusting per-shape deltas on untouched shapes.
- **Correction (19:00 UTC):** the one real hazard site (`skinny_tma_kernel`) is UNREACHABLE on the H200 judge. On sm_90 `old_paths = not (sm90_ and bfp_USE_SK2)` is False (cand_vj_np2w.py:12111): skinny streams aren't built (12165), `bfp__static_choice` maps "skinny" to sk2 or torch (12348), and nearby choices reuse the bucket's sk2 pick (330). The 0235 profiles show only `sk2_kernel` at T <= 32. So the submitted np2b has no LIVE hazard on the judge; np2w (f94e8b59, KernelLab review 28d CLEAN, gate/soak OK, A/B NOISE) fixes off-H200 code only, and is kept as the zero-cost base. Lint caveat: `war` is a same-basic-block lower bound; loads in flight across a block boundary are not counted.
- **abstat v2 INSTALLED (19:15 UTC 10-28; written by KernelLab, reviewed + replayed by the orchestrator; agreed per Yannic's both-agree rule).** Per shape: B/A vs THAT shape's own A/A (Welch on log block medians, Satterthwaite df), Holm over all shapes; the old rule is printed as "(v1: …)", and an A/A-corrected aggregate is printed for info. The aggregate verdict is unchanged. Selftest: harness-offset false per-shape REAL 16/30 → 0/30; power 3 % loss 20/20, 1.5 % win 14/20, 1.2 % win 9/20 (weaker for small per-shape wins). Replay: 0445 np2w all per-shape flags gone (corrected aggregate 1.0001, p 0.79); 0428 none; 0417 b32 sliding q8 loss kept (1.0079, p 1.2e-7).
- **sk2 / sk2f WAR audit CLEAN (19:21 UTC 10-28, KernelLab 28i; analyzer `dev/research/sk2_xblock_war_2026-10-28.py`: CFG + Hopper scoreboard bits, catches load→branch→arrive that preflight's `war` misses).** 0 of 390 SYNCS arrives in the 36 sk2/sk2f instantiations have a shared load in flight on any path. **LOAD-BEARING: the 4 full `fence.proxy.async.shared::cta` at cand_vj_np2w.py:10442 / 10523 / 10560 / 10594 protect 83 load→arrive pairs** (removing them gives 83 hits). NEVER weaken or remove them in sk2 speed work unless every loaded value is register-consumed before the arrive. skinny_tma / wide / gemm90 / gq: 0/0. When gating, count SYNCS.ARRIVE* only (the broad match also hits WARPGROUP.ARRIVE, LDGSTSBAR and a benign moe_fused expect_tx).
  - The 4 load-bearing sk2 fences are OUR hardening: `NotPellew h1 K2`, added to vjeux's sk2, which is unfenced upstream. np2c had replaced 17 h1 K2 fences with `NP_READ_PROXY_FENCE()` (empty on nvcc 13.0), so np2c's 0.29 % "win" came from removing protections that are measured load-bearing. That is a second, independent reason np2c is UNSAFE. The vjeux sk2 WAR fix is a candidate upstream contribution.
- **Harness + abstat v2.1 INSTALLED (19:57 UTC 10-28; agreed with KernelLab, answer 28k; diagnostic 0469, dev/research/harness_diag/RESULT.md).**
  - **ab_block.py:81:** clones + captures in the BLOCK order. The side captured second is ~1 % slower at b1; that used to always be B.
  - **merge_ab.py:** blocks sorted by number; block idx + order go into PARALLEL `blocks_meta` / `aa.blocks_meta` lists, not into the blocks, so old readers are unaffected.
  - **dev/tools/abstat.py = v2.1:** order-stratified per-shape B/A vs the same shape's A/A when the order is recorded (default); `--test paired` pairs by block idx; with no order it falls back to v2 Welch. The aggregate verdict is unchanged.
  - **Simulated power** (KernelLab): 1.2 % b1 win found 4/30 at 6+6 blocks, 19/30 at 10+10; plain Welch under the new harness: 0/30. **Use an EVEN block count, and ~10 blocks when a b1 shape matters.**
  - **Rollout:** 0488 (Opus #2) straddled the switch, so it was cancelled and requeued as 0494; its mixed data is at box:/tmp/ab_h_mixed.

- **2026-10-29 vj_ab order-fix smoke (box job 0512): PASS.** Blocks alternate AB/BA, `_meta` (idx, order) is present on both the ab and aa blocks, and abstat v2.1 takes the order-stratified path. A/A geo 0.9998, band ±0.44% (4 blocks × 6 reps). The default pair (base vs hard5) gave 1.0140 [1.0086, 1.0193], in line with the known hardening cost of hard5 (job 0271: 1.0115). MoE A/Bs from batch 1 onward can be believed.
- **2026-10-29 box output persistence:** job outputs written outside `h200/results/` (e.g. `problems/.../results/` inside the box repo) do NOT persist / come back reliably: the repo tree is re-rsynced by `up`. Opus recovered the 0527 probe numbers from the job log. Rule: box jobs write results under `h200/results/<lane>/` and print the key table to the log.
- **2026-10-29 vj_ab fixed seeds:** vj_ab uses routing seed `4242 + bs`. At bs128/256 those draws contain no expert with > 64 tokens, so changes that only act on split experts (L2R) are invisible to it. A seed knob is being added (opt-in AB_SEEDS; default unchanged).
- **2026-10-29 04:33 UTC, vj_ab seed knob (Opus #1; md5 7b41ca1e → 1b5f45a7):**
  - **AB_SEED_BASE=B:** seed B + bs for the 6 scored shapes.
  - **AB_SEEDS="judge,256:123,…":** only the listed MoE shapes run.
    - `judge` = the judge's case seeds from run 5c409ff9 (`JUDGE_SEEDS`).
    - A shape with one seed keeps the key bsN; with several, the keys are bsN.j and bsN.sSEED.
  - Both knobs record `_meta.seeds` and print `AB_SEED` lines.
  - Unset, the plan is exactly bsN at seed 4242 + bs and `_meta` is unchanged, so outputs are byte-identical and every earlier result stays comparable. Locally smoke-tested: plan parsing and error paths.
  - **The routing for a seed depends on the GPU.** torch's CUDA RNG launch geometry follows the SM count, so seed 4498 at bs256 gives 28 experts with no split on the H200 (probe 0527) but 27 experts with 1 split chunk on the local RTX 5070 Ti.
  - So the judge's case seeds reproduce the judge's routing only on an H200 with the judge image; the box qualifies. The judge's 100 timed calls use fresh inputs (their per-call seed derivation is not visible), so a case seed is one draw of the judge's distribution, not all of them.
  - Find split-expert seeds ON THE BOX: problems/moe_w4a16/bs256/find_split_seeds.py.
- **2026-10-29 vj_ab seed trap: MEASURED, important.** The default seed (4242 + bs) is NOT representative for routing-sensitive changes. c1's bs16 -> WGS switch (MID_MAX_M 15) won on the default seed (0514 0.9878, 0534 0.9794) but LOST on the judge's own case seeds (0549, AB_SEEDS=judge: bs16 B/A 1.063-1.071 in 8/8 blocks). That matches the judge: hard4 1a097aaf bs16 1.845x and c1 77a118a3 1.876x vs MID 1.949-1.990x. The earlier "driver difference" explanation (rebase/HANDOFF.md:7) is superseded: it was the routing draw. **Rule: every MoE A/B runs AB_SEEDS=judge plus the default seeds (and extra seeds for path/dispatch changes) before promotion; a dispatch/path switch needs a win on the judge seeds.**
- vj_ab with AB_A_PATH=hard5 needs AB_AA_OLD="okc_moe_w4a16_v216h5_" (+ any AB_AA_NEW) or the A/A blocks die on the rename anchor and no --out JSON is written (0549 ran AB only).
- **2026-10-29 preflight `war` lint blind spot (DeepSeek review of EG, dev/research/review_eg_deepseek.md):** `inflight_at_arrive` only treats SYNCS.ARRIVE* (mbarrier arrives) as arrive points (preflight.py:175 `is_arrive`). Named-barrier arrives (BAR.ARV) are invisible to it, so "war unchanged" says nothing about loads in flight at a new `bar.arrive`. Check those by reading the code (EG's were safe: the gather never touches ring smem).
- **2026-10-29 WGS codegen sensitivity (Sonnet SASS diff, KB M-REREAD-SONNET).** Any edit that grows the WGS moe_fused kernel text or touches the `Smem` layout re-rolls ptxas's phase-A/B stage-loop schedule: the HGMMA gaps and wait positions move even when the loop's op multiset is identical. MEASURED cost ~0.8 % (the v2z table-only variant). A further ~2 % loss (v3: +1,968 instructions, CALL sites 3 -> 7) has no SASS cause in the executed path; the hypothesis is cold i-cache misses after the L2 flush (unverified; needs an ncu no-instruction / i-cache stall counter). preflight's war / regs / spill checks do NOT catch this. **Rule:** before attributing a WGS loss (or win) to a feature, A/B the same code with the feature switched OFF against the base.
- **2026-10-29 cooperative-launch occupancy is NOT checked by preflight (Kimi re-read arm, box 0611).** cand_rr (WGS at 112 regs vs c1b's 96, plus layout changes) passed preflight (war / regs / spills) and the local check, yet its first bs32 WGS launch failed on the H200 with "moe_fused cooperative launch (mode 1, grid 132): too many blocks in cooperative launch": the resource use left fewer than 1 resident CTA per SM. **Rule:** for any change to a cooperative (grid = #SMs) kernel, verify occupancy >= 1 CTA/SM with the real dynamic smem (cudaOccupancyMaxActiveBlocksPerMultiprocessor, or the box smoke) before an A/B.
- **2026-10-29 LESSON: gate every runtime switch in BOTH states (stack8b submit 29d5090c FAILED).** stack8b's prepare-time O1 self-check sits on its natural error (threshold ~5e-3 vs a measured 5.1-5.4e-3), so O1 was ON in the okc check (84a55bac, passed) and OFF in the submit. The O1-off + rw8 path had never been gated (all gates / soaks / sanitizers ran O1-on) and failed the judge's benchmark recheck on repetition 17 (routing mismatch at T=8). **Rules:**
  - (1) every prepare-time switch (O1, RR, rw8, TG, ...) is gated + soaked + sanitized with each state FORCED on and off;
  - (2) a self-check threshold must have clear margin over the measured natural error, derived from the judge's bounds, or enablement becomes a coin flip across judge runs;
  - (3) the judge re-checks outputs DURING timing repetitions, so a rare race fails a submit even when the tests pass.

## Stamp probes: time intervals with WRITE-ONLY stamps (2026-10-29, Opus #1)
A first-write-wins stamp (`if (*slot == 0) *slot = gtimer();`, e.g. fixedcost STX1) reads its slot before the timer. Under
the judge-style cold-L2 replays (flush before every replay) that read misses, and every interval that ends on such a stamp
carries it. MEASURED consequence: holes finx (box 0589) put pass 2 of the WGS final at 1.4-1.6 us per token round; removing
pass 2's L2 re-read (FFPI, 0614) moved the end-to-end time by only ~0.1-0.3 us per round (A/B NOISE 0.9992).
Rule: for interval timing use plain `slot = gtimer()` stores (one slot per event, per CTA), keep the read-before-write form only
where "first occurrence" is the point, and subtract a stamp-only A/A (same build, stamps vs no stamps) before sizing a lever.
- **2026-10-29 local_check blind spot (DeepSeek, review_reread_kimi_deepseek.md):** `problems/moe_w4a16/unitready/local_check.py` compares only the 3rd launch on the same input, so a race that corrupts early launches, or that depends on changing inputs, can pass locally. Kimi's cand_rr had exactly such a MID race (doneA credited by logical band, stores by permuted unit). **Rule:** treat local_check as a smoke test only; correctness evidence for any scheduling / ordering change must come from the box changing-input soak (soak_change, every replay checked) plus synccheck.

- **2026-10-29 debug-stamp slot overlap (Opus #1, round 2):** in a TINY / OKC_UR build with OKC_DEBUG=1, c1b's TG stamps
  write `dbg[G*8 + 4c + 0..3]`. make_stx.py's STX slots `dbg[G*8 + 16c' + k]` share that region, so slots k = 0..7 of
  CTAs 0..32 can hold another CTA's TG B-entry stamp. Affected: the bs1 rows of 0564 (`stx_c1b`), including first_w and
  first_b. bs8 / 16 are clean (no UR).
  - **Rule:** a stamp probe gets its own dbg layout and does not enable OKC_DEBUG (round2/make_stp.py: OKC_STP,
    `dbg[c*32 + k]`, `#error` if both are set).

### ptxas reschedules the skinny MoE hot loops for ANY source edit (2026-10-29, Opus #1, round 2 C1 builds)
MEASURED (judge nvcc 13.0, preflight SASS dumps), with problems/moe_w4a16/round2's loop diff: the HMMA-loop windows of the
phase A / B consumer loops of c1b's TINY / TINY2 / MID kernels:
- A prefetch inside the B loop, a call between the two phases, or a block in the WS helper: the hot loops' opcode order
  changes (ratio 0.49-0.98 vs c1b), even with registers and loop lengths unchanged.
- **Changing one constant** (C1's K: 3 vs 0, the same code otherwise) also reorders them (ratio 0.82-1.0).
- The WGS edit that kept its main loop byte-identical (FFPI) was AFTER the loops.
- **Rule:**
  - "SASS unchanged outside the edited block" is only a realistic gate for edits after the hot loops.
  - Any other candidate's A/B carries a **codegen twin**: the same source with the feature disabled at run time through an
    opaque value (`p.zero`), timed as its own arm. ON - twin = the feature; twin - base = the reschedule.
  - A define-only change's twin is the base itself.
  - This may also explain part of the old "skinny fragility" losses (TG at bs8 / 16, FAST1=3, route1).

### Prepare-time self-checks must copy the judge's metric exactly (2026-10-29, stack8d)
- stack8d's O1 check measured the "update" as s2 - a2*s1. The judge (decode reference.py:651-659) uses s2 - a1*a2*stream, with the INPUT stream, so its update includes the attention part.
- At T=1, local_start 96 almost no routes are local, so our denominator was ~0. The check failed on the box (update 0.646) and would have switched O1 off on every judge run.
- KernelLab's extra gate condition caught it: the check's own success line must be present, not just the lab force.
- Rules:
  - compute every prepare-time tolerance with reference.py's own formula (carried term, alphas from residual_coefficients);
  - before box time, emulate EVERY metric of the check at every case it runs, not only the suspected one;
  - forced-state lab copies must also require the check's own pass line.
- Same batch: the new judge_soak.py crashed at `torch.sum(flush, out=sink)` (TypeError) in every mode. The jobs still showed rc 0 because the job script only echoed the rc.
  - Job scripts must exit non-zero on any failed step or Traceback.
  - A new harness gets a local smoke of its non-kernel paths, plus a 1-rep box smoke as the first line of its batch.

### First job after a VM restart prepares cold (2026-10-29, box job 0626)
- MEASURED: the first decode job after the 11:30 UTC restart prepared in 260 s. The "moe vs Marlin check" phase alone took 231 s, against 8.6-8.9 s for the whole prepare on a warm box.
- That pushed prepare past the deadlines: v18 skipped at 260 s (deadline 150 s), RR check not run (np_rr_ok None), O1 off. The job ran the plain no-RR path and still printed OK.
- The next job (0627) prepared warm and ran the full O1 + RR path.
- Rule: after every VM restart, put a throwaway job first (the s8d `smoke` line does this). Check every gate's `[path]` line for the intended path, and never accept an OK printed on a skipped-check path.
- The judge does NOT show this. In 4 judge logs (v2bw4 72eeacf8 / 98626206, stack8b 84a55bac / 29d5090c) the "moe vs Marlin check" takes ~4 s, builds ~55 s, the np1b prepare 96-99 s, total with v18 117-121 s. RR was on in all 4.
  - So v2bw4's 1.3 % judge spread is NOT caused by skipped checks.
  - The v18 deadline (150 s) leaves ~30 s of margin on the judge.
- **REPEATED 2026-10-31 (window C job 0758, the K=30 skew rate test): the rule above was not applied, and it cost the test.**
  - The batch's first job (0757 preflight) did no decode prepare, so 0758's first-loaded side (s10on) prepared cold. Its 'moe vs Marlin check' ran 22.5 -> 231.7 s (the same ~231 s as 0626), the RR + O1 checks were skipped, and the side ran the `no RR` path.
  - The window-C harness `skew10_rr.py` recorded each call's (path, o1, rr) but never compared it with the expected path (window B's `skew10.py:288` did). So the compare printed OK, and the pre-registered scorer FAILed on that side's unique rows (KB decode `D-WINDOWC-S10`).
  - T3 and KernelLab both reviewed the batch and missed it.
  - **Rule (sharpened):** every A/B, skew or gate job that loads a decode file needs (1) a warm-up load of the same files in the same job or a preceding job after any VM restart, and (2) a hard per-side `[path]` gate (INVALID on a wrong path). A recorded but unchecked path does not count.

### Feed-probe run lessons (2026-10-29, box jobs 0636-0638)
- **Flush must be a READ.** The probe flushed L2 with `flush.add_(1)` (read + write). That leaves ~50 MB of dirty lines, and their write-back lands inside the timed replay.
  - MEASURED: V1 (c1b) bs1 = 38.1 us vs c1b's judge bs1 median ~28 us.
  - The judge only reads a >L2 buffer (moe TASK.md:67).
  - Use `torch.sum(flush, dim=0, out=sink)` (as in ab_block / judge_soak) in every harness.
  - Differences between arms that start identically are fine. Arms with different prologues can hide different amounts of the write-back.
- **The box queue keeps going after a failed job.** The warm-up 0636 failed (rc 1); 0637 / 0638 still ran and finished in seconds.
  - A watcher that stops the VM at the first failure races the remaining jobs.
  - Either cancel the remaining jobs explicitly before stopping, or wait for all of them. Fetch the job logs BEFORE requesting the stop; here they came back empty.
- A warm-up line must use the box-side build path. fp_warm.py is a PC localwarm list, and running it on the box is the likely cause of 0636's failure.
- **Fixed (2026-10-29 ~14:50 UTC), with no box needed:**
  - remote_dev.sh `queue --after-ok ID` adds fail-stop chaining in the worker's claim(). The job runs only if ID ended with rc 0; otherwise it's cancelled (rc 130) without running. Tested locally with a fake queue: failed / missing / cancelled dependencies cancel, done starts, id prefixes resolve.
  - next_window/queue.txt: a LABEL starting with "+" chains that line to the previous line's job.
  - h200/batch_watch.sh RESULTS_RELDIR ID...: wait in order; cancel the queued rest at the first failure; fetch results + non-empty job logs (3 tries) BEFORE re-arming HOLD_START and stopping the VM.
  - The box worker picks up the claim() change at the next `up`.
- **Hardened per KernelLab 29zk (2026-10-29 ~15:15 UTC):**
  - batch_watch only counts a job's real end state (read back from `jobs`). A wait exit of 124 / 255 while the job is still queued / running keeps waiting (ssh blips); after 2 wait timeouts the job is cancelled --force and waited for.
  - A failed fetch writes RESULTS/LOGS_MISSING + a vmctl.log line before the stop.
  - claim() cancels a job whose dependency prefix is ambiguous, or whose dependency is still queued at or after its own id (head-of-line guard, self-dependency included). Tested locally on a fake queue.
- 29zl nits taken:
  - batch_watch writes each job log to .tmp and keeps it only if non-empty, so a retry can't overwrite a good log.
  - The claim() head-of-line guard applies only within one kind (cpu vs gpu), because scan() offers the first queued job of each kind independently. Tested: a gpu job after a later cpu job waits; a cpu job after a later cpu job is cancelled.
- batch_watch.sh takes INDEPENDENT groups separated by `--` (2026-10-29, after Opus #1 spotted that a failure cancelled every later job, unrelated ones included). Fail-stop applies within a group only.
  - Stub-sandbox test: group 1 A done / B failed / C queued -> C cancelled; group 2 D, E still waited; all logs fetched; rc 1.
  - Use one group per '+' chain in the queue.

### CORRECTION (2026-10-29 17:5x UTC): job 0636 did NOT fail; the watcher's own call did
- `remote_dev.sh wait|log|cancel okc-h200p ID` (host given positionally) failed with "unexpected argument". looks_host() only knew the old alias okc-h200, so okc-h200p was taken as the job id and the command died with exit 1.
- So the fp29 watcher's "0636 rc=1" was that parse error. 0636 actually ended rc=0 (FP_RC:0, 14:33:17Z; log saved as h200/results/feed_probe_2026-10-29/joblog_0636.txt). The empty joblog_*.txt files had the same cause.
- **fp_warm.py on the box was fine.** The earlier "fp_warm.py is PC-only" lesson above is WRONG; ignore it.
- Fixed:
  - looks_host() accepts okc-h<digits><letters> (okc-h200 / okc-h200p / okc-h100);
  - batch_watch.sh uses the --host form everywhere.
  - Verified live: positional wait rc 0, log 64 lines, job_state done.

### Long-batch release lessons (2026-10-29 18:5x UTC)
- **Map labels to job ids by the NEWEST #QUEUED line.** A label can recur (opus-s8d2-def-ab was queued as 0635 at 11:31 and again as 0645 at 18:51). The first-match lookup made the watcher wait on the old 0635 (rc 96); its group held only that job, so nothing was cancelled. Fixed in h200/release_long_2026-10-29.sh (last match wins).
- **Start box watchers DETACHED** (`setsid nohup ... &`). A T3 / Claude restart kills the agent's background tasks. The box-side worker keeps running, but an attached watcher dies, and then nobody fetches the results or stops the VM.
  - batch_watch.sh is idempotent: it only waits / fetches / stops. Restarting it with the right ids is safe.
  - The orchestrator's own monitor can stay attached: if it dies, the watcher still finishes.

### Clock-lock readback gate in `up` (2026-10-29 19:4x UTC; KernelLab wrote it, T3 reviewed + wired)
- **An idle H200 under a WORKING lock reads 1830 MHz, not 1980 (MEASURED 10-27).** rental_mirror/20261027_083818: setup_host.log shows `-lgc` applied ("gpuClkMin 1980, gpuClkMax 1980"), and env_container.json from the same rental reads clocks.sm 1830, P0, reasons 0x1 GpuIdle.
  - So an idle read below 1980 is NOT proof that the lock failed. ncu_proj/ANALYSIS.md §0's "the lock did not take" is unproven.
  - The ncu 1.75-1.80 GHz cycles/duration ratio is still UNRESOLVED (CLAIMED causes: ncu replay gaps leave the GPU at its idle clock, or the two counters' windows differ on short kernels).
- **h200/clock_gate.sh runs in `remote_dev.sh up`,** after the container starts and before the worker:
  - It takes idle reads first; a low idle read gets a loaded readback inside okc_dev. That load is a 1 GiB read-only `torch.sum(x, dim=0, out=s)` loop (the judge flush pattern).
  - The load holds the run lock (`flock -x -n -E 75`); a busy lock skips the gate.
  - A FAIL re-applies `-lgc` / `-lmc` once and reads again.
  - First rollout: a FAIL is loud but does not stop `up` (A/B ratios stay valid; absolute µs are then not judge-comparable).
  - Results: ~/okc_dev/clock_gate (+ .log), a "clock gate:" line in `status`, and an "up: CLOCK_GATE ..." line in vmctl.log.
- **devbox_ensure.sh now keeps the whole `up` output** in h200/results/up_logs/up_<UTC>.log. It used to go to /dev/null, which is why the 18:48Z lock state could not be checked.
- **T3 review fixes to KernelLab's first version** (dev/research/clock_gate_review/, gate_t3_fixes.diff):
  - The loaded samples now wait for the load's "ready" line. The 0.8 s fixed delay could sample before torch import + CUDA init had finished.
  - The memory-bound load replaces a sustained 8192^3 GEMM, which can trip SwPowerCap although the lock holds (CLAIMED).
  - Zero parsed samples is a FAIL, never a PASS; an unparsable first read is UNREADABLE.
  - Test lesson: my own first load called `torch.sum(x, out=s)` without `dim`, which is not a valid overload. The local fake-docker test caught it before the box did.
  - Tested locally (RTX 5070 Ti via a fake docker wrapper): UNREADABLE, load-never-ready, no container, --warn-only, a real loaded readback (2827-2835 MHz under load vs ~400 idle), the PASS branch, the up-body FAIL → re-lock → WARN path and the busy-lock skip. The box path is not tested yet: the next `up` is its first run.
- **Jobs can't read the gate file:** ~/okc_dev is not mounted in okc_dev. A job that needs clock evidence samples nvidia-smi inside the container itself, UNDER load.
- **Batch release is now one reusable script:** `bash h200/release_batch.sh h200/batches/<name>.spec [--check]` (spec = NAME, GRP groups, RDIRS, optional WARM).
  - It is release_long_2026-10-29.sh's proven steps, plus a validation that runs BEFORE anything starts: every label #HOLD exactly once, no duplicate label, no other pending queue line, dirs under h200/results/, WARM files present.
  - It also stops the VM if devbox_ensure fails after the VM came up.
  - `--check` tested 2026-10-29 (good + bad spec; no side effects). The release path is untested until the next window.
- **MEASURED 2026-10-29 20:04Z, the clock gate's first real run: the dev box H200 runs at a flat 1830 MHz, idle AND under load.**
  - This holds after `-lgc 1980,1980` (which reports success) and after a re-lock. No power / thermal event bits.
  - Confirmed by the r2c jobs (n=120, min = max = 1830) and by the stamp clock job (exit 4).
  - So EVERY past box timing ran at 1830 MHz. A/B ratios are valid, but absolute us are not 1980-equivalent. The judge's clock was never measured.
  - Probes now use stability rules (median >= 1800, steady) instead of a 1950 floor.
- **2026-10-30 morning window lessons (jobs 0664-0677):**
  - **Cold first decode prepare, AGAIN:** the morning spec had no decode warm-up line, so the stack8d stamp copy prepared cold (267 s) and ran O1 OFF / RR OFF, which invalidated the re-stamp comparison. RULE: every spec with ANY decode job puts `t3-s8d-warm` (s8d_jobs.sh smoke def) first in queue order. release_batch.sh should check this.
  - ~~Queue order is not strictly id order across groups: 0666 ran before 0664.~~ **CORRECTED 2026-10-31 (T3, MEASURED from the job logs'
    own start / end stamps in h200/results/morning_2026-10-30/joblog_*):** 0664 08:14:31-08:15:01, 0665 08:15:03-08:15:39, 0666 08:15:41-08:15:47,
    0667 08:15:50-08:20:55, 0668 08:20:57-08:21:55 = strict id order. The old reading came from watch.log, whose `rc=` lines are the watcher's
    POLL times. The worker is FIFO by id for exclusive jobs (remote_dev.sh header), and the flush enqueues in queue.txt FILE order, so the file
    order is the run order. '+' is still needed where a job must not run after a FAILED predecessor (fail-stop), e.g. the A/B after the warm-up.
    release_batch.sh `--check` (0b, 2026-10-31) now fails when the spec's labels are not in GRP order in queue.txt or a '+' differs
    (dev/tools/queue_block.py moves the lines into one ordered block).
  - **A false LOGS_MISSING:** jobs cancelled while queued never write a log. batch_watch should treat cancelled + empty log as complete.
  - **Serving:** the vendored serving/sglang tree is source-only and lacks the image's compiled Rust extensions (rust_tree_core). Every "our tree" server died at startup. A determinism request got HTTP 400 from the image server. Both are sent to the builder.
- **2026-10-30 09:58Z: keeper vs release race.** The keeper re-armed HOLD_START in the same second release_batch lifted it, so the start failed with rc 7 (nothing billed). release_batch now touches h200/WANT_BOX before lifting HOLD_START and removes it right after the start attempt.
- **2026-10-30 window 3:** the decode chain stopped at the stack9 bitid gate (0680). Its 3-call stack8d noise floor was 0 at some shapes, while stack8d varies by up to 4e-3 between its own calls (float atomics). The ids were identical everywhere and the reference was OK, so this was a false fail. RULE: a bitid float gate must use a properly sampled noise floor (>= 10 calls) or compare ids + reference only.
  - The batch then ended before the approved decode rerun was queued (my miss). Queue follow-ups the moment they're approved, while the VM is still up.
- **2026-10-30 11:18Z: likely a spot PREEMPTION mid-batch.** ssh timed out while Nebius still said RUNNING; ~2 min later the state was STOPPED with no stop from us. The keeper then saw 'STOPPED with 6 jobs pending' and tried a START (blocked only by the next HOLD_START).
  - Lessons: preemptible windows can die mid-A/B, so keep long A/B chains short or split them into independent groups.
  - When a VM stops unexpectedly, kill the watcher and re-arm HOLD_START at once, or the keeper restarts it for the pending jobs.
  - **2026-10-30 19:56Z, window A release: a STALE job from the preempted batch ran first.** The box worker's job state lives on the VM disk, so on the next start it resumed 0702 (s10-bitid, never chained, still `queued` after the 11:18Z preemption). It ran ahead of window A's 0703+ (lower id = first), cold (before the decode warm-up).
    - Caught at once from the `devbox: queue: 3 queued` line and killed with `cancel --force` after 1m50s. Not part of the approved batch.
    - release_batch.sh only checks the LOCAL queue.txt.
    - **TODO (agreed with KernelLab 30v; after window A):** after the start and before the unhold, list the box's queued/running jobs (stale by definition at that moment), with KernelLab's 4 changes:
      1. only when release_batch itself started a VM that was STOPPED;
      2. plain `cancel` for queued jobs, `--force` only for a running one, then re-list and ABORT the release if any survive;
      3. log to the window's results dir (h200/results/<NAME>/);
      4. also fix the preempt/stop path (keeper UNEXPECTED STOP / batch_watch), so leftover queued jobs can't resume at the next start.
    - Until then, read the `devbox: queue:` line of every release and cancel strays by hand.
  - **FIXED as the keeper default (KernelLab 30d):** on an unexpected STOPPED with jobs pending and no fresh WANT_BOX, the keeper re-arms HOLD_START, logs 'UNEXPECTED STOP ... NOT restarted' and exits. Only a fresh WANT_BOX (set by release_batch around its own start) allows a keeper start.

- **2026-10-31 00:35 CET, window B release: the clock gate can NEVER pass on this box, so CLOCK_GROUPS held most of the batch.**
  - The gate's target is the `up` lock request (sm=1980, tol 15). The box runs a flat 1830 MHz, idle and loaded (this gate: 5/5 idle and 5/5 loaded reads at 1830-1830). So `CLOCK_GATE FAIL` is the normal reading.
  - The window-B spec put CLOCK_GROUPS 7-28 (all timing jobs) behind the gate. release_batch held all 22 of them; only groups 0-6 + the power tail ran. T3 and KernelLab both missed this in review.
  - **Fix used:** a part-2 spec (`h200/batches/windowB2_2026-10-31.spec`, CLOCK_GROUPS empty, same lines) released at once on the running VM. Both parts' detached watchers were stopped by hand and replaced by ONE `batch_watch.sh` with all job ids (0718-0756) and every RDIR, so the VM stops only after both parts. Logged in vmctl.log.
  - **Rule until the gate is fixed:** never use CLOCK_GROUPS with the 1980-target gate. Each timing job's own P4 100 ms clock log decides validity.
  - **TODO:** gate verdict "STEADY" = loaded reads ≥ 1800 and min = max (the probes' stability rule), PASS vs the target only where a lock actually holds. The `--cpu` lane starts at once, not in file order (remote_dev.sh docs), so cpu warm jobs overlap the first GPU jobs.

- **2026-10-31 06:53Z, window C start failed: `up`'s repo rsync returned rc 24** ("file has vanished: .git/objects/pack/tmp_pack_*"): a git temp pack deleted mid-copy by a concurrent commit / push (KernelLab and T3 both commit). `remote_dev.sh up` treated it as a hard failure, so release_batch re-armed HOLD_START and stopped the VM (~2 min billed, nothing ran). **Fix:** `sync_repo` accepts rc 24 with a warning (remote_dev.sh 85960431); every other rc stays fatal. **Rule:** no git commit / push while a release's `up` syncs (~3 min); retry only after an hour (Yannic's once-per-hour rule).

- **2026-10-31 07:1xZ, window C power falsifier: `nvidia-smi -lgc 1400,1400` locks the H200 at 1410 MHz (a supported clock step), so the exact-match gate (`--tol 0` at 1400) failed on every sample and `release_locked.sh` ABORTED before any arm ran.**
  - MEASURED: 20/20 idle and loaded reads at 1410 MHz. `-lmc` printed 'not supported; use --lock-memory-clocks-deferred'.
  - The abort path worked: labels re-held, clocks restored to 1980/3201 (read back), final watcher fetched + stopped the VM.
  - **Rule:** lock targets must be supported steps (`nvidia-smi -q -d SUPPORTED_CLOCKS`), and the gate compares with the read-back value of the lock, not the requested number. A rerun needs Yannic's OK (low priority: the power lead is closed by measurement).

### ncu clock + graph mode on the box: MEASURED 2026-10-30 (window A job 0717, C7; stack8d T1 sliding; h200/results/c7_ncu_clock/)
- **ncu's default `--clock-control base` underclocks the H200 to ~1430-1500 MHz** (nvidia-smi reads 1500 during the passes). Kernels come out 4-18 % slower than with `none` (mean ×1.103). Latency-bound kernels suffer most: attention ×1.17, _boundary2 ×1.18, MoE ×1.12, qkv ×1.11, pooler ×1.04. **Always pass `--clock-control none` on this box** (it runs at a flat 1830 anyway). With `none`, ncu's cycles / duration reads 1742-1824 MHz; the gap to 1830 is ncu's fixed per-kernel overhead.
- **Node mode sums to 83.3 µs per replay vs 69.9 µs clean graph replay (+19 %)**: each node is replayed alone (cold L2 with cache-control all, no PDL overlap) plus a fixed overhead. Per kernel vs nsys in-graph: moe 24.5 vs 22.2, pooler 20.5 vs 18.7, qkv 11.7 vs 9.9, o 8.6 vs 7.9, attn 6.0 vs 5.9, bnd2 6.0 vs 5.1, un 6.1 vs 4.8 µs.
- **`--graph-profiling graph` WORKS on our PDL graphs** (and so does the `--nvtx --nvtx-include "range/"` variant): one workload result per graph, 1 pass, in-context counters, e.g. the whole T1 layer reads 163.7 MB from DRAM cold (node-mode sum 156.3 MB). **Its duration is NOT timing:** 218-450 µs vs 69.9 µs. Use it for whole-layer counters only. Per-kernel in-context behaviour comes from nsys `--gpu-metrics-devices` and in-graph stamps, not ncu.
- c7_sum.py printed no rows for the graph modes (column parse); the raw values are in graph_*.csv.

## Equal-work comparison of judge checks (Opus SOW lane, 2026-11-02; MEASURED method)
- Every judge job draws its own case seeds, so per-shape MEDIANS across jobs compare different routings. Within one job, bs8 MoE runs ranged 52-98 us.
- Inside one job, our per-run time tracks SGLang's paired per-run time at r = 0.985-0.996. So regress ours on SGLang's per run (from the job's profile JSON `runs_ns`) and compare files at EQUAL WORK. The residual is 1-2 us.
- Sanity check: identical WGS code in two jobs agrees within 0.5 us at bs16.
- Use this for any A/B from judge checks, instead of comparing medians or one-check speedups. The single-check decode speedup swings about +-1 % with identical code.
- Example (decode v1s, equal work): p3_sow2 121.5, C1 120.2, C2 127.9, PT 118.7 us. So C2 is a real regression and PT a real gain of about 1.1-1.5 us. Neither shows clearly in the headline speedup.
- Code and notes: problems/moe_w4a16/smallt_onelayout_20261102/NOTES.md (equal-work regression section).
- CAVEAT (T3, 11-03, decode): with the decode-aware copy dev/tools/equal_work_regress_any.py, shapes with IDENTICAL code moved 3-5.5 us between two decode jobs (beyond +-2se). So for decode, treat |delta| < ~5 us as noise. MoE-board fits are tighter (identical code within 0.05-0.4 us at bs16-256).
