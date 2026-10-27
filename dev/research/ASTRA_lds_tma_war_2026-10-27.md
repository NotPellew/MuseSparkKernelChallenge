# LDS → TMA stage-reuse review, 2026-10-27

**Disposition: add explicit consumer-side WAR proxy fences to frozen FA's two wsk release paths and to the retained PT LoadRing branch.** This is a source/PTX-contract finding. The unmodified r20 FA specialization compiled successfully for sm_90a, and its inspected SASS does **not** exhibit an empty arrival overtaking an unfinished LDS of the released stage. These two conclusions must stay separate.

**Concurrent-edit note:** another writer changed `wsk_post.py` during this review. At **17:41:35 UTC**, the working file has the two proposed fences at lines **547 and 604**, with `WSK_PFENCE` now defaulting to **1** at line **25**. Its verdict for these sites is therefore **FENCE PRESENT** under the default build. The earlier intermediate revision defaulted the guard to 0; that was changed during final verification. Do not duplicate the two W insertions. W is being edited concurrently, so this is a timestamped source observation, not certification of the other writer's eventual build. The frozen FA file and all four other candidate files remained unchanged. The report's detailed W references describe the review-start snapshot, which exactly matches frozen FA; current-W references are explicitly labeled.

This narrows and corrects the unconditional “CORRECT” conclusion in section (b) of `ASTRA_moe_r20_protocol.md`: its WGMMA operand-lifetime analysis remains useful, but it did not separately discharge the **generic code/scale read → async-proxy weight overwrite** obligation. In particular, it overstated what WGMMA's implicit completion fence establishes for earlier, separate LDS operations.

This reviewer added only this report to the repository and did not edit existing source. No GPU execution, GPU timing, graph replay, or `okc` command was performed. `ARGON_lds_tma_war_2026-10-27.md` was not read. Compilation and disassembly artifacts are under `/tmp/astra_lds_tma_war_20261027_e23smspl/`.

The [jakozaur forum report](https://guild.1nterface.ai/t/42) motivated this review. The browser fetch timed out; its stage-count/error-rate observations are treated as **user-supplied third-party evidence**, not measurements independently verified here. In particular, the reported clean four-stage run is not a correctness proof for our four-stage FA configuration.

Source aliases and line numbers below refer to the review-start snapshots:

| Alias | File |
|---|---|
| W | Review-start `problems/moe_w4a16/r20/wsk_post.py`; preserved as `/tmp/astra_lds_tma_war_20261027_e23smspl/wsk_post.reviewed.py` |
| F | `problems/moe_w4a16/r20/cand_r20_fa.py` |
| A | `problems/attention_decode/cand_r12_frozen_c.py` |
| D | `problems/decode_layer/cand_o11a_cz_frozen.py` |
| M | `problems/moe_w4a16/cand_r19_fc.py` |
| P | `problems/prefill_layer/r10/cand_r10_f5.py` |

The entire review-start W file occurs verbatim in F: F:3694–5069, with **F line = W line + 3693**. This equality no longer describes the concurrently edited current W. M's `CUDA_SRC` and `_MKW_CUDA` literals equal F's corresponding literals, at the same line numbers. D's embedded MoE CUDA has unrelated norm-type differences, but the reviewed LoadRing and producer code is identical, with **D line = M line + 1143** for that code.

| Kernel / ring | Verdict for this WAR question | Evidence / exact disposition |
|---|---|---|
| wsk weight code/scale ring, both fused phases | **MISSING → add at W:543 and W:599; F:4236 and F:4292** | Insert before the existing warp synchronization, in every consumer lane. The corresponding empty arrivals are W:544/600 and F:4237/4293. See the dependency and SASS qualifications below. |
| Current W after the concurrent edit, observed 17:41:35 UTC | **FENCE PRESENT** with its default `WSK_PFENCE=1` | Calls at current W:547/604, before synchronization at 548/605 and arrivals at 549/606. Default at current W:25. A build overriding the flag to 0 removes this protection. No additional insertion is needed at these sites. |
| wsk activation B ring | **NOT NEEDED** as an additional LDS → bulk-refill fence | Refills are ordinary `cp.async`, W:89–90, 432–453. Keep the existing producer publication fences W:397/450 and the consumer WGMMA completion waits. |
| MoE `moe::LoadRing`, PT branch, M and its copy in F | **MISSING → add at M:512 and F:512** | Every reading thread must fence after the code/scale load loop, before its empty arrival. This branch is retained in source but absent from the frozen compiled variants. |
| Decode embedded `moe::LoadRing`, PT branch | **MISSING → add at D:1655** | Same branch and same insertion. Also absent from the frozen compiled variants. |
| MoE `moe::LoadRing`, BK branch, M/F | **FENCE PRESENT** | M/F:470, after the prior readers' warp rendezvous at 526, before lane 0's bulk refills at 474–475. This ring has no consumer empty-arrival handoff. |
| Decode embedded `moe::LoadRing`, BK branch | **FENCE PRESENT** | D:1613; reader rendezvous D:1669; bulk copies D:1617–1618. Also not selected by the frozen compiled variants. |
| MoE `mkw` (the port of prefill's `ckw`), M/F | **NOT NEEDED** for generic-read → refill WAR | Ordinary `cp.async` writes at 2718–2720, 2984, 2991–2992. Existing fence at 3023 publishes B to WGMMA. There is no separate `ckw` namespace in M. |
| Decode embedded `mkw` | **NOT NEEDED** for this WAR | Ordinary copies D:3674–3675, 3940, 3947–3948; publication fence D:3979. |
| Attention WV9 raw K/V and TU Q rings | **NOT NEEDED** for generic-read → refill WAR | `cp16` is ordinary `cp.async`, A:5826–5831; loader waits/reissues at 6289–6340. It is not bulk/TMA. |
| Attention SL PIPE | **NOT NEEDED** | Ordinary `cp.async`, A:1871–1878, 2332–2336. Tiles have separate storage, not an empty-barrier-controlled TMA refill ring. |
| Decode WV9 raw K/V and TU Q rings | **NOT NEEDED** for generic-read → refill WAR | Same ordinary-copy mechanism, D:10085–10090, 10543–10594. |
| Prefill `ckw` weight/scale/activation ring | **NOT NEEDED** for generic-read → refill WAR | Ordinary copies P:3541–3548, 3707–3718; existing WGMMA publication fence P:3736. |
| Other retained hand-written ordinary-copy rings in these files | **NOT NEEDED** for this bug class | A: C1/WV/WV8; D: C1/SL/SL2/WV8 and non-BK/non-PT MoE; P: FX/CK. No additional bulk-to-shared writer was found. This does not certify unrelated synchronization properties. |

`NOT NEEDED` is specific to the requested read-before-refill fence. It does not authorize removing fences that publish generic **writes** to WGMMA, or replacing completion waits with fences. `cp.async.bulk.prefetch.L2` occurrences do not write a shared-memory ring and are excluded for that reason.

## The PTX contract and the r20 dependency

The relevant distinction is the **access proxy**, not whether an instruction name contains `async`. Ordinary `ld.shared` and non-bulk `cp.async` use the generic proxy. Bulk copies use the async proxy. PTX requires proxy synchronization when ordering accesses through these different proxies; the rule is not limited to a store followed by a load. The old generic read and the next bulk write are conflicting accesses to the same bytes. A release/acquire empty-barrier handshake alone is not the specified cross-proxy fence. See [PTX 9.4 §8.6](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#proxies), [bulk async proxy](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#async-proxy), and [proxy-fence semantics](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#parallel-synchronization-and-communication-instructions-membar-fence).

For W/F, the exact path is:

```text
consumer: full wait -> LDS codes/scales -> decode A registers
          -> RS-WGMMA -> commit -> wait covering the OLD stage
          -> warp sync -> lane 0 empty arrival
producer: successful empty wait -> bulk overwrite of OLD stage
```

The code/scale reads are W:498–499 / F:4191–4192, implemented by W:96–104 / F:3789–3797. The decoded values feed every A fragment at W:503–508, then the RS instructions at W:517. The generator's actual register input constraints are W:1023–1027. There is a real data dependence here: it is incorrect to describe the empty handoff as simply an arrival immediately following unused LDS results.

Each k64 step commits four k16 WGMMA operations and waits to at most one pending group, W:511–521. For the frozen KPS=4 loop, only the **first** step of the next stage releases `prev`, W:585–587. Thus its `wait<1>` covers every group of the old stage. The final release instead follows `wait<0>`, W:592–600. A-register compiler constraints at W:521, 596–597 preserve the register lifetime across those waits. The last code/scale loads of the released stage must supply the decode and A-register operands of the completed old-stage MMA work; this is substantial protection against the reported outstanding-LDS scheduling failure.

What is guaranteed by the WGMMA instruction contracts is register ordering and completion of the selected groups. `wgmma.fence` handles registers, and the completion mechanism permits subsequent use of the operation's results. It is not documented as an all-address shared-memory fence for arbitrary earlier generic loads. See [PTX 8.7 WGMMA register fence](https://docs.nvidia.com/cuda/archive/12.8.1/parallel-thread-execution/index.html#asynchronous-warpgroup-level-matrix-instructions-wgmma-fence), [group wait](https://docs.nvidia.com/cuda/archive/12.8.1/parallel-thread-execution/index.html#asynchronous-warpgroup-level-matrix-instructions-wgmma-wait-group), and [implicit completion proxy fence](https://docs.nvidia.com/cuda/archive/12.8.1/parallel-thread-execution/index.html#asynchronous-warpgroup-level-matrix-async-proxy).

**Review interpretation:** I do not count that implicit fence as a documented generic-LDS → future-TMA fence for the original weight bytes. WGMMA reads register A, not those code/scale shared addresses. Its shared operand is the distinct activation B region. The forward full-barrier completion publishes the previous bulk fill, before these LDS reads; it does not fence their later read-before-overwrite edge. The activation producer's fences are also in different threads and before publication. Therefore the portable, explicit-contract verdict is **MISSING**, with the insertion points above. This is not a claim that the demonstrated dependent LDS/MMA/wait sequence can execute with unready A operands, or that the inspected binary has been shown to race.

There is relevant counterweight to an empirical bug claim: NVIDIA's [CUTLASS SM90 mixed-input RS mainloop](https://github.com/NVIDIA/cutlass/blob/main/include/cutlass/gemm/collective/sm90_mma_tma_gmma_rs_warpspecialized_mixed_input.hpp#L780-L922) similarly decodes shared-loaded A into registers and releases stages after WGMMA waits, without an explicit `fence_view_async_shared` in that mainloop. This supports the practical dependency argument; implementation precedent is not an additional PTX guarantee for the code/scale addresses. By contrast, CUTLASS's [TMA epilogue](https://github.com/NVIDIA/cutlass/blob/main/include/cutlass/epilogue/collective/sm90_epilogue_tma_warpspecialized.hpp) explicitly fences before releasing an independently loaded source tile when its shared storage is not reused for the output.

The only `fence_proxy_async()` calls in the reviewed W snapshot are the activation producer's W:397 and 450 (F:4090 and 4143); its definition is W:95 / F:3788. Neither normal consumer empty-release path executes it in that snapshot or frozen FA. `asm volatile`, a `memory` clobber, the empty inline-asm register constraints, and `fence.mbarrier_init.release.cluster` are not replacements for that missing instruction.

## What the r20 SASS establishes

Built the **unmodified device code**, including the original pure RS-instruction generator, with the frozen specialization:

```cpp
wsk::wsk_gemm<4,1,4,4,32,1,0,1,0,2>
// NC, KS, KPS, S, NTMAX, RW, EP, MINB, PR, GT
```

This matches F:5080–5089, including the default RW=1 and EP=0 from W:1050–1055. The compile-only extraction removes the Torch host-wrapper tail and explicitly instantiates the original device template. It does not import the submission, query a GPU, change WSK_CTRL, shrink the ring, or emulate WGMMA.

```bash
/usr/local/cuda-13.4/bin/nvcc -arch=sm_90a -O3 -std=c++20 \
  --expt-relaxed-constexpr -lineinfo -Xptxas=-v -cubin \
  /tmp/astra_lds_tma_war_20261027_e23smspl/wsk_fa.cu \
  -o /tmp/astra_lds_tma_war_20261027_e23smspl/wsk_fa.cubin
/usr/local/cuda-13.4/bin/cuobjdump -sass \
  /tmp/astra_lds_tma_war_20261027_e23smspl/wsk_fa.cubin \
  > /tmp/astra_lds_tma_war_20261027_e23smspl/wsk_fa.sass
```

Toolchain: CUDA 13.4, nvcc V13.4.92. Result: 88 registers, zero stack, zero spill loads/stores. Additional source-annotated disassembly was produced with `nvdisasm -g -c`. This is the local extracted-device build, not a retrieved judge cubin.

All twelve consumer empty arrivals use the empty-array offset `0x34020`. The six inlined task bodies have the following wait/arrival pairs (instruction PCs in hex):

| NTC / emitted body | Steady release: wait≤1 → empty arrive | Final release: wait≤0 → empty arrive |
|---|---|---|
| 8 / first | `3910 → 3960` | `47e0 → 4830` |
| 16 / first | `55f0 → 5640` | `64c0 → 6510` |
| 32 / first | `7790 → 77e0` | `8670 → 86b0` |
| 8 / second | `a8a0 → a8f0` | `b730 → b780` |
| 16 / second | `bfe0 → c030` | `ce70 → cec0` |
| 32 / second | `d900 → d950` | `e790 → e7e0` |

Example: the first body has `LDS.128 R16` at `3450` and `LDS.64 R28` at `3470`. Their results are consumed by decode instructions (`SHF` from `34a0`, scale `PRMT` from `35f0`) and then by the register-A HGMMA instructions through `3900`. `WARPGROUP.DEPBAR.LE gsb0, 1` is at `3910`, followed by the old-stage empty arrival at `3960`. The LDS at `3970` belongs to the **current** stage's next k64 step, not the released previous stage. An arrival appearing before that later LDS is intentional, not the reported bug.

The loop backedge has already issued all four old-stage groups, and the first new-stage group makes the final old-stage group fall outside the allowed one pending group. Terminal arrivals instead follow the zero-group drain. Reading the data dependencies and these control paths, I found **no empty arrival that can outrun the released stage's still-needed LDS in this build**. There is no consumer `FENCE.VIEW.ASYNC.S`; the absence of the problematic schedule is due to the emitted dependence/completion sequence. This result neither measures back-to-back graph reliability nor establishes the shared-memory proxy contract for other compiler schedules or configurations.

## Other rings and active-route coverage

**PT LoadRing is the direct structural match.** M/F:509–510 load codes and scales, and M/F:512 immediately arrives on empty and returns. D:1652–1655 is the same sequence. The arrival address/count does not depend on the loaded words; their subsequent decode/MMA use occurs in the caller, after this release. The producer waits at M/F:653 / D:1796 and bulk-refills at M/F:661–664 / D:1804–1807. There is neither a reader fence nor a post-acquire producer fence. All NW×32 reader arrivals are counted, but counting unfenced arrivals is not a proxy bridge. Unlike wsk, this branch has no intervening wait on dependent MMA work to support the practical argument.

These PT/BK branches are **dormant in the inspected frozen builds**. M/F:1992–2025 and D:3096–3122 contain no DSSE with the BK bit `1<<20` or PT bit `1<<21` set; the generic-scale fallback also sets neither. Their defaults do not enable these bits either (M/F:2049–2071; D:3153–3171). The missing PT fences still belong in the repair list for the retained candidate code, but they are not evidence that the currently selected MoE/decode kernels execute that path.

**BK already bridges the proxies on the refill side.** Its readers execute `__syncwarp()` after the LDS loop, M/F:523–526 / D:1666–1669. The next refill executes the leader's explicit proxy fence at M/F:470 / D:1613 before `bulk_g2s`. The leader is also a reader and participates in that warp rendezvous. This is a different protocol from a producer warp seeing an unfenced empty arrival; there is an explicit cross-proxy fence on the post-reader-synchronization/pre-bulk path. No new empty-release fence is needed there.

**WV9 is not a TMA loader.** A:5828 / D:10087 is ordinary `cp.async.cg.shared.global`. `cp.async.mbarrier.arrive.noinc` tracks those copies; it does not change their proxy. The transposer's generic raw-V loads precede its existing publication fence A:6484 / D:10738 and its full/empty arrivals A:6486–6487 / D:10740–10741. The consumer release lambdas A:6569 / D:10823 contain no fence, but the refill is generic, so the requested generic→async-write WAR does not exist. The transformed V tile is written by generic `sts32`, and its publication to WGMMA is a different edge. Keep its existing publication fences and the QK/PV waits, including the waits before A:6803/6840/6852 and their decode equivalents. TU Q uses the same ordinary-copy helper and releases after its final QK. This review does not reopen the separate WV9 publication review.

**SL PIPE fills distinct tiles once.** A:2332–2336 issues ordinary copies into `sb + k*8192`; A:2427 waits on that tile's landed barrier before consuming it. A:2450–2451 drains copies and synchronizes before the shared storage is repurposed. There is no TMA ring-slot overwrite to fence. The retained SL/SL2 versions in D likewise use ordinary-copy helpers D:6666–6668 and 7914–7916. Their cluster partial-result communication is not a bulk/TMA refill ring.

**mkw/ckw refills are generic.** M/F:3022–3028 and D:3978–3984 wait for copies, execute the existing publication fence, synchronize the CTA, and refill the older slot. WGMMA completion protects activation-B lifetime; the CTA synchronization orders ordinary generic code/scale reads before ordinary-copy refills. P:3734–3739 does the corresponding stage-level sequence for ckw, with its LDS at 3751–3752 and WGMMA wait at 3782. No new consumer-release proxy fence is required for these generic refills.

The source inventory covered every embedded CUDA string containing async copies in the six requested files. The only explicit global→shared bulk-copy helpers are wsk and the MoE LoadRing helper; no `cp.async.bulk.tensor` ring is present. This is not an audit of generated code inside external PyTorch, Triton, SGLang, or cuBLAS fallback implementations.

## Exact insertion list

All positions mean **insert before the existing line in the review-start snapshot**, not after earlier insertions have shifted numbering. Existing helper definitions already emit `fence.proxy.async.shared::cta` with a `memory` clobber; no new helper is necessary. The two W insertions have since been added conditionally by the concurrent writer; use the current-W note above instead of inserting them again.

| File | Insert before | Exact code / participation |
|---|---:|---|
| W | **543** | `fence_proxy_async();` inside `if (rel >= 0 && !(WSK_CTRL & 1))`, before `__syncwarp()`, executed by every consumer lane. |
| W | **599** | `fence_proxy_async();` after the terminal wait/register-lifetime block, before `__syncwarp()`, executed by every consumer lane. |
| F | **4236** | Same steady-release insertion as W:543. |
| F | **4292** | Same final-release insertion as W:599. |
| M | **512** | `fence_proxy_async();` after the PT load loop, before the per-thread empty arrival. |
| F | **512** | Same PT insertion in the frozen candidate's inherited `CUDA_SRC`. |
| D | **1655** | Same PT insertion in `_ms_CUDA_SRC`. |

For wsk, preserve this order:

```cpp
// The existing wait has completed every WGMMA group using the released stage.
fence_proxy_async();  // every reader lane: generic weight reads -> async refill
__syncwarp();
if (lane == 0) mbar_arrive(/* existing empty address */);
```

Do not put the new fence only inside wsk's `if (lane == 0)` **before** the existing warp synchronization: that would omit the other readers from this placement. Keep the WGMMA waits; a proxy fence is not a replacement for waiting for B's asynchronous reads to finish. Do not add a fence to the PR=1 no-read probe at W:488, or attempt to make the deliberately premature WSK_CTRL=1 release at W:556 correct by fencing before the reads happen. Neither is the production release path.

The review-start repair list has **seven textual insertions across four files**, representing wsk's two release sites in two copies and PT's one site in three copies. After the concurrent W edit, **five insertions remain across F, M, and D**; the observed W revision has both sites present and enabled by default. No source changes were made by this reviewer.

## Reproduction and source identity

The extraction can be reproduced from the repository root using Python's standard library, without importing a submission. Read the unchanged frozen file to reproduce the reviewed device code despite current W's concurrent edits:

```python
import ast
from pathlib import Path

tree = ast.parse(Path("problems/moe_w4a16/r20/cand_r20_fa.py").read_text())
cuda = next(ast.literal_eval(n.value) for n in tree.body
            if isinstance(n, ast.Assign)
            and any(isinstance(t, ast.Name) and t.id == "_WSK_CUDA"
                    for t in n.targets))
generator = next(n for n in tree.body
                 if isinstance(n, ast.FunctionDef) and n.name == "_wsk_gen_rs")
scope = {}
exec(compile(ast.Module(body=[generator], type_ignores=[]),
             "<isolated-pure-wgrs-generator>", "exec"), scope)
cuda = cuda.split("#include <torch/extension.h>")[0]
cuda = cuda.replace("@@WGRS@@", scope["_wsk_gen_rs"]())
cuda += ("\ntemplate __global__ void "
         "wsk::wsk_gemm<4,1,4,4,32,1,0,1,0,2>"
         "(const __grid_constant__ wsk::WArgs a);\n")
Path("/tmp/wsk_fa.cu").write_text(cuda)
```

Use the compilation commands above with the chosen `/tmp` path. The built cubin SHA-256 was `cdc8126d35a853c5b5bc270ad9fa9d697e2b1e8890aceaa636443b410706e33c`; debug/source paths can affect reproducible binary hashes. `manifest.json`, `nvcc.log`, full SASS, annotated SASS, and `release_excerpts.sass` remain in the recorded temporary artifact directory.

| Source | SHA-256 |
|---|---|
| W | `e6a1141621e7d17cf3efb4852b234e22fd12ee777626c81e2070839d0fbf1b9b` |
| Concurrent W revision with default-enabled fences, observed at 17:41:35 UTC | `218c5683a7845407fd4d96c24e71d8811c1eb8f97c7c89f79705aa1e52868699` |
| F | `51d94d4f477b995bd656857a7a00336dc68bdd8b5a6aba2e4945e309c7e48944` |
| A | `0ae0caf06d96bee7e39a054e13c1257447d7308dc17f552b849109c1dc34cf46` |
| D | `4f808f7e8fde9c39d56003aff5a24d35f37a9ced3b242d04fd7d4934546e3281` |
| M | `3e05a4f4fca5910eb1aa1664b9292adc71c20486ab743884c32d4f8d6d6c8fce` |
| P | `98c4188a1920b930126870eff32a8f4398c60543c3e66e236c262ac520cbd02a` |
