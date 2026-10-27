# Independent review of the WV9 consumer proxy fence

Reviewed 2026-10-27. This is a source and specification review; no GPU jobs, compilation, benchmarks, or submissions were run. Only this report was written.

**Verdict: AMBIGUOUS under the published formal PTX model; likely correct under the intended, cumulative proxy-fence interpretation.** I would retain the consumer fence under the question's stated criterion of removing it only when clearly justified by the specification. This is not a finding that NOFC has a demonstrated race. The executable attention paths have the synchronization structure needed by the intended interpretation, but Argon's claimed formal proof overstates what its cited definition actually says.

Confidence is **high** in the specification gap and the source-level findings below, and **moderate to high** that the removal is consistent with the intended same-CTA proxy semantics. I cannot give an unconditional formal-model “yes” on the evidence inspected.

The main distinction is between three statements:

- The transposer has acquired completion of the loader's copies before fencing: **supported**.
- A fence in a writer followed by synchronization can publish its shared-memory writes for another thread's async operation: **supported by NVIDIA's documented programming pattern**.
- The formal ISA definition explicitly proves that a third thread's async proxy fence cumulatively bridges acquired non-bulk copies to another thread's WGMMA: **not established by the definition Argon cites**.

**Specification basis and terminology.** I inspected the archived [PTX ISA 8.7 manual](https://docs.nvidia.com/cuda/archive/12.8.1/parallel-thread-execution/index.html), the [CUDA 13.0 / PTX ISA 9.0 manual](https://docs.nvidia.com/cuda/archive/13.0.0/parallel-thread-execution/index.html), and the relevant causality definition in the [current PTX ISA 9.4 manual](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#causality-order). I also checked the [CUDA 12.0 / PTX 8.0 archive](https://docs.nvidia.com/cuda/archive/12.0.0/parallel-thread-execution/index.html) to distinguish wrong section references from version-dependent numbering. Below, numerical references use **8.7 unless explicitly qualified**. CUDA 13.0's manual is PTX 9.0; “CUDA 13, PTX 8.x” does not by itself identify which manual revision was meant.

**1. Independent assessment of Argon's memory-model claims**

**Proxies and non-bulk `cp.async`: agree with the conservative classification, with a qualification about its derivation.** The non-bulk instruction is specified as a weak memory operation, whereas the bulk-copy and WGMMA descriptions explicitly assign their accesses to the async proxy. Treating ordinary `cp.async.cg.shared.global` as generic-proxy access is the conservative reading of those descriptions and the default proxy rule. Merely having `.async` in an instruction's name does not establish async-proxy membership. References: [Operation types](https://docs.nvidia.com/cuda/archive/12.8.1/parallel-thread-execution/index.html#operation-types), [Proxies](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#proxies), [Non-bulk copy: `cp.async`](https://docs.nvidia.com/cuda/archive/13.0.0/parallel-thread-execution/index.html#data-movement-and-conversion-instructions-cp-async), and [Async Proxy under asynchronous data movement](https://docs.nvidia.com/cuda/archive/12.8.1/parallel-thread-execution/index.html#async-proxy).

For this kernel, the resulting obligation is to bridge K's completed non-bulk copy to the async-proxy K read. V^T also needs a bridge because its last writes are ordinary shared stores. There is no basis for deleting *all* proxy fences merely because the copies and barrier waits completed. Conversely, I did not find an instruction-specific statement granting non-bulk `cp.async.mbarrier.arrive` the implicit generic/async proxy fence documented for bulk operations. That absence does not establish Argon's proposed hardware explanation.

**Proxy-preserved base causality: disagree with the claimed formal derivation.** In “Causality Order,” §8.9.5, the published definition requires base causality and one of three alternatives: same-address generic accesses; same-address, same-proxy accesses within a CTA; or virtual aliases with an alias fence on the path. It does **not** contain a fourth alternative for generic/async accesses with `fence.proxy.async`. The same omission is present in the inspected 9.0 and current 9.4 definitions. “Aliases,” §8.2.2, concerns distinct virtual addresses mapping to one location, so its clause cannot simply be repurposed for WGMMA. References: [8.7 Causality Order](https://docs.nvidia.com/cuda/archive/12.8.1/parallel-thread-execution/index.html#causality-order), [9.0 Causality Order](https://docs.nvidia.com/cuda/archive/13.0.0/parallel-thread-execution/index.html#causality-order), [Aliases](https://docs.nvidia.com/cuda/archive/13.0.0/parallel-thread-execution/index.html#aliases).

This is the decisive objection to Argon's argument. Transitivity of **base causality** does not, by itself, turn a generic/async pair into a **proxy-preserved** pair. Nor can a fence be inserted as the intermediate read in the definition's observation-order alternative: a fence does not read the data being communicated.

The instruction-level description of `membar/fence`, §9.7.13.4, does say that an async proxy fence orders accesses between generic and async proxies, restricted to the named state space. That is real normative support for using the instruction. It does not spell out the missing cross-thread composition rule in §8.9.5. Also, `.shared::cta` denotes the state-space restriction; it is not an instruction to rendezvous with every thread in the CTA. A fence with no synchronization path from the relevant writes is insufficient. Reference: [membar/fence](https://docs.nvidia.com/cuda/archive/13.0.0/parallel-thread-execution/index.html#parallel-synchronization-and-communication-instructions-membar-fence).

There is strong evidence for the intended interpretation. Lustig, Cooksey, and Giroux's NVIDIA-authored paper, *Mixed-Proxy Extensions for the NVIDIA PTX Memory Consistency Model*, §5.4, permits inserting proxy fences along a release/acquire causality chain, within the CTA containing the non-generic access. This supports a relay thread that is neither endpoint. However, this 2022 paper predates Hopper's async-proxy instructions and discusses hypothetical additional proxies. Its artifact explicitly defers to the ISA as authoritative. Thus it explains why Argon's conclusion is plausible; it does not supply a Hopper-specific clause missing from the ISA. Sources: [paper, §5.4](https://d1qx31qr3h6wln.cloudfront.net/publications/ISCA_2022_MixedProxy.pdf#page=8), [NVIDIA research artifact](https://github.com/NVlabs/mixedproxy).

**`mbarrier` release/acquire: agree, subject to counts, phase matching, and actual success.** Plain `mbarrier.arrive.shared::cta.b64` defaults to release at CTA scope. Plain `mbarrier.try_wait.parity.shared::cta.b64` defaults to acquire at CTA scope; the acquire applies when the predicate reports success. This supports the transposer-to-consumer thread-synchronization chain. The ordinary release excludes outstanding asynchronous work, while the wait description separately covers the copies tracked by `cp.async.mbarrier.arrive`. References: [mbarrier.arrive](https://docs.nvidia.com/cuda/archive/12.8.1/parallel-thread-execution/index.html#parallel-synchronization-and-communication-instructions-mbarrier-arrive), [mbarrier.test_wait/mbarrier.try_wait](https://docs.nvidia.com/cuda/archive/12.8.1/parallel-thread-execution/index.html#parallel-synchronization-and-communication-instructions-mbarrier-test-wait-mbarrier-try-wait).

**Non-bulk completion: agree, but do not replace it with ordinary program order.** `cp.async.mbarrier.arrive` schedules an arrival after the issuing thread's preceding copies complete. `.noinc` changes barrier-count accounting, not the completion guarantee. A matching successful acquire wait exposes the tracked copies to the waiting thread. The special asynchronous-operation rules, rather than ordinary program order alone, provide this part of the argument. References: [cp.async.mbarrier.arrive](https://docs.nvidia.com/cuda/archive/13.0.0/parallel-thread-execution/index.html#parallel-synchronization-and-communication-instructions-cp-async-mbarrier-arrive), [Asynchronous Operations](https://docs.nvidia.com/cuda/archive/13.0.0/parallel-thread-execution/index.html#asynchronous-operations).

Applied here, every loader thread schedules one arrival on `landed[s]`, whose count includes all loader threads. Completion therefore covers K, raw V, and any Q copies preceding those arrivals. The transposer need not actually load K for this completion guarantee to include K. The loader cannot substitute an ordinary fence immediately after issuing its copies for their completion mechanism. It *could* wait and fence in a redesigned pipeline; it simply does not do so before the per-stage handoff here. The final `cp_wait_all()` is a drain, not the justification for earlier consumers' accesses.

Argon's chain should therefore be written as a **conditional ordering argument**, not as an all-program-order proof:

```text
loader's cp.async writes
  -- special copy-completion / landed acquire --> transposer
  -- program order --> transposer's async proxy fence
  -- program order --> release arrive(full)
  -- matching acquire --> consumer
  -- WGMMA-specific ordering --> async shared-memory operand reads
```

The disputed step is the cumulative proxy bridge through the relay. The `landed` completion itself and the `full` release/acquire synchronization are not the disputed steps.

**WGMMA and `wgmma.fence`: agree that it cannot replace the proxy fence; correct the description of what it orders.** WGMMA uses the async proxy. Its actual asynchronous accesses are not ordinary program-order operations. `wgmma.fence` establishes the required ordering for accumulator and register-A accesses; it is not a shared-memory publication fence or a general completion fence for earlier async operations. Its `.sync.aligned` requirements also do not make it a substitute for an explicit inter-thread memory barrier. References: [WGMMA Async Proxy](https://docs.nvidia.com/cuda/archive/12.8.1/parallel-thread-execution/index.html#asynchronous-warpgroup-level-matrix-async-proxy), [wgmma.fence](https://docs.nvidia.com/cuda/archive/13.0.0/parallel-thread-execution/index.html#asynchronous-multiply-and-accumulate-instruction-wgmma-fence).

Thus I reject Argon's extra description of `wgmma.fence` as generally ordering preceding async-proxy operations. In this code, `wgmma.commit_group`/`wait_group` remain necessary for completion and safe stage reuse. Also, the actual PV instruction is **register/shared**: P is in registers, V^T in shared memory. QK is shared/shared. There is no additional shared-memory P tile needing a proxy fence.

**Which thread may fence?** Writer-side publication is supported independently of Argon's theorem: NVIDIA's CUDA guide has each writer execute an async proxy fence, then synchronizes the CTA, then launches an async read from one thread. That is evidence for the V^T/Q/ones publication patterns, rather than a requirement that the WGMMA thread must always perform the fence. Reference: [Asynchronous Data Copies, SMEM write and sync](https://docs.nvidia.com/cuda/cuda-programming-guide/04-special-topics/async-copies.html#using-the-tensor-memory-accelerator-tma).

For the original alternatives: **(a)** the transposer-only solution is supported by the intended cumulative interpretation but not conclusively by the cited formal definition; **(b)** “only the consumer can fence” is not a general requirement, although retaining its post-acquire fence is the direct conservative pattern here; **(c)** neither completion nor `wgmma.fence` justifies eliminating all bridges for this pipeline.

**Single-thread alternatives.** Under that same intended interpretation, a designated transposer could fence after a 64-thread barrier that acquires all transpose stores, then publish `full` with arrival count one. `expect_tx` is not an arrival-count setting: it concerns outstanding asynchronous transactions and is unnecessary for this ordinary-store publication. A designated consumer could instead wait, fence, then synchronize with every consumer relying on it before WGMMA. One warpgroup's synchronization would not cover the other warpgroup. Neither alternative repairs the strict formal-documentation gap, and neither can be claimed cheaper without measurement.

**2. Kernel source audit**

All line references below are to the inspected files, with `frozen` meaning `problems/attention_decode/cand_r11_frozen_b.py` and `board` meaning `problems/attention_decode/r11/wv9_board.cu`.

| Check | Source evidence and result |
|---|---|
| Actual helper semantics | Frozen 5592–5621; board 60–89: the helpers use non-bulk `cp.async`, `.noinc` arrival, a loop until successful parity wait, ordinary release arrival, and `fence.proxy.async.shared::cta`, with compiler memory clobbers. |
| Participants and counts | Frozen 5870–5875, 5888–5899, 5974, 6120; board 298–303: `NTR=2` for the normal `NLD=1/2` layouts. Warps 1–2 transpose. `landed` counts `32*NLD`; `full` counts 64; `empty` counts 256 consumers plus 64 transposers. |
| Loader's publication | Frozen 6027–6059 and 6078–6102: Q, when needed, precedes the same loader thread's stage arrival; both K and raw V copies precede `cp_arrive_noinc(landed(s))`. Board's K/V arrival is at 502. |
| Per-stage transposer path | Frozen 6151–6154 → 6189–6246 → 6248; board 542–545 → 580–607 → 609. In non-`D_LO` execution every transposer thread waits on `landed`, completes its stores, fences, then arrives on `full`. Both `TR` and ordinary transpose branches reconverge before the fence. |
| Literal exception | `if constexpr (!D_LO)` encloses the fence, but not `mb_arrive(fullb(s))`. Therefore “every transposer in every configuration fences” is **false**. With `D_LO` and `NTR=2`, threads arrive without that fence. Consumers in this diagnostic only wait/release; they issue no WGMMA (frozen 6537–6542; board 801–806). `D_LVT` also omits consumer computation, but retains the transpose/fence when `D_LO` is false. |
| Direct `landed` consumers | Frozen 6313–6329; board 666–673: only the `NTR==0` branch waits directly on `landed`. `NTR==0` means `NLD==4`, and a static assertion requires `D_LO`; hence this is not a WGMMA attention path. |
| Current frozen launch set | Frozen 6806–6812 lists six Hopper configurations, all with `NLD=2`, hence `NTR=2`. None sets `D_LO`, `D_LVT`, `FUSE`, or `NOFC`. The NOFC switch exists in the template but is not enabled by these frozen configurations. Board's default configuration list is likewise a subset of the template's possibilities. |
| Tail and empty work | There is no per-tile `continue`, `break`, or return bypassing the fence on a computing transposer path. Partial tiles still execute the full transpose and fence. For zero tiles, the transposer loop performs neither fence nor `full` arrival, and consumers issue no QK/PV. In overlap mode, `nt_s>0` guards the prologue/epilogue (frozen 6571–6616). |
| SYNC/overlap consumers | Frozen 6543–6565 and 6569–6614: every consumed stage has its `wait_full`; delayed PV uses a previously acquired stage. Group waits precede its release. The `DS` wait branch changes index arithmetic, not the synchronization choice. |

The exact answer to “does every transposer thread fence after landed and before full on every stage?” is therefore **yes for every stage used by an actual WGMMA computation, no for the deliberately non-computing `D_LO` diagnostic**. No data-dependent tail or empty-tile bypass was found.

Other shared-memory operands and writes:

| Data | Last writer and fence path |
|---|---|
| K from cache, including padding | `cp16` always issues the instruction; invalid data uses source size zero. Its zero-fill is part of the tracked copy, not an untracked fallback store. K relies on the same relay-fence interpretation as valid copied data. |
| Non-fused Q and its zero rows | `issue_q` at frozen 6029–6037 copies the entire padded tile. Static Q precedes the first stage's tracked arrival; TU Q precedes the first stage of each segment at 6056–6059. Thus **Q also relies on the cumulative relay interpretation**, not just K. TU slot reuse waits for `qempty` and consumers release it after the segment's QK work (6644). |
| Fused Q and its zero rows | All 96 Q-producing threads store at 5988–5992, fence at 5995, and arrive on `qfull` at 5996. All consumers wait at 6310. The Q fence is separate from the questioned per-stage consumer fence. Board 406–414 and 664 has the corresponding path. |
| Fused new K/V rows | After the `landed` wait, the transposer stores new K/raw-V values at 6183. Its 64-thread `bar.sync` at 6186 orders raw-V stores before the transpose's loads. Each K writer subsequently executes the per-stage fence at 6246. V^T has its own final stores before that fence. This branch does not jump over it. |
| Transposed V and padded V rows | Both transpose implementations end before the same fence at 6246. Copies of zeros are read and transposed through the same path. |
| Tensor-core sum's ones/zero rows (`TS`) | Frozen 5901–5909 initializes row 64 with FP8 one and rows 65–71 with zeros, across every stage/head block. Every participating writer executes the explicit fence at 5909; the CTA synchronizes at 5931. These rows are not rewritten by the normal transpose. Keep this initialization fence when considering NOFC. Board does not contain this later `TS` extension. |
| P fragments and accumulators | P is packed into `pa` registers. PV at 6364–6384 supplies those registers and a V^T descriptor. Register fences and WGMMA group completion still matter, but there is no P shared-store publication to cover. |

I found **no additional generic-store path that reaches a WGMMA operand while bypassing all relevant fences** in the inspected computing paths. That source-level conclusion is separate from proving the disputed third-thread cumulative semantics. The `WV9_SYNC_LOAD` sanitizer build replaces copies with ordinary shared stores and a release arrival (frozen 5600–5608; board 69–76); it is not evidence about actual non-bulk-copy completion behavior. `WV_EMU` replaces WGMMA and likewise cannot validate this proxy question.

**3. Local CUTLASS inspection**

The requested C++ sources were **not found**. I searched read-only under `/usr/local`, `/usr/include`, `/opt`, the user cache/local installation, and the repositories, then performed a filesystem-wide search excluding `/proc`, `/sys`, and `/dev` for the named mainloop, `sm90_pipeline.hpp`, and CUTLASS paths containing `sm90`. Some filesystem paths were inaccessible. No CUTLASS source was downloaded.

The available matches were Python DSL files:

- `/home/yannic/.cache/uv/archive-v0/1wxmwQOxUT5DZ-sT/nvidia_cutlass_dsl/dsl_packages/cutlass/pipeline/sm90.py`
- `/tmp/qk_site/site-packages/nvidia_cutlass_dsl/dsl_packages/cutlass/pipeline/sm90.py`

I inspected the latter and its `helpers.py`. Its `PipelineCpAsync` inherits a producer commit that calls a barrier object's arrival and a consumer wait that calls its wait (`sm90.py` 270–295, 394–465). The AsyncLoad helper calls `cp_async_mbarrier_arrive_noinc` (`helpers.py` 395–396, 421–430). These particular Python method bodies have no explicit async proxy fence. Their documentation describes AsyncThread consumers, and they are **not** `MainloopSm90CpAsyncGmmaWarpSpecialized`; this observation cannot establish what the C++ collective, GMMA call sites, or underlying implementation does.

Consequently, Argon's exact C++ CUTLASS claim is **unverified**, not confirmed and not disproved by this local search. I also cannot validate its alleged explanation involving a Hopper store-buffer flush or an undocumented CUTLASS hardware guarantee. Neither follows from the PTX text, and I would not present either as fact. Even a verified fence-free library mainloop would require tracing its full pipeline and operand preparation before using it as evidence for this kernel.

**4. Reference corrections and conditions for any removal**

Several of Argon's numbers are incorrect or omit essential sub-sections:

| Argon's reference | Checked correction |
|---|---|
| §8.5 “Proxies” | §8.6 **Proxies**; §8.5 is **Scope**. |
| §8.10 “Asynchronous Operations” | §8.9.1.1 **Asynchronous Operations**; §8.10 is **Axioms**. |
| §8.8 “Causality” | §8.9.5 **Causality Order**; §8.8 is **Release and Acquire Patterns**. |
| §9.7.8.24 for `cp.async` | Version-dependent and insufficiently precise. The 8.7 non-bulk instruction is §9.7.9.25.3.1. The original 8.0 archive has it at §9.7.8.22.2. |
| §9.7.12.15 for `cp.async.mbarrier.arrive` | Not the precise instruction reference. In 8.7 it is §9.7.13.15.15; the 8.0 archive has §9.7.12.14.15. |
| §9.7.14.5 for WGMMA | In 8.0 this identifies **Async Proxy**, so it can support the proxy classification. In 8.7 that subsection is §9.7.15.4; the dense instruction itself is §9.7.15.5.2. |
| §9.7.14.5.3 for `wgmma.fence` | Does not match the inspected versions. In 8.7 it is §9.7.15.7.1; in 8.0 it is §9.7.14.7. |
| §9.7.12.4 for `fence.proxy` | Valid for **membar/fence** in the 8.0 archive, not a universally wrong reference. In 8.7 it is §9.7.13.4. |

These numbering checks use the [8.0 archive](https://docs.nvidia.com/cuda/archive/12.0.0/parallel-thread-execution/index.html) and [8.7 archive](https://docs.nvidia.com/cuda/archive/12.8.1/parallel-thread-execution/index.html). The substantive issue is the missing async-proxy composition rule, not simply imprecise numbering.

If the intended cumulative same-CTA proxy-fence semantics are accepted or confirmed, **the inspected normal pipeline supports removing only `if (!NOFC) fence_async_smem()` from `wait_full`**, provided all of the following remain true:

1. Loader, transposer, and both consumer warpgroups remain in the same CTA, using the same shared storage and relevant addresses.
2. Every loader thread's K/raw-V/Q copy, including zero-fill, precedes its completion arrival on the correct stage; `landed` counts every such arrival correctly.
3. Every transposer waits successfully on the correct `landed` phase before fencing. A release arrival alone must never substitute for pending-copy completion.
4. Every computing transposer fences after all its stage stores and before its `full` arrival. All 64 arrivals remain accounted for. `TR`, fused tails, and future paths must preserve this ordering.
5. Every WGMMA consumer acquires the matching `full` phase before using the stage. A future direct-`landed` computing path needs its own separately justified proxy bridge.
6. Non-fused Q remains included in the first relevant copy-completion handoff; TU Q slots cannot be overwritten before all relevant QK work completes.
7. Fused Q retains its producer fence and 96-thread `qfull` publication. Fused raw-V stores retain their 64-thread synchronization before transposition.
8. `TS` initialization retains its writer fences and CTA synchronization. New generic stores to any operand must receive equivalent publication ordering.
9. WGMMA register ordering, group commits/waits, converged warpgroup execution, and `empty` release after all stage reads remain intact. Proxy visibility does not grant permission to overwrite an in-use stage.
10. Diagnostic paths that omit the transposer fence or the transposer role remain non-computing. Turning them into real attention paths invalidates this argument.

These are **conditions for the conditional yes**, not a substitute for the missing formal premise. Preserving the consumer fence follows the direct post-acquire publication pattern and avoids depending on the relay-fence optimization. It does not magically complete the ISA's axiomatization either. Given the requested formal assurance and the inability to check the named local CUTLASS C++ implementation, my review disposition remains **ambiguous; do not treat Argon's unconditional safety claim as established**.
