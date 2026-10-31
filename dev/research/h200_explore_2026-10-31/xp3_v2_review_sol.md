# XP3 v2 independent exact-release review — Sol

Review evidence date: **2026-10-31 15:09:51 UTC**, from live `date -u` before writing. Reviewed seal: **`2533fc428825ca25221c04adf35ec1da`**, MD5 of `xp3_v2/MD5SUMS`, **19/19 entries matched initially**. Final closure is recorded below. Paths in findings are relative to `dev/research/h200_explore_2026-10-31/xp3_v2/` unless qualified.

## Verdict: HOLD this exact seal

**HOLD for the released 1200 s whole job and its scientific evidence contract.** Two independently reproduced P1 defects remain: successful completion can survive the absolute deadline, and the mandatory profiler accepts wrong operation identities, launch dimensions and lane/device identity as a valid cold-read trace. These are prospective contract defects, not requests for prior GPU performance qualification. Fix them in a new seal; do not change this seal in place or rescue its criteria after data.

**First warm/STOP scope:** I found **no known CUDA 13 ABI or corrected `torch.sum` dispatch contradiction that requires holding an otherwise bounded, throwaway first CUDA warm diagnostic**. The native helper and Python classification/ownership paths pass the CPU checks below. Actual CUDA interoperability, compression availability for these fresh allocations, flush implementation and P4 sample sufficiency remain legitimate first-execution unknowns: they may fail-stop without a retry. This observation does **not** release the current whole-job command as warm-only: `xp3v2_job.py:309-332` automatically proceeds from a successful warm-up into B1/B2/profile. A warm-only release would need its own concrete bounded invocation/containment decision from root; none was run here.

Scope is the isolated O1/O2/C gross cold-graph stream-read diagnostic, **not** allocator legality in submissions, SGLang portability, GEMV/model performance or J2 qualification. The earlier 0767 receipt is an availability observation for the earlier helper/allocation, not runtime qualification of v2 or proof of physical compression.

## Findings

### F1 — P1: post-deadline success is accepted; final closure/cleanup have no absolute-deadline rejection

**Locations:** `xp3v2_job.py:166-202` (especially `190-198`), `343-353`, `381-399`; prereg budget at `XP3V2_PREREG.md:81-84`.

`Attempt.step()` reads `p.poll()` and accepts an exited child **before checking time or the pending signal**. Thus a child that finishes just beyond its allowance, or finishes while the supervisor is descheduled beyond the deadline, returns success. More generally, there is no final `monotonic() <= att.deadline` predicate: closure, final containment and receipt construction can finish after the deadline and still print a successful verdict. The analysis stage uses `reserve=False`, so it may consume the cleanup reserve itself. The printed elapsed time is descriptive, not a success gate.

**MEASURED cheapest boundary proof:** `/tmp/xp3_v2_review_sol_ozw1g_s3/boundaries.py` runs the real `Attempt.step()` with a deterministic monotonic-clock/child-exit substitute: its analysis child returns rc 0 after **1201 s**, exceeding both the actual **120 s** analysis-stage cap and the **1200 s** whole-attempt allowance. Result: `rc=0`, `att.fail=None`. Feeding that same actual step into the real `main()` finalization yields **exit 0**, `XP3V2 VERDICT COMP_EQUIVALENT`, `elapsed_s=1201.0`, `deadline_s=1200.0`, no containment events, no descendants. The seal closure is real; no device-producing `run()` is invoked. This is a CPU boundary injection, not a measured 1201 s GPU attempt. The suite's valid whole-chain fixture is the within-budget success control, and its hanging-child test is the timeout control; both pass.

**Cheapest fix:** test absolute time and signals before accepting even rc 0; retain a cleanup reserve through analysis; check time after cleanup/closure and before granting terminal success. Make any late completion INVALID while retaining raw timings. Every cleanup wait must draw from the remaining absolute budget or report an overrun as INVALID. CPU-test both an already-exited late child and final-closure/cleanup overrun. An outer queue timeout of 1320 s supplies emergency containment; it does not make a 1200 s scientific contract true.

### F2 — P1: the mandatory trace gate accepts unrelated long reductions and malformed launch/lane identities

**Locations:** `xp3v2_nsys_report.py:41-69`, `93-115`, `136-144`; `xp3v2_analyze.py:222-226`; claimed strict profile contract at `XP3V2_PREREG.md:71-79`.

The classifier accepts **any name containing `reduce_kernel`** as the flush. A duration of at least 41.943 us is only a necessary bandwidth bound; a long unrelated reduction can satisfy it without reading this buffer. The CSV loader discards **GrdY/Z and BlkY/Z** altogether, checks only reader GrdX/BlkX, and validates no reduction launch dimensions. A purported launch-less memset need only have an empty GrdX, even if BlkX is nonempty. Empty stream/device/context fields are accepted as one distinct value; a single wrong device is accepted without binding it to the receipt. These weaknesses undermine the explicit expected-operation/actual-lane evidence requirement.

**MEASURED actual reporter + analyzer boundary proofs:** each case starts from a complete fabricated result, all 2160 scheduled reader replays, valid P4 and numerical receipts. The unchanged control returns profile PASS and `COMP_EQUIVALENT`, invalid `[]`. Each independent mutation below also returns **profile PASS, `COMP_EQUIVALENT`, invalid `[]`**:

| Mutation of trace only | What should reject it |
|---|---|
| Every flush becomes `void foreign::reduce_kernel<double, Maximum>()`, grid 1x1, one thread; duration unchanged | Float sum kernel identity and supported launch contract |
| Every reader GrdY becomes 23 and BlkZ becomes 2 | Full launch dimensions; 512 total reader threads and 1-D grid |
| Memsets acquire BlkX=512 and `Bytes (MB)=0.004` | All launch fields empty and the expected semaphore-operation contract |
| All Device/Ctx/Strm fields are blank | Required, parseable lane identity |
| Every device becomes `NVIDIA RTX 5070 Ti (7)` | Binding the traced device to the H200 receipt |

Evidence: `boundaries.json`, `boundaries.log` and the six trace/result directories in `/tmp/xp3_v2_review_sol_ozw1g_s3/`. No fabricated latency is a hardware measurement.

**Cheapest fix:** preserve all grid/block axes and nonempty device/context/stream identity, bind them to this execution, validate the reader's complete 1-D launch, and allow-list the actual float `sum_functor`/`ReduceOp` identity and source-supported reduction dimensions. Check all launch fields on a memset, and tie its bytes/rounded CSV representation to the reduction's semaphore requirement. Keep the `(int)` demangled spelling and true unversioned/mangled alternatives supported. Duration remains a necessary sanity gate, never a proof of bytes touched.

There is useful source evidence to make this narrow rather than inventing another profiler framework. The installed matching torch header `.../torch/include/ATen/native/cuda/Reduce.cuh:1040-1185,1257-1266` gives, for a contiguous **67,108,864-float**, one-output reduction on 132 SMs with 2048 max threads/SM: block **(512,1,1)**, grid **(1,528,1)**, a **4-byte semaphore memset** and one float-sum reduction launch (SOURCE-derived, not executed here). `launch_reduce_kernel:920-940` uses the current CUDA stream. The fetched trace `h200/results/ft2/bf16/n_cuda_gpu_trace.csv:40-41` independently demonstrates the real CSV's launch-less memset and `(int)`-cast float-sum spelling, but is a **different shape**, with reduction grid (1,1024,1). Do not copy that grid blindly, broaden the parser after seeing data, or treat any busy predecessor as this flush. A legitimate unexpected first-CUDA implementation may fail-stop under a predeclared gate.

### F3 — P2: partial-allocation rollback preserves failure count, not each cleanup CUresult

**Locations:** `xp3v2_vmm.cu:128-158`; wrapper `xp3v2_run.py:148-154`; KB F1 claim that every CUresult is returned separately.

Normal `xp3v2_free` correctly returns unmap/address-free/release separately. Partial-allocation rollback instead adds booleans to `rollback_failures`. This is fail-closed—any nonzero count becomes INVALID—but loses the actual error codes and failing cleanup boundaries. A failure before the successful return also has no allocation row in `rec['alloc']` (`xp3v2_run.py:516-517`). Consequently the blanket claim that all paths retain each native cleanup result is too strong.

**MEASURED native host fixture:** an injected map rc 801 plus rollback rc 700 at address-free and release returns `rollback_failures=2`, no individual rollback codes, and is correctly classified INVALID. Ordinary explicit-free injection retains `{'unmap':1,'addrfree':2,'release':2}` and attempts all three calls.

**Cheapest fix:** return/record a small rollback receipt with each attempted call's CUresult and retain allocation attempt rows on exceptions; alternatively accurately document the narrower diagnostic evidence. This finding does not by itself require prior GPU qualification or block a bounded first warm attempt.

## What passed, and the F1–F7 disposition from v1

**MEASURED CPU:** existing suite **93/93 passed**, unittest elapsed **114.339 s**. Log: `/tmp/xp3_v2_review_sol_ozw1g_s3/suite.log`. It covers the old false passes, finite/count/coverage failures, both-arm profile failures, P4 invalidity, control verdicts, escaped/stopped/orphaned descendants, normal exits, supervisor SIGTERM and whole-job fabricated sides. These are CPU fixtures and host compilation; no CUDA execution was performed.

| Prior finding | Independent disposition for this seal |
|---|---|
| v1 F1, STOP/error conflation | Repaired for the specified fresh single-H200 process: exact capability 0/801 or eligible compressed stages' 801/ungranted=0 can STOP; API/init/OOM/unknown/rollback failure are INVALID. Ordinary unsupported allocation and property-readback 801 are INVALID. Supervisor accepts STOP only from warm; a later rc 10 is INVALID. |
| v1 F2, real-kernel subtraction | Repaired: timer records gross start-event → one reader graph → end-event and subtracts nothing. Flush precedes the start event on the same current stream. |
| v1 F3, dropped output owners | Repaired: graph registry owns `Graph(g,part,grid)` throughout clean and profiled passes; synchronization and graph reset precede VMM teardown. Ownership/copy-failure/cleanup tests pass. |
| v1 F4, budget/containment | Process-tree repair passes the escaping/session/stopped/orphan tests, after normal steps as well as failure/signals. **Absolute deadline still fails F1 above.** |
| v1 F5, malformed evidence | Core repairs pass: 9 dataset/size groups x 6 U/kind series = 18 reader cells, exactly 100 finite positive samples per series/block; 54 numerical rows and 9 full-byte checks **both before and after**, exact coverage, positive capability/allocation receipts, binary and cross-process identities. Profile uses 36 numerical and 6 byte checks per phase because it launches only O1/C. |
| v1 F6, incomplete profile | Coverage/order and fail-stop chain repaired: all 18 cells x O1/C x 60 = 2160 profiled replays, separate from clean timing; nsys/profile/export/report failure fails the whole job; no ncu time. **Trace semantic checks remain incomplete, F2 above.** |
| v1 F7, lost cleanup/error ownership | Successful allocations registered before property validation/copy; constructor-equivalent failures unwind; graph reset and checked ordinary/compressed explicit frees repaired. Partial rollback code detail remains F3 above. |

The corrected flush also passed a full-sized **CPU** dispatch control: `dim=(0,), keepdim=True`, sink shape `[1]`, input **268,435,456 bytes**, result **67,108,864.0** for all-one float32 input. CUDA was uninitialized before and after. This proves the binding, shape and whole-input reduction semantics on CPU; actual GPU traffic/coldness remains unmeasured. `format_flush.json` also records that the reporter reads **7290** rows of the fetched H200 trace and the P4 parser reads **78** real saved smi rows with **0** parse errors. These are format checks, not P4 qualification for XP3 v2.

## CUDA 13 ABI, allocation, identity and reader audit

The extra native fixture includes the **unchanged sealed `xp3v2_vmm.cu`**, compiles it as host C++ against the judge CUDA **13.0** header, and substitutes CPU functions for the driver's function pointers. Compilation ran through **`OKC_NOLOCK=1 dev/gpurun`**, with no CUDA execution. Header `cudaTypedefs.h` compile-time type checks match the VMM v10020 functions, `cuMemcpyDtoD_v3020` and `cuCtxGetCurrent_v4000`; the source loads the corresponding exported names, notably **`cuMemcpyDtoD_v2`**, not the old 32-bit-count entrypoint. The regular suite also contains its own host-only layout compile.

Evidence: `/tmp/xp3_v2_review_sol_ozw1g_s3/native_fixture.cpp`, `.so`, `boundaries.py`, `boundaries.json`. The fixture dynamically exercises the real Python `Vmm` ctypes boundary and actual native allocator/copy/free implementations. It confirms 64-bit pointers/handles survive above 32 bits; `CUmemAllocationProp` size **32**, allocFlags offset **24**, COMP_GENERIC **1**, NOT_SUPPORTED **801**, header version **13000**. It exercises both successful allocation kinds, all failing native allocation stages 1–6, rc 801 classification for each kind, rc 1/2/3/400/999 at all six stages, rollback ordering, individually failed normal frees, byte copy and sync errors (sync is attempted even when copy fails), and context-query failure. All assertions pass. This does not emulate actual driver support or compression behavior.

SOURCE checks:

- Property storage uses the real header struct and zero-initializes handle types, metadata, RDMA/usage/reserved fields. Only requested compressionType differs. Device pinned memory, location/device 0, flags 0, recommended granularity rounding, VA alignment/reservation size, map offset 0, one device READWRITE access descriptor and granted-property readback match the CUDA 13 declarations. Sizes are fixed positive 64 MiB, far from signed overflow. Host page/power-of-two alignment is satisfied by the normal reported 2 MiB granularity; unsupported or unexpected actual API behavior is not declared qualified by this review.
- `torch.cuda.init()` plus a default-device allocation precede native calls. Helper query verifies a current context. No `cuInit` is needed after successful torch initialization. The helper does not independently prove the current context belongs to ordinal 0; the released fresh single-visible-H200/default-0 precondition and device receipt are therefore material, not a general reusable multi-device allocator guarantee.
- Every normal alloc/copy/map/access/GetProps failure is checked; all ordinary allocations must read back type 0 and compressed ones type 1. `Env` owns successful pointers before validation/copy; teardown resets retained graphs, synchronizes, then frees allocations in reverse order. Failed synchronization/reset makes cleanup INVALID even while free calls are still attempted. It is not a claim of recoverability after a poisoned CUDA context.
- The unchanged XP1 reader is **U4/U8, N=0, MIX=0, TAG=0**. Its guarded 16-byte loads cover each requested prefix once, XOR every loaded 32-bit word and write one partial per CTA, with no atomics/async-copy/mbarrier changes. Eager initialization precedes capture; the launch receives the current torch stream. SASS is dumped from the actual just-built reader SO and gated before loading. This review did not rebuild a GPU cubin or execute the reader.
- Root source closure covers all 19 pins initially and finally. Build receipt records actual SO hashes, compiler version, source hashes, SASS and flags; full compile commands are also in the step receipts (including helper `-ldl` and reader `-Xptxas -v`). Process before/loaded/after hashes and `/proc/self/maps` bind both loaded libraries to the build, and analysis checks cross-process source/data identities. This is file/mapping identity, not a hash of mapped executable memory.

## Estimator, controls, clocks and reporting boundary

The question and controls are appropriately narrow. O1/O2/C are separate fresh mappings of byte-identical zeros/random/judge-generated pooler data. B1/B2 are fresh processes, 100 rounds with mirrored six-series order and opposite block starts. Adjacent forward/reverse rounds form 50 units; the bootstrap samples those **balanced units**, not individual order-confounded repetitions. A/A median outside 1 ± 0.015 is INVALID; a wide A/A CI gives UNRESOLVED rather than equivalence. C/O1 equivalence requires the entire CI inside [0.97,1.03], and both blocks must agree. Zeros engagement is required before a judge interpretation; a random-byte effect is CONFOUNDED, and uncertain negative controls remain unresolved. Valid faster/slower/equivalent, no-engagement, confounded, wide-noise and discordant-block controls all pass the suite.

**Interpretation limit:** EQUIVALENT bounds only the **total gross event interval**, including fixed overhead. It cannot bound compression's device-kernel effect to ±3%. “NO_ENGAGEMENT” is the preregistered lack of a detectable gross zeros advantage, not a hardware-counter proof that compression never engaged. Profile kernel-only ratios remain separate descriptive context. No speedup, physical compression ratio or allocation eligibility has been measured by this review.

P4 checks timestamp coverage around each declared GPU-active window, ≥10 busy samples, gaps ≤0.6 s, exactly **1830/3201 MHz** on busy samples and the stated slowdown mask, for **both clean blocks and profile**. Logger liveness is checked in the supervisor. SOURCE count is 5562 flush/read rounds per measured process (9 x 6 x 103), plus numerical/allocation work; 2160 recorded rounds plus warm-ups in profile. At the declared flush's conservative **41.943 us** minimum, the clean flush work alone is ≥0.233 s; the claimed several-second whole windows and ≥10 samples are plausible with launches/syncs/numerics, **not guaranteed or measured**. INSUFFICIENT must remain INVALID; no padding or post-data threshold relaxation.

The profiler produces every GPU operation's execution and adjacent-stream gaps, per-cell medians/floors and a representative measured lane SVG; inferred host/launch wait reasons are labelled INFERRED. The current trace cannot establish CPU enqueue/queue latency separately from the GPU idle gaps. This is a reporting limitation, not permission to call gaps measured queue causes. Early profile/export/report failure leaves raw clean JSON for learning and returns INVALID before final analysis; in that branch `verdict.json`/its unblessed headline may not exist, despite the broader KB wording. Never treat retained raw timing as a blessed scientific result.

## Release preconditions and review isolation

Per the task's supplied root facts: VM **STOPPED**, next start **no earlier than 2026-10-31 15:10:26 UTC**. These were not live-verified here. Root must check fresh spot price **< $2/GPU-h**, supported **1830/3201** lock/readback, exclusive queue, fresh root-owned and fetchable result path, HOLD/keeper policy and the one-attempt rule. A clock gate or startup window does not override this review's HOLD. No automatic retry, reroll, post-data criterion rescue, submit or withdraw is authorized.

Read `TASK.md`, `AGENTS.md`, `h200/spec/RUN_TEMPLATE.md`, the scoped prior Sol review F1–F7, `batch0766_0768_results_sol.md`, the XP3 v2 KB and the exact sealed implementation/tests/dependencies. No Opus/Astra/KernelLab blind KPERM reports or lane interactions were used. No GPU execution, SSH, VM, queue, okc, git, network, package edits or subagents. Writes are limited to this review and isolated CPU scratch. The requested CPU-only `dev/gpurun` compile emitted its existing stale-lock cleanup permission-denied messages; it exited 0 and produced the host fixture. No GPU/compiler-timing inference is drawn from that wrapper.

## Final pin closure

**MEASURED after the initial review write, 2026-10-31 15:12:52 UTC** (live `date -u`): manifest MD5 remains **`2533fc428825ca25221c04adf35ec1da`**, **19/19 entries match**, with the full per-entry receipt in `/tmp/xp3_v2_review_sol_ozw1g_s3/pins.after.json`. This review is outside the manifest. No source seal was edited.
