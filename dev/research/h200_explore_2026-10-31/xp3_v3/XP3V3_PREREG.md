# XP3 v3 pre-registration: minimal repair of XP3 v2 (deadline + trace contract)

Written 2026-10-31 ~15:45 UTC (live `date -u`), BEFORE any XP3 v2 or v3 data exist (**XP3 v2 has never run**; only the v1 probe 0767 ran). Sealed by the md5 of this file in
`MD5SUMS`; the job refuses to start on a mismatch. The XP3 v2 package (seal `2533fc428825ca25221c04adf35ec1da`, reviewed HOLD by `xp3_v2_review_sol.md`, md5
`7dd912b08d07725d92440c1090387ac9`) is **unchanged and pinned** (its `MD5SUMS` and every file in it are entries of this manifest); v3 is a new seal, nothing is edited in place.
Status: built and CPU-tested only; **no vendor review of v3 yet, not self-approved, not run.** Root does a NEW review before any H200 attempt.

## Base and what is amended
The base experiment, estimator, controls, verdict names, INVALID/STOP rules, clock (P4) rule, containment and "what this cannot prove" are those of `../xp3_v2/XP3V2_PREREG.md`
(pinned, md5 in the manifest) **unchanged**, read with the amendments below; wherever they conflict the amendment wins. The runner, the driver-API helper
(`xp3v2_vmm.cu`), the spec, the schema validator, the P4 gate and the SASS gate are the pinned v2 files, executed from `../xp3_v2/`. Changed (new files in `xp3_v3/`):
`xp3v3_job.py` (A1), `xp3v3_nsys_report.py` (A2/A3), `xp3v3_analyze.py` (binds A2, output names), tests/fixtures.

## A1 (F1) — absolute deadline and signals are checked before an exited child is accepted; nothing completes after expiry
- One whole-attempt monotonic deadline, **1200 s** (unchanged: no new cap is claimed; root queue timeout >= 1320 s). The cleanup reserve is **30 s** and is kept free **through the analysis step**:
  every step, analysis included, has cap `min(stage cap, deadline - now - 30 s)`; stage caps (build 240/240, warm 240, blocks 240 each, profile 300, export 150, report 90, analysis 120) are upper bounds drawn from it.
- At every poll, and again after the exit status is read, the supervisor tests (in this order) a pending SIGTERM/SIGINT/SIGHUP, the step cap and the absolute deadline. A child that has **already exited is
  not accepted** — not even rc 0 — if any of the three holds when the supervisor looks. Cleanup waits are clipped to the remaining budget (never below 0.5 s); killing is never skipped.
- The terminal line is released only if, after final containment, the closure re-check and the receipt build, `monotonic() <= deadline`; otherwise the result is `XP3V3 INVALID deadline overrun ...`, all raw files stay on disk,
  and `final_receipt.json` records `deadline_overrun: true` and the late line under `verdict_before_deadline_check`. The check runs again after the receipts are written (and rewrites them if the writes crossed the deadline). STOP is subject to the same rule.
- Reproduced on CPU with the sealed v2 `Attempt.step()` / `main()` under an injected clock before the fix: rc 0 and `XP3V2 VERDICT` at 1201 s of a 1200 s budget (and at 1300 s after a slow final cleanup); v3 gives INVALID in each case.

## A2 (F2) — the flush and the lanes are identified by the torch source, not by a name fragment and a duration
The profile gate (`xp3v3_nsys_report.py`) additionally requires, for every one of the 2160 profiled replays (unit = [semaphore memset, flush reduction, reader] on ONE stream):
- **Lane identity:** Device, Ctx, Strm present, parseable and constant over the whole capture; the device must read `NVIDIA H200 (<n>)` and the hardware receipt must list exactly one H200; the profile process's receipt must be the 132-SM sm_90 device.
- **Reader:** the pinned `alu_stream<U,0,0,0>` kernel (demangled `(int)`-cast, bare-number or mangled spelling) launched with **GrdX=arm grid, GrdY=GrdZ=1, BlkX=512, BlkY=BlkZ=1** (all six axes are parsed and kept).
- **Flush reduction:** exactly ONE function — `at::native::reduce_kernel<512, 1, ReduceOp<float, func_wrapper_t<float, sum_functor<float,float,float>::operator()(TensorIterator&)::[lambda(float,float) (instance 1)]>, unsigned int, float, 4, 4>>` (nsys spelling with `(int)` casts as in the fetched H200 row `h200/results/ft2/bf16/n_cuda_gpu_trace.csv:41`; bare numbers also accepted) — with the launch configuration derived from the installed torch 2.14.1 source
  (`ATen/native/cuda/Reduce.cuh:1040-1185` setReduceConfig, `:74-215` ReduceConfig, `:1257-1266` semaphore memset; replicated for this one case in `reduce_config_1d`, unit-tested):
  contiguous 1-D 67,108,864 floats, dim 0, one output, 132 SMs, 2048 threads/SM -> vectorize_input (dim0 = 2^24), block **(512,1,1)**, values/thread 131,072, `target_grid = 132 x 4 = 528`, `ctas_per_output = clamp(528, 512, 8192) = 528`, grid **(1,528,1)**, global reduce, semaphore **4 bytes** (`4 x grid.x`).
  Any other name (another dtype/functor/ReduceOp, another kernel containing `reduce_kernel`) or other launch axes fails the profile. The (1,1024,1) grid of the fetched trace belongs to a different shape and is NOT accepted.
- **Memset:** the flush signature is exactly `(memset, reduce)` (the semaphore memset precedes the reduction: `Reduce.cuh:1257-1266`); the memset has EVERY launch field empty (GrdX/Y/Z, BlkX/Y/Z, Reg/Trd, StcSMem, DymSMem), `Bytes (MB)` printing `0.000`, and **Throughput x Duration = 4 bytes (+-2 %)**
  — the semaphore size derived above (the printed Bytes column alone is rounded to 0.000, so it is not the proof). `(reduce)` alone or a second reduction kernel is no longer accepted.
- Duration (`>= (256 MiB - 64 MiB)/4.8 TB/s = 41.9 us`) stays as a **necessary sanity** bound only; no duration proves which bytes a kernel read. The first real CUDA run decides whether torch behaves as the source says; a mismatch fails the profile and the whole result is INVALID — **the predeclared contract is not widened after data**.
- Reproduced through the ACTUAL CLIs before the fix: the sealed v2 reporter exits 0 (and the v2 analyzer gives `COMP_EQUIVALENT`) on a trace whose flush is `void foreign::reduce_kernel<double, Maximum>()` 1x1x1, on blank Device/Ctx/Strm, on `NVIDIA RTX 5070 Ti (7)`, on reader GrdY=23 / BlkZ=2, on a memset with BlkX=512, on the other-shape grid and on a missing memset; the v3 reporter exits 3 on each, next to a good control (both exit 0).

## A3 — wording
`EQUIVALENT` bounds the **gross event interval** (fixed event/graph-launch overhead included) of the isolated reader to +-3 %. It does **not** bound the device-kernel effect of compression to +-3 %; the profile's kernel-only C/O1 ratios are descriptive context.
`NO_ENGAGEMENT` means no *detectable gross zeros advantage* through this path; it is not counter evidence about whether the driver engaged compression. Dilution (v2 prereg) shrinks gross ratios toward 1, so the experiment can miss a kernel-level effect smaller than that dilution allows.

## A4 (F3) — documentation correction, no ABI change
The helper's partial-allocation rollback returns `rollback_failures`, the **count** of rollback calls that failed, not each call's CUresult; any non-zero count is INVALID (fail-closed). The per-call codes `{unmap, addrfree, release}` are recorded only for the normal explicit free (`xp3v2_free`). A failure before an allocation succeeds adds no row to `alloc` beyond what the INVALID text names. No helper change is made (it would alter the ABI/pins for a path that fails closed anyway).

## Unchanged claims
Release block: once, H200 VM, inside `okc_dev`, repo root, after root's clock lock + readback and root's NEW review, with price/HOLD/one-start-per-hour rules satisfied (root: last start 15:15:27.908 UTC, next >= 16:15:28 UTC, VM STOPPED at this writing; this package requests no box time).
`python3 -B -I dev/research/h200_explore_2026-10-31/xp3_v3/xp3v3_job.py --seal <manifest md5> --out h200/results/xp3v3_<UTC>`; last lines `XP3V3 VERDICT <NAME> ...` | `XP3V3 STOP ...` | `XP3V3 INVALID ...`, then `XP3V3 DONE`; exit 0 verdict/STOP, 3 INVALID.
Nothing here claims allocator legality, SGLang portability, physical compression, a speedup, or J2/serving qualification.
