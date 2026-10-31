# XP3 v2 pre-registration: compressible-request VMM memory, O1/O2/C controlled stream read of the judge's pooler BF16 bytes

Written 2026-10-31 ~14:50 UTC (live `date -u`) by an implementation sub-agent, BEFORE any XP3 v2 data exist. PROSPECTIVE: the rules below are fixed by the md5 of
this file in `MD5SUMS`; the job refuses to start on any mismatch (root passes the manifest md5 as `--seal`). Old seals (XP3 v1, XP1, XP2) are untouched.
**DIAGNOSTIC.** Not a candidate, not a serving claim, not a port. No full-serving, J2 or real-weight qualification is attempted or implied.
Status of this package: built and CPU-tested only; **no vendor review yet, not self-approved, not run.**

## What is already MEASURED (context, not a result of this experiment)
Job 0767 (XP3 v1 probe-only, H200, driver 580.173.02; `h200/results/xp3_probe_only_20261031_attempt1/.../probe.json`, adjudicated in `batch0766_0768_results_sol.md`):
VMM attribute 1, generic-compression attribute 1, an ordinary 64 MiB VMM allocation granted type 0, a `COMP_GENERIC`-requested allocation granted type 1 read back from
the handle, and a 64 MiB byte round trip identical. **That is availability/eligibility of that allocation only.** It says nothing about physical compression, engagement,
read speed, explicit-free success, or the legality/portability of a driver-API allocator in `prepare()` or in SGLang. This experiment reads that fact only as the reason it is
worth asking the timing question; it does not rely on it (every process re-derives it).

## Question (one causal knob)
Does allocating byte-identical data with `allocFlags.compressionType = COMP_GENERIC` (arm **C**) instead of 0 (arm **O1**) change the **gross CUDA-event interval of one
cold-L2 CUDA-graph replay** of the pinned XP1 stream reader (U4 and U8, N=0, MIX=0, TAG=0, unedited `xp1_kernels.cu`), for
- the real question: the judge's own `generate_weights(5151)["pooler"]` BF16 bytes (4096x8192, 64 MiB; prefix reads of 16.8 / 37.7 / 67.1 MB = the o / qkv / pooler plane sizes),
- a **positive control**: zeros (best case for any compressor),
- a **negative control**: uniformly random bytes (incompressible: exposes any mapping effect that is not compression),
and **O2**, an independent second ordinary allocation (own allocation, own graph), is the **A/A twin** that measures the noise floor of the O1-vs-X comparison.
Everything else is identical: driver copy-in path, granularity rule, VA reservation / map / access, reader kernel, launch config, stream, flush, bytes read.

## Fixed schema (all in `xp3v2_spec.py`, md5-pinned)
3 datasets x 3 sizes x 2 readers x 3 allocation kinds = **54 series per block**; each series exactly **100** finite positive gross samples after 3 discarded rounds;
**9** allocations per process (3 datasets x O1/O2/C), each byte-compared through the driver to its source; **54** captured-graph numeric checks before AND after timing
(output buffer poisoned first; XOR fold vs the source bytes; for zeros every grid partial must be exactly 0 — a weak value check, labelled so; the poison tail beyond the
grid must be untouched). Processes: warm-up (throwaway, 8 reps, never evidence) -> **B1** (forward start) -> **B2** (reverse start) -> separate **profile** pass.
Each process is fresh (new allocations, new graphs). Each cell's 6 series are visited each round in forward order on even rounds and reverse order on odd rounds
(block 2 starts reversed); rounds 2k, 2k+1 form one **balanced pair**.

## Estimator and interpretation (fixed now)
- **Timing = GROSS.** `flush (torch.sum(dim=(0,), keepdim=True, out=(1,)) over a 256 MiB buffer) -> start event -> graph.replay() -> end event -> synchronize`; the interval
  contains the fixed event/graph-launch overhead (about 4 us at the judge, CLAIMED) and **nothing is subtracted**. v1 subtracted the duration of a real `add_` kernel (review finding 2).
- Per cell and block: unit ratio = geometric mean of the two per-round ratios of one balanced pair (50 units); statistic = median of units; 95% CI = 2000-resample bootstrap of
  the units (fixed seed 20261031). Ratios are C/O1 (the question) and O2/O1 (A/A).
- **Dilution:** with true kernel time k and fixed overhead d, a gross ratio is (rho*k+d)/(k+d): effects are shrunk toward 1 by k/(k+d). So FASTER/SLOWER are conservative, and
  EQUIVALENT is **weaker** than "within 3%": it only bounds the gross interval. The profiled pass supplies kernel-only C/O1 ratios (context, never the estimator).
- **Noise (A/A) classes per cell/block:** `NOISE_OK` if the O2/O1 CI lies wholly inside [0.985, 1.015]; otherwise `NOISE_UNRESOLVED`, and the cell is `UNRESOLVED`.
  An A/A **median** outside 1 +- 0.015 anywhere is INVALID (twins that differ systematically).
- **C-vs-O1 classes per cell/block (only when NOISE_OK):** `FASTER` CI upper < 0.97; `SLOWER` CI lower > 1.03; `EQUIVALENT` CI wholly inside [0.97, 1.03]; else `UNRESOLVED`.
  A cell counts only if both blocks agree, else `UNRESOLVED`. (Judge noise bands: bf16 1 %; this microbench uses 3 % because of the dilution above.)
- **Floor:** an ordinary arm whose gross median is below `bytes / 4.8 TB/s` is INVALID (physically impossible: gross >= kernel >= floor). Compressible arms are exempt; if one is
  below the uncompressed floor it is reported INFERRED (fewer physical bytes), never as a compression ratio.
- **Verdict precedence** (names fixed): zeros control cells = the four {qkv, pooler} x {U4, U8}: all FASTER -> ENGAGED, all EQUIVALENT -> `NO_ENGAGEMENT`, anything else ->
  `CONTROL_UNRESOLVED`. Then random negative control (6 cells): any FASTER/SLOWER -> `CONFOUNDED`, any UNRESOLVED -> `NEGATIVE_CONTROL_UNRESOLVED`. Then the 6 judge cells:
  all EQUIVALENT `COMP_EQUIVALENT`, all FASTER `COMP_FASTER`, all SLOWER `COMP_SLOWER`, any UNRESOLVED `COMP_UNRESOLVED`, else `COMP_MIXED`.
  A judge result is informative about "does compression help the read" **only** after ENGAGED. No compression ratio is ever reported.
- **Predictions (CLAIMED, none measured):** BF16 N(0, 1/sqrt K) weights have a skewed sign/exponent byte plane (entropy descriptors are recorded: MEASURED data properties, not
  compression results) and an almost full-entropy mantissa byte plane; a generic block compressor may find little. A `NO_ENGAGEMENT` or `COMP_EQUIVALENT` outcome would be a
  perfectly informative null, and is the single most likely outcome.

## INVALID (whole result, fail-stop; nothing is re-rolled)
Any of: seal / pinned-file mismatch before or after; compiler not V13.0.88 or hardware not an H200 / sm_90 / 132 SMs; built reader fails the SASS gate (exactly one SASS
function per arm, exactly U `LDG.E.128.CONSTANT`, no other load class); any `.so` md5 differing between build receipt, process start, after load, process end, or not mapped in the
process; helper struct-layout receipt != (32, 24, 1, 801); capability not exactly (VMM=1, COMP=1, all granularities rc 0); any allocation not exactly what was requested
(ordinary read back type 0, compressible read back type 1, rollback clean); any byte mismatch (pre or post timing); any numeric row off; any cleanup code non-zero (unmap /
address-free / release individually recorded, graphs reset before unmapping); non-finite or non-positive or missing sample, wrong count, extra or missing series/cells; data
bytes differing between processes; A/A median off; ordinary arm below floor; P4 (below) not VALID in B1, B2 or the profile pass; profile (below) not PASS; a leftover
descendant process after any step; a step timeout; the shared deadline; a signal. **STOP** (informative, exit 0, "no experiment possible", only from the warm-up process):
a capability attribute query returning 0 or `CUDA_ERROR_NOT_SUPPORTED`, a compressible `cuMemCreate/Reserve/Map/SetAccess` returning exactly `CUDA_ERROR_NOT_SUPPORTED` (stages
1-5), or success with granted type 0. Every other CUresult (INVALID_VALUE, NOT_INITIALIZED, OOM, unknown, library/symbol missing) is INVALID, never STOP (review finding 1).

## Clock (P4), per timing process and for the profile pass
`nvidia-smi --query-gpu=timestamp,clocks.sm,clocks.mem,clocks_event_reasons.active,power.draw,utilization.gpu -lms 100` runs from before to after each of B1, B2 and the profile
process. Each process writes **window markers** (start/end epoch around allocations ... last post-check, or the whole profiled region). VALID needs inside the window: >= 10 busy
samples (util > 0); **every busy sample at exactly SM 1830 MHz and memory 3201 MHz**; no slowdown bit (0x4 0x8 0x20 0x40 0x80 0x200 0x400); the log starts at or before the window
start, ends at or after its end, has no gap > 0.6 s across it, and every line parses. Root performs the clock lock + readback (`clock_gate`) beforehand (precondition, not
re-verified by the job beyond the busy-sample check). Expected window ~3-6 s per block (CLAIMED, estimate: ~5.6k samples at ~0.25 ms); INSUFFICIENT busy samples = INVALID by rule.

## Profile (separate process, never the estimator), both arms, every headline cell
`nsys profile -t cuda --cuda-graph-trace=node --capture-range=cudaProfilerApi`, O1 and C arms of **all 18** (dataset, size, U) cells, 60 flush+replay+sync rounds each = **2160**
profiled replays in a pre-registered order (`xp3v2_spec.expected_schedule`). The strict check (`xp3v2_nsys_report.py`) requires: the schedule file equals the regenerated one;
every captured GPU operation is accounted for and sits on **one** stream/device/context; each unit is [flush ops..., reader] with the SAME predeclared flush signature —
`(reduce)`, `(memset, reduce)` or `(memset, reduce, reduce)`; the memset a small launch-less memory op (<= 4 KiB) — real torch 2.14 H200 rows show memset-then-one-reduce
(`h200/results/ft2/bf16/n_cuda_gpu_trace.csv:40-41`); the reduce kernel(s) last >= (256 MiB - 64 MiB)/4.8 TB/s = 42 us (a flush that cannot have read the buffer is no cold-L2 flush);
the reader's demangled spelling `alu_stream<(int)4, (int)0, (int)0, (int)0>` (nsys prints `(int)` casts; mangled accepted too) with the recorded grid x 512; same-stream operations never
overlap; all durations finite positive; exactly 60 replays per (cell, arm). Outputs: per-operation CSV (execution, wait before, wait after for every op), medians table with x-floor
and INFERRED wait reasons, kernel-only C/O1 ratios, and an SVG lane diagram (one row per observed stream, boxes sized by measured time; arrows only for same-stream order, there are no cross-stream waits unless the check failed).

## Budget
Expected ~6-9 min (builds ~30 s, warm ~40 s, B1/B2 ~40 s each, profile ~90 s, export/report/analysis ~60 s; ALL CLAIMED). **One shared deadline of 1200 s** for the whole attempt
(including cleanup); stage caps (build 240 s each, warm 240, blocks 240 each, profile 300, export 150, report 90, analysis 120) are upper bounds drawn from it, not additive; the last
40 s is reserved for cleanup (analysis may use it). Root queue timeout >= 1320 s. One attempt; a failure is not re-rolled (a new question needs a new prereg).

## Containment (tested on CPU with escaping descendants)
Every step: own session; the supervisor is a Linux child subreaper; after EVERY step (normal exit included), at timeout, on SIGTERM/SIGINT/SIGHUP and on any exception, all descendants
(found by /proc ppid closure, independent of sessions/process groups/`timeout`) are SIGCONT+SIGTERM'd, then SIGKILL'd until none remain; a descendant left after a normal exit fails the attempt.

## What this cannot prove
Granted != compressed; engagement is inferred only from the zeros control's time (no counter is read). Not a serving result: needs a driver-API per-weight allocator in `prepare()`
(legality and SGLang portability unreviewed and NOT implied by 0767 or by any result here), real-model weights (the judge generator is a stand-in), TP/EP layouts, L2 sharing
with concurrent kernels, and explicit-free/reclamation semantics beyond the single short-lived process here. Single specimen at the flat 1830 / 3201 MHz clock; a streaming reader is
not a GEMV. A byte-plane repack is a different experiment and is not started.

## Root release block (exact; the seal md5 and pins are in `dev/kb/xp3_compression_v2_2026-10-31.md`)
Run once, on the H200 VM, inside `okc_dev`, at the repo root, after the clock lock and `clock_gate` readback (SM 1830 / mem 3201), with HOLD/price/one-start-per-hour rules satisfied:
`python3 -B -I dev/research/h200_explore_2026-10-31/xp3_v2/xp3v2_job.py --seal <manifest md5> --out h200/results/xp3v2_<UTC>`
Last stdout line pair: `XP3V2 VERDICT <NAME> ...` | `XP3V2 STOP ...` | `XP3V2 INVALID ...`, then `XP3V2 DONE`. Exit 0 verdict/STOP, 3 INVALID. Receipts: `verdict_line.txt`, `final_receipt.json`
(steps, containment events, descendants at exit, closure after), `verdict.json`, `xp3v2_report.md`, `nsys_report.md`, `nsys_lanes.svg`, raw per-block JSON.
