# XP3 v2: one sealed, controlled O1/O2/C experiment on the judge pooler BF16 bytes (implementation sub-agent, Sonnet 5.5) - 2026-10-31

Own files: `dev/research/h200_explore_2026-10-31/xp3_v2/` and this note. Nothing else was edited (XP3 v1, XP1, XP2, `common/`, reviews, shared KB untouched).
Written ~14:55 UTC (`date -u`). **Status: built + CPU/compile-tested; NO vendor review yet, not self-approved, not run, no GPU/SSH/VM/queue/okc/git/network/download used.**
Labels: MEASURED = CPU/compile result below; CLAIMED = estimate or prediction; SOURCE = read from code.

## What it asks (and does not)
Job 0767 MEASURED that this H200/driver grants a `COMP_GENERIC` request to a 64 MiB VMM allocation (type 1 read back, byte round trip OK). It did not show engagement, speed, explicit-free
success, or that a driver-API allocator is legal/portable for SGLang serving (all still unknown; the prereg says so). This package asks ONE short timing question: for byte-identical data,
does the compressible request change the gross cold-L2 CUDA-graph replay interval of the pinned XP1 stream reader (U4/U8) vs an ordinary VMM allocation, for the judge's real pooler BF16
bytes, with zeros (positive) and random (negative) controls and an independent O2 twin for the A/A noise floor. Full rules: `xp3_v2/XP3V2_PREREG.md`. No full-serving, J2 or real-weight qualification.

## Review findings F1-F7 -> where fixed (all MEASURED on CPU unless noted)
| finding | fix | proof (CPU) |
|---|---|---|
| F1 error classes | helper returns every CUresult separately; `classify_capability/alloc`: only attribute 0, exact `CUDA_ERROR_NOT_SUPPORTED` (alloc stages 1-5, compressed granularity) or granted type 0 -> informative STOP (warm process only); OOM / INVALID_VALUE / NOT_INITIALIZED / unknown -> INVALID; VMM=0 stops before any allocation | `test_xp3v2_core` classification matrices; v1 `probe()` called all of rc 2/1/3 a STOP and raised on VMM=0 + ordinary failure (reproduced) |
| F7 ownership / cleanup | each allocation registered the moment GetProps succeeds, before validation/copy; teardown in `finally`: graphs reset, sync, VMM freed in reverse, unmap / address-free / release codes kept individually; any non-zero = INVALID; ordinary buffer must read back type 0 | copy failure on the 3rd fill frees all 3; property mismatch freed; `free_rc=1` -> INVALID (v1 said GRANTED, and leaked both on a copy failure: reproduced) |
| F3 output lifetime | `Graph(g, part)` registry holds graph AND output tensor until after the final sync; graphs reset before unmapping | weakref test: owners alive at every sync (v1 `do_nsys`: 0/4 alive, reproduced) |
| F4 + shared bug | `torch.sum(buf, dim=(0,), keepdim=True, out=<shape (1,)>)` | `torch.sum(x, out=out)` TypeError reproduced; v2 helper works on CPU tensors |
| F2 calibration | no calibration kernel, no subtraction: gross event interval only; dilution stated in the prereg | v1 source has `self._tmp.add_(1)`; arithmetic example: v1 net 0.9667 -> FASTER, v2 gross 0.975 -> EQUIVALENT |
| F5 evidence gaps | analyzer validates exact schema: 9 cells x 6 series x 100 finite positive samples, 54+54 numeric rows, 9+9 byte checks, 9 alloc rows, cleanup receipt, binary identity, cross-process equality, build-receipt binding | v1 returned `NO_ENGAGEMENT`/`CONFOUNDED`/`COMP_NEUTRAL` with `invalid=[]` on NaN, inf, 1 rep, missing numerics (reproduced); v2 INVALID on each |
| F6 profiling | strict both-arm, all 18 cells, 2160 replays; `[flush ops..., reader]` units, one stream, predeclared flush signature incl. the bounded semaphore memset, flush duration >= physical floor, schedule equality, per-op waits before/after, SVG lane diagram; failure = whole result INVALID | v1 report PASSed 32 readers each preceded by a memcpy (reproduced); v2 FAIL; v1 `NAME_M` misses the real `(int)` cast spelling (reproduced), v2 accepts both |

Other requested items: P4 with explicit 1830/3201 target, per-process window markers, logger liveness/coverage (also for the profile pass) = `xp3v2_p4.py`; one shared deadline + subreaper
containment after every child, normal exit and signals with an escape proof = `xp3v2_job.py` + `test_xp3v2_containment.py`; build/loaded/after binary identity (md5 + `/proc/self/maps`)
and pre/post closure of the seal; sealed prospective prereg with noise (A/A CI wholly in band vs `NOISE_UNRESOLVED`) separate from equivalence (`EQUIVALENT` vs `UNRESOLVED`).

## Real-data parser checks (SOURCE-first, no invented formats)
- nsys CSV columns and `[CUDA memset]` / `reduce_kernel` rows were checked against the fetched H200 trace `h200/results/ft2/bf16/n_cuda_gpu_trace.csv` (parser reads 7290 rows; 840 memset + 840 reduce_kernel recognised, memset has empty launch dims and Bytes 0.000).
- The smi log parser was run on the real `h200/results/floors_b/smi.csv` (78 lines, 0 unparsable). Existing smi logs are not 4096-multiples (line-flushed; the post-roll keeps the tail).
- The reader's demangled name in nsys output carries `(int)` casts (XP1 v2 review F1, `cu++filt` of the real 0766 symbol); the regex accepts casts, bare numbers and the mangled form.
- Header ABI: the SAME `xp3v2_vmm.cu` was compiled as host C++ against the judge CUDA 13.0 header and loaded through the real `Vmm` wrapper: struct receipt `sizeof(CUmemAllocationProp)=32`, `allocFlags` offset 24, `COMP_GENERIC=1`, `CUDA_ERROR_NOT_SUPPORTED=801` (static_asserts also pass in the nvcc 13.0.88 sm_90a object compile).

## Files / pins (`xp3_v2/MD5SUMS`; manifest md5 = SEAL below)
`xp3v2_vmm.cu` 152f7a1b, `xp3v2_run.py` 4e10f92d, `xp3v2_spec.py` a599c169, `xp3v2_analyze.py` a4dbe5f1, `xp3v2_nsys_report.py` 68e3a2ae, `xp3v2_p4.py` 0e5ab263, `xp3v2_job.py` 20275cee,
`xp3v2_sass.py` e1533fbe, `XP3V2_PREREG.md` f1c98c14, tests + fixtures + `preflight_local.sh`; external read-only pins: `xp1_alu_headroom/xp1_kernels.cu` 2c8c26ad (the reader, UNEDITED),
`common/sass_hist.py` d8e9e0df, repo `reference.py` 3e3b3ec1, `checks.py` 18be7875. **SEAL (md5 of MD5SUMS) = `2533fc428825ca25221c04adf35ec1da`** (recompute with `md5sum`; any edit to any pinned file changes it).
No dependency on XP1/XP2 v2 packages or on `xp_common.py` (its timer has the calibration bug).

## Root command (once, after review, H200 VM inside `okc_dev`, repo root, clock lock + `clock_gate` readback 1830/3201 done by root)
```bash
python3 -B -I dev/research/h200_explore_2026-10-31/xp3_v2/xp3v2_job.py --seal 2533fc428825ca25221c04adf35ec1da --out h200/results/xp3v2_$(date -u +%Y%m%dT%H%M%SZ)
```
- Queue timeout >= 1320 s (the job's own whole-attempt deadline is 1200 s). Expected ~6-9 min (CLAIMED); the cap is the shared 1200 s, not a sum of stage caps.
- Scheduling facts given by root: one start attempt per hour, last start 14:10 UTC, VM STOPPED 14:17:38 UTC -> next start not before ~15:10 UTC; readiness may wait for that window.
- **Receipt parse** (all in `OUT`): `tail -n 2 OUT/verdict_line.txt` is the verdict line; exit code 0 = `XP3V2 VERDICT <NAME>` or `XP3V2 STOP ...` (informative, from the warm-up process only), 3 = `XP3V2 INVALID ...`.
  `python3 -I -c "import json;f=json.load(open('OUT/final_receipt.json'));print(f['verdict_line'],f['containment_events'],f['descendants_at_exit'],f['closure_after']['ok'],f['elapsed_s'])"`
  `python3 -I -c "import json;d=json.load(open('OUT/verdict.json'));print(d['verdict'],d['invalid'][:5],d.get('zeros_status'),d.get('zeros_control'),d.get('random_control'),d.get('judge_bf16'))"` (exists once the analysis step ran)
  Tables/plots: `xp3v2_report.md`, `xp3v2_cells.csv`, `nsys_report.md`, `nsys_ops.csv`, `nsys_lanes.svg`. A VERDICT is only believable with `containment_events == []`, `descendants_at_exit == []`, `closure_after.ok`.
- Verdict names: `COMP_EQUIVALENT | COMP_FASTER | COMP_SLOWER | COMP_MIXED | COMP_UNRESOLVED | NO_ENGAGEMENT | CONTROL_UNRESOLVED | CONFOUNDED | NEGATIVE_CONTROL_UNRESOLVED | INVALID`.

## Local checks done (MEASURED, CPU/compile only) - `OKC_NOLOCK=1 dev/gpurun bash xp3_v2/preflight_local.sh` printed `XP3V2 PREFLIGHT OK (no GPU used)`
- judge nvcc 13.0.88 builds the helper object (6 exported symbols, static_asserts hold) and the pinned reader cubin for sm_90a; the SASS gate passes on it (U4: 4 and U8: 8 `LDG.E.128.CONSTANT`, no other load class).
- 93 unit tests (core 20 / analyze+P4+profile 49 / old false passes 10 / containment + whole-job chain 14; ~2 min, most of it real sleeps) all pass.
  Containment: a double-forked, setsid, SIGTERM-ignoring, stopped and orphaned descendant is killed after a normal exit (attempt fails), at timeout, at the shared deadline and on SIGTERM to the supervisor.
  Whole chain on a sandbox copy with stub tools: valid fabricated sides -> `VERDICT COMP_EQUIVALENT`, containment events `[]`; failing `nsys stats` (rc 7), failing block, leaked descendant, hanging warm-up under a 70 s deadline, warm-up STOP, zero-gain positive control, seal mismatch, dirty out dir all behave as specified.
- NOT reproduced by me: the v1 `xp3_job.sh` shell chain ignoring an nsys failure (Sol measured it); the v2 chain test above is its control.

## NOT verified (needs the H200) - the warm-up process fails fast and cheaply on any of these (INVALID, no timing spent)
CUDA execution of every v2 helper/driver path (signatures changed vs 0767's v1 helper; layout receipt is host-compiled only); torch/graph interplay of the corrected `flush_sum` on CUDA; the real flush
signature of a 1-D 64M-float sum (a different shape than the fetched trace; predeclared signatures cover 1 or 2 reduce kernels, with or without the memset); real nsys naming/streams for U4/U8; torch device
`uuid` attribute; the P4 busy-sample count (estimated 20+ per block, rule needs 10; INSUFFICIENT = INVALID by rule); whether `COMP_GENERIC` reads change anything (the question itself).

## Risks / honest limits
- A fail-stop on profile or P4 discards otherwise good timing (by design, Yannic's both-arm rule); the unblessed clean headline is kept in `verdict.json` for learning only.
- Gross ratios are diluted by fixed overhead; EQUIVALENT is weak. Kernel-only C/O1 from the profile is context, not the estimator.
- The zeros numerics check is value-weak (expected XOR 0); poison + all-partials-zero + the byte checks + the profile's reader grid/duration cover "the kernel ran"; non-zero datasets carry the real checksum.
- Needs two different-vendor reviews before root runs it (AGENTS.md). Not self-approved.
