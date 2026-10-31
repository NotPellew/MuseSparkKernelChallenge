# XP3 v4 independent exact-release review — Kimi

Review evidence date: **2026-10-31 16:46:46 UTC** (live `date -u`). Scope is the sealed **one-attempt, 1200 s XP3 diagnostic**, not a serving, allocator-legality, compression-ratio, or performance qualification. Paths are relative to `dev/research/h200_explore_2026-10-31/` unless qualified.

**Reviewed source seal:** `xp3_v4/MD5SUMS` = **`ef9f8c5f135e06d477711d8708f07392`**, with **37/37 entries matching before review**. The unchanged v3 seal **`bff4c851e88564124feccb878dd671f1`** also matched **29/29**. Prior scope was read from `xp3_v3_review_sol.md` MD5 **`c0480b569658ac1f78d16c802f22ef5c`** and `xp3_v2_review_sol.md` MD5 **`7dd912b08d07725d92440c1090387ac9`**. No other v4 review was consulted.

## Operational first-attempt verdict: CLEAR

I found **no scoped release blocker** in this exact v4 seal. The two v3 findings are repaired at the actual supervisor and reporter/analyzer boundaries, with valid controls. This exact seal is therefore clear for **root to decide whether to make one bounded first CUDA attempt** under the preregistered controls. It is not permission for this reviewer to execute, not a claim that CUDA has run, and not a guarantee that the first attempt will pass.

The release remains: default **1200 s** whole-attempt budget (`xp3_v4/xp3v4_job.py:398`), **30 s** cleanup reserve (`:49`, `:168-180`, `:194`), root outer timeout **at least 1320 s**, a fresh empty output directory (`:405-409`), and **one attempt with no retry or post-data criterion rescue**. Root retains fresh price, exclusivity, physical clock lock/readback, fresh-directory/fetchability, keeper/HOLD, start-spacing, and stop decisions. SIGKILL cannot be intercepted by these handlers, and an instruction-sized race after the last settlement check remains possible; neither is claimed solved (`xp3_v4/XP3V4_PREREG.md:9`).

## Scientific-interpretation verdict: CLEAR AS A DIAGNOSTIC CONTRACT; NO RESULT YET

The preregistered evidence and interpretation contract is internally coherent for the narrow gross cold-graph stream-read question. **No XP3 v2/v3/v4 CUDA result exists here.** Fabricated traces and whole-job controls establish CPU control-plane behavior only.

Any future result keeps all existing limits:

- Ratios are **gross event intervals**, including fixed event/graph overhead with nothing subtracted. Overhead dilutes effects toward 1. `EQUIVALENT` therefore bounds only the gross interval, not an isolated compression-kernel effect to ±3%.
- `NO_ENGAGEMENT` means no detectable gross zeros advantage, not proof that the driver never compressed. `GRANTED` is allocation capability/readback only, not engagement, physical compression, or speed.
- `STOP` is informative only for the preregistered warm-up unsupported/not-granted boundaries (`xp3_v4/xp3v4_job.py:337-344`). Infrastructure, cleanup, signal, deadline, schema, profile, and clock failures are **INVALID**, not STOP.
- No speedup, compression ratio, allocator serving legality, SGLang portability, or J2 readiness follows. The numerical bands and verdict rules are unchanged (`xp3_v2/xp3v2_spec.py:21-23`); no new band or post-data rescue is reviewed or implied.

## F1 repair — final signals cannot escape as VERDICT or STOP

**Source proof:** `xp3_v4/xp3v4_job.py:383-391` converts an intended `XP3V4 VERDICT` or `XP3V4 STOP` to INVALID when `att.stop_sig` is latched, while retaining the v3 deadline rejection. Final containment and the pre-closure signal check remain at `:420-429`. The two-pass publication loop at `:430-440` calls `settle()` before each write and repeats after a signal, an overrun, or a write crossing the deadline. The receipt records `signal_received` at `:434-438`. Terminal printing and exit status use the settled final line at `:441-443`: only VERDICT/STOP exit 0; INVALID exits 3. A signal caught at the first write therefore causes a second INVALID rewrite rather than successful publication.

**MEASURED old-then-new actual-main proof:** I ran the sealed four focused regressions with CUDA hidden and bytecode disabled: **4/4 PASS in 1.613 s** (`xp3_v4/review_kimi_scratch/finalization.log`). They deliver real SIGTERM/SIGINT/SIGHUP during actual final closure and immediately after the first final-receipt write, for both VERDICT and STOP. Old v3 exits 0 with the intended success; v4 records the signal, rewrites INVALID, and exits 3. Unsignalled VERDICT/STOP controls pass, and injected publication-time deadline crossings remain INVALID.

I added an independent boundary not covered by those four methods: a real SIGTERM immediately after the first **`verdict_line.txt`** write. In `xp3_v4/review_kimi_scratch/boundary_matrix.json:157-169,199-211`, old v3 still publishes VERDICT/STOP with rc 0 despite `stop_sig=15`; in `:241-253,283-295`, v4 rewrites `XP3V4 INVALID supervisor signal 15...`, records `signal_received=15`, and exits 3. Both normal controls and both first-write deadline controls behave correctly (`:142-310`). Only device-producing `run()` and the monotonic clock are substituted; real main, closure, containment, receipt writes, signal handlers, terminal lines, and exit codes are used. Simulated 1199/1201 s clocks are boundary injections, not elapsed GPU attempts.

## F2 repair — exact float-SUM specialization, including spellings

**Source proof:** `_I` accepts optional `(int)` casts and captures all four integers (`xp3_v4/xp3v4_nsys_report.py:39-45`). `classify()` now requires the captured tuple to equal **`(512,1,4,4)`** at `:124-126`; otherwise the operation is `other`. `evaluate()` rejects unrecognized operations at `:185-195` and separately enforces the source-derived reduction launch at `:209-212`. The production analyzer imports this v4 evaluator (`xp3_v4/xp3v4_analyze.py:25`) and makes profile failure whole-result INVALID at `:73-75`.

**MEASURED actual CLI proof:** my independent matrix used complete fabricated **2160-replay** results with manifest-matching source-hash receipts. For each independent mutation—first integer 512→256, second 1→2, third 4→1, and fourth 4→1—the old v3 reporter and analyzer both return 0 / `COMP_EQUIVALENT`, while the v4 reporter and analyzer both return 3 / INVALID (`xp3_v4/review_kimi_scratch/boundary_matrix.json:49-140`). Cast and bare correct specializations both pass reporter and analyzer on v3 and v4 (`:2-48`). This exercises the real regex → classify → evaluate → analyzer path, not a helper-only test. An initial scratch control without sealed source hashes was correctly INVALID; binding those fabricated receipts to the actual manifest pins produced the valid matched controls. No fixture is hardware evidence.

## Inherited supervision, flush geometry, and P4 compatibility

An independent AST comparison confirms that **`Attempt`, `set_subreaper`, `_pdeathsig`, `ppid_map`, `descendants`, `reap`, `alive`, and `contain` are identical between sealed v3 and v4**. The supervisor diff is limited to v4 naming, final signal settlement/receipt fields, and v4 analyzer/reporter invocation. The supplied root index records **14 real-process/whole-stub-chain containment methods PASS in 119.177 s**; its log hashes match the index. I did not repeat unrelated broad suites, but independently ran the valid whole-chain and warm-STOP real-process controls: **2/2 PASS in 14.022 s** (`xp3_v4/review_kimi_scratch/whole_chain.log`).

The flush contract is source-compatible with the unchanged production runner:

- `xp3_v2/xp3v2_run.py:234-250` reduces a contiguous FP32 buffer of `S.FLUSH_BYTES//4` elements over `dim=(0,)` into a one-element FP32 sink; `xp3_v2/xp3v2_spec.py:18` fixes 256 MiB, hence 67,108,864 inputs and one output. `Timer` enqueues flush → start event → one graph replay → end event on the current stream, with no subtraction (`xp3_v2/xp3v2_run.py:239-258`).
- The pinned torch header supports 512 maximum threads and output vector size 1 (repo-root `.venv-judge/lib/python3.12/site-packages/torch/include/ATen/native/cuda/Reduce.cuh:59-62,920-940`), input vectorization and the 1-D config derivation (`:1039-1185`), and `ReduceOp<...,vt0,input_vec_size>` plus current-stream semaphore memset/launch (`:1257-1289`). For this case the derived result is block **(512,1,1)**, grid **(1,528,1)** on 132 SMs, global reduction, and a **4-byte** semaphore. This agrees with `reduce_config_1d()` and the new `(512,1,4,4)` identity.
- The job's six-field 100 ms SMI query (`xp3_v4/xp3v4_job.py:335,349-359`) matches `xp3_v2/xp3v2_p4.py:38-56`. Runner epoch windows bracket allocations through post-checks/teardown (`xp3_v2/xp3v2_run.py:503-555,623-632`), and P4 enforces coverage, gaps, at least ten busy samples, exact 1830/3201 MHz, and slowdown bits (`xp3_v2/xp3v2_p4.py:59-116`). Analyzer makes failed or insufficient P4 evidence INVALID (`xp3_v4/xp3v4_analyze.py:63-72`). These are sampled clock checks, not proof of stability between samples.

**First CUDA remains untested.** Real torch dispatch, driver/ABI behavior, allocation support, actual Nsight naming/geometry/traffic, and P4 sample sufficiency may fail. A reduction-name, launch-axis, memset, schedule, or P4 mismatch must produce the already-fixed INVALID outcome; it must not trigger widening, padding, a retry, or reinterpretation after data.

## Review isolation and final closure

No GPU/CUDA initialization, compiler, SSH, H200/VM/queue/okc operation, git, network, install, package source edit, or subagent was used. Tests used CUDA hidden and `-B`/bytecode disabled. Writes are limited to this review and `xp3_v4/review_kimi_scratch/`; all other work was preserved.

Final post-review source hashes and the review MD5 are recorded in `xp3_v4/review_kimi_scratch/pins.after.json`.
