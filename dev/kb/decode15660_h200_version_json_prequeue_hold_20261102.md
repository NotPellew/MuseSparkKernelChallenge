# decode15660 H200 prequeue runtime HOLD (2026-11-02)

## Tried / measured

The exact reviewed `decode15660v1` long adapter was launched once with release `daa9401e7f41fd7a877e5742548689497904d362b9f91424fb2c40583c84b3a5` and unchanged sequencer SHA256 `12d4c58d694e94987b30198161ccd212793ed082ba89865f290f6889a8a6c8ed`. All 144 frozen named files plus the three materialized runtime bindings passed local and remote verification. The fresh job quote was $2.30/GPU-hour.

The pinned HOST guard returned rc 3 before queue submission: `/usr/local/cuda/version.json` was absent. Earlier independent PATH-Python, interpreter SHA, nvcc SHA/realpath, CUDA 13.0 and Torch 2.14.1+cu130 probes passed, so the established blocker is the guard-required CUDA metadata file, not a claim that nvcc or CUDA is absent.

There is no queue ID, packet output, prepare/JIT, compiler count, correctness result, timing, speedup, or serving conclusion. Scientific attempts and retries are both zero. HOST fetch succeeded and packet absence was confirmed; container stopped/PID 0/context-CID joins passed.

Evidence: `h200/results/decode15660_host_v1_attempt1_prestart_host/FINAL_SCIENCE_ANALYSIS.json`, `h200/results/decode15660_host_v1_attempt1/decode15660v1_host/host_receipt.json`, and `h200/results/decode15660_host_v1_attempt1/BATCH_DONE.json`.

## Do not retry

Do not rerun the same sealed adapter against this runtime while `/usr/local/cuda/version.json` is absent: the failure is deterministic and before the queue. Do not manufacture that file, weaken the guard, substitute a local DSO/cache, or convert this into a scientific retry. The generic driver's `ABORTED_RECOVERY_REQUIRED` text is a missing-queue-field join after prequeue failure, not uncertain submission.

## REVISIT

A future attempt needs a new ROOT-reviewed physical/runtime binding that resolves the genuine CUDA metadata mismatch and is again verified at the actual runtime destination. Preserve the original gate and all raw evidence; any changed runtime or guard requires its own review and fresh output window.

Closure is complete: API STOPPED/HOLD, fuse inactive, owner inactive, both locks released. One normal VM start was used; no second start, queue retry, OKC, Git, scored, or serving action occurred.
