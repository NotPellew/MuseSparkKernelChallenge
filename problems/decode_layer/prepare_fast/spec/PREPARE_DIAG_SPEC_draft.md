# DRAFT: prepare() diagnostic for prepare_fast items 1 / 3 (root arranges review, seal and the H200 slot)

Status: DRAFT, nothing sealed, nothing run, no H200 access used by its author. It cannot start until KernelLab's corrected, reviewed and sealed successor of rnx2 / rnx2w exists, `APPROVED_BASES.json` lists its md5, and `pf_patch.py --mode emit-candidate` has produced the three sealed arms. This is a **prepare wall-clock and path diagnostic**, not a kernel timing job and not an okc check.

## What it must answer (and what it must not)
- Q1 (item 1): how much shorter is `prepare()` when every load_inline build is one bounded batch, on a torch-extension-cold box, at the judge's concurrency (5 workers) and at 7?
- Q2 (item 3): does the healthy path now load no SGLang JIT, and what does that save on a warm and on a cold SGLang cache?
- It does NOT measure kernel speed, does NOT qualify a candidate, does NOT authorise okc check / submit, and says nothing about serving. Kernel timing needs its own run under `h200/spec/RUN_TEMPLATE.md`.

## Arms (all four files differ only by the generated delta; md5s printed first, hard-asserted before anything loads)
| arm | file | items |
|---|---|---|
| A | corrected base X (pinned md5) | none |
| A2 | the same file X in a second slot (same md5, own process, own empty ext dir): the A/A control | none |
| B1 | `pf_patch --items 1 --workers 5` | 1 |
| B1w7 | `pf_patch --items 1 --workers 7` (only for the 5-TU base; for the 2-TU WGS-only base W=5 already covers all builds) | 1 |
| B3 | `pf_patch --items 3` | 3 |
| B13 | `pf_patch --items 13 --workers 5` | 1+3 |
Blocks: a balanced Latin-square order over fresh processes, n >= 4 per arm (each block runs every arm once in a different rotation). No re-rolls: a rule change = a new prereg and a new run.

## Cache regimes (each its own block set, never mixed)
- R1 judge-like: torch-extension dir EMPTY (a fresh `TORCH_EXTENSIONS_DIR` per process, created by the job and checked empty at start), SGLang JIT cache and Triton cache WARM from a throwaway warm-up process that ran arm A once on the same box before the measured processes (it must not share the measured per-process ext dirs).
- R2 SGLang-cold (single pass per arm, descriptive): SGLang JIT cache EMPTY (a fresh `SGLANG_*` cache dir; arm A is expected to exceed 300 s and is run with a 1,500 s cap and labelled DIAGNOSTIC; B3 / B13 must not touch SGLang's JIT at all).
- After any VM restart the first process of the batch is the throwaway warm-up (template item 4).

## Per-arm path gate (BLOCKER, checked right after prepare in the same process, and again in the analysis)
From `st["prep_receipt"]` and `st["prep_receipt"]["prepare_fast"]` (arms with item 1):
- `builds_late == []`, `builds_err == []`, `att_ok`, `ma_ok`, `bfp`, `v18_ok == ["o","qkv","un"]`, `gld_lt_T == [128, 256]`, `np_moe_bad == []`, `moe_layout` as designed for the base (rnx: `rnx`; WGS-only successor: `wgs_only` with `ma_sfx` non-empty).
- Item-3 arms: `bank == false`, `mandatory == []`, `sgl_jit == "not_probed"`. Base / B1 arms: `bank` as the base designs it (the base's own state is the control).
- Item-1 arms: every task `done`, `not_scheduled == {}` on the H200, `built_by_consumer == []`, `live_at_close == []`, `closed == true`, `peak_running <= workers`, `arch_env == "9.0a"`.
- The load_inline log (the job's own wrapper around `torch.utils.cpp_extension.load_inline`): the identical multiset of (name, source md5, flags) in every arm = the same build identities; item-1 arms: every call on a `pf-build-*` thread and none after `prepare` returned. Any difference = INVALID (not a result).
- A wrong path, a late/failed build, a missing receipt, a non-empty ext dir at start, a warm-up that shared a measured dir, or an SGLang JIT compile observed in an item-3 arm (process census: no nvcc whose command line names an SGLang JIT source) = INVALID for that block; a block set with fewer than 4 valid blocks per arm = INVALID, never a partial verdict.

## Raw data (all from raw files by script, nothing typed)
Per process: the stdout `[np1b] t=... <phase>` stamps (phase wall), `[prep2] receipt`, `[prep2] pf_receipt` (task state, worker, t0, t1, consumer waits, close wait), the load_inline log with a monotonic stamp, peak process-tree RSS and CPU count (read-only `/proc` sampling at 100 ms by the job, outside the candidate), `nproc`, `MemTotal`. No candidate-side process, no timing patch.

## Read-out (a per-operation table, then lane diagrams; template + Yannic's 10-31 rule)
1. Table, one row per build / step / consumer wait: start, end, execution time, the wait before and after it (with the reason: worker busy / dependency / consumer waiting for the build / admission), and its time against the floor it can be compared with (the single-TU compile time measured alone in the same run is the only honest floor here; where none exists the column says "no floor").
2. Lane diagram, one row per worker thread plus the main thread, boxes sized by measured time, an arrow for every wait on a build. Produced by script from the receipts.
3. Time moved, not only removed: how much of the saving is the overlap of the serial builds (item 1) versus the removed bank / probe (item 3), shown as the main thread's critical path before and after.
4. No clean/profiled split and no nsys pass: nothing here is a timed kernel. The job header says so (RUN_TEMPLATE item 8, "numerics-only may skip").

## Pre-registered rule (to be fixed and md5-sealed together with the arm hashes before any data)
- Statistic: median `prepare_full_s` per arm over its valid R1 blocks; effect = A - B (seconds).
- Noise band: the A vs A2 median difference plus the larger arm's range. A result counts only beyond that band.
- Verdicts: `B_FASTER` (effect > band and > 10 s for B1 / B13, > 3 s for B3), `NOT_FASTER`, `INVALID`. R2 is reported as a single descriptive number per arm.
- Only prepare time is judged. Memory: if peak process-tree RSS of an item-1 arm exceeds 80 % of `MemTotal`, or any process was OOM-killed, the arm is INVALID for the worker count that caused it and the lower count is the answer.

## Box / process rules (root)
Exclusive box; `h200/spec/RUN_TEMPLATE.md` items 1-5, 12-14 apply as written; item 6 (clock lock) and 7-8 (graph timing, nsys) do not apply and the header says why. Fresh results directory (the job refuses a non-empty one). Queue-line timeout covers the warm-up, 4 blocks x arms x ~(150 + checks) s, the R2 pass and the analysis. Reviews before release: KernelLab plus one other vendor for the job code (the generator and the scheduler are separately reviewable: `tests/run_all.sh`).
