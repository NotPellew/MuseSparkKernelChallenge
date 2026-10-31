# Run template: what every new box A/B, timing, or gate job must have (T3, 2026-10-31)

Use it as the review checklist for any new job spec, jobs.sh or queue line. Reviewers flag every missing item.
- **BLOCKER** = the run's result would not count.
- **SHOULD-FIX** = the result counts, but less can be learned from it.

## Before any data
1. **Pre-registration (BLOCKER).** A README or prereg file fixes the rule, n, blocks, thresholds and verdict names, and is sealed with its md5 before the run. The job hard-asserts the md5s of the prereg, the scorer and every candidate file before anything loads. A rule change = a new prereg + a new run (never a re-cut).
2. **Controls (BLOCKER for A/Bs).** An A/A arm (a renamed copy, its own load) runs in the same pattern. AB / BA order is balanced, with fresh processes per block. Believe a difference only above the band: decode 1 %, bf16 1 %, attention 2 %, MoE 2 %, prefill 3 %.
3. **Results directory (BLOCKER).** A new dir per run; the job refuses a non-empty one (never `rm -rf` a results dir).

## Box state
4. **Warm-up after a VM restart (BLOCKER).** A throwaway load of the same files, in its own process, before the measured process. A cold first prepare can cross the files' prepare deadlines and silently switch paths (KB infra "First job after a VM restart prepares cold"; window C job 0758).
5. **Per-side `[path]` gate (BLOCKER).** Every side's chosen path is checked against the designed one: fail fast after prepare, and a hard check in the compare / analysis step (INVALID on a wrong path). A recorded but unchecked path does not count.
6. **Clock (BLOCKER for timing).** A P4 100 ms nvidia-smi log per timing job (`dev/research/timing_table/tools/p4_validity.py`: busy-sample SM / memory clocks constant, no slowdown bits). A lock is gated on the read-back value at a supported step, never on the requested number. Never use CLOCK_GROUPS with the 1980 target on this box.

## Measurement
7. **Clean timing = CUDA-graph replays, unprofiled (BLOCKER for timing).** Eager timing misleads at these sizes (organizers' AGENTS.md).
8. **Separate per-kernel nsys pass (SHOULD-FIX; Yannic's standing rule 2026-10-31).** On BOTH arms, interleaved, at least on the shapes the change touches, in its own process apart from the clean timing pass. Its per-kernel table feeds the timing-table builder and the "time moved" ledger. Numerics-only runs may skip it when it isn't cheap; the job header must say so.
9. **Time moved, not removed (SHOULD-FIX).** The read-out says where time went (per kernel or phase, from the nsys pass or stamps), not only the total.
10. **Never time numbers:** ncu durations and PC-sample shares (BLOCKER if used as time).
11. **Determinism.** Our decode stacks are not bit-deterministic (fp32 atomic order). A bit-identity comparator is invalid; compare outcome sets and rates against an A/A (BLOCKER if a gate relies on bit identity).

## Release
12. The queue line prints the md5s first. Its timeout covers the warm-up + the run + the analysis. It ends with one verdict line `<TAG> VERDICT ...`, and the job exits 0 / 3 for verdict / INVALID.
13. Test everything you can locally first:
    - the CPU selftest;
    - the stub GPU test via `dev/gpurun`;
    - the job chain on fabricated sides;
    - `release_batch.sh <spec> --check`.
14. Reviews before release: KernelLab, plus one other vendor for harness changes. Then Yannic's GO with a fresh price.
