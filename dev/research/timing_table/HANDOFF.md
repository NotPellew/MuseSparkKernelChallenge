# HANDOFF: dev/research/timing_table (Sonnet 5.5 builder, 2026-10-30 ~23:00 UTC; CPU only, no box/okc/git)

## State: DONE for the existing data, WAITING for window B inputs
`build_table.py` + readers + 31 unit tests + README + sample outputs (`out/`) exist and pass (python3 and `.venv-judge/bin/python`;
`python3 -W error::ResourceWarning -m unittest discover -s tests`). Re-running `python3 build_table.py --sample --out out/` is
deterministic (diffed twice). Nothing in `h200/spec/ft1|ft2|ft_phase/` was read or touched (they did not exist yet).

## What window B must deliver for the real tables (the readers are written against GUESSED formats; check each)
1. **FT-1/FT-2 P2 nsys node trace** as `nsys stats --report cuda_gpu_trace --format csv` per shape with a flush kernel before each
   replay (the s8d_nsys format). If the flush kernel is named differently set `flush_pattern` in the config's `nsys_trace` spec.
   Needs `--cuda-graph-trace=node`; one CSV per shape (the reader takes one shape per file).
2. **P1 clean timing** either as the c7-style `C7_TIME` line or (better) one JSON in `tt-clean-v1` (README). Without it the
   total row cannot do the "nsys within 3 % of P1" check.
3. **Stamps**: `tt-phases-v1` JSON (README) from the stack9 decode stamp build, A1 attention, c1b STP; or add a reader beside
   `stamps_r3z`. A stamp phase needs `floor_frac` to get a phase floor (MoE: A = 2/3, B = 1/3).
4. **ft_phase** (ncu PC sampling): the `ncu_sass` reader takes the SourceCounters per-instruction CSV; if the builder emits
   per-phase shares directly use `phases_json` with `"method":"ncu_share"` and `"share"`. Shares never get a gain.
5. **SOL stream arm**: replace `BW_CURVE_MB_TBPS` in `tt/floors.py` (and `BW_CURVE_CITE`) with the measured curve; the FLOP side of the
   achievable floor still equals nominal (no measured tensor-rate curve).
6. Candidate configs: copy `configs/sample_stack8d.json`, point `inputs` at the window-B files, one config per candidate
   (5 problems + decode stack10 / v2bw4). bf16 / attention / MoE-problem kernels are single-kernel (role by problem).

## Open points (decisions or checks needed)
- **Sort key**: the numeric table sorts by gain vs the NOMINAL floor (hard limit). Sorting by the achievable floor puts "at the practical
  floor" rows last; both gains are columns. Yannic/KernelLab to pick.
- **Floors of latency-bound kernels are loose** (attention at T1: floor 0.1 µs vs 5 µs measured): "time to gain" is an upper bound on what
  a floor argument allows, not an achievable saving. Boundary/glue kernels and launch gaps have floor 0 (the measured graph-node launch
  floor 0.59/0.66 µs from k-graphfloor is NOT applied).
- **MoE byte floor** uses the touched-expert count implied by the judge's `speed_of_light_ns` (mean-based, hidden task.yml values), not the
  routing of the traced run. Marked per shape ("IMPLIED").
- **Router GEMM** is folded into the pooler kernel when a trace has no kernel with role `router` (ASSUMPTION from the pooler's extra
  `(bool)1,(bool)1` template flags and the missing router kernel at T <= 16; confirm with the FT-1 kernel list / source).
- **Role table** (`tt/roles.py`) is keyed by kernel template ints and names seen so far; prefill's cuBLAS GEMMs only get a group floor.
  New candidates (e.g. stack9/stack10 variants) need rows; the tests fail on an unmapped kernel in the samples.
- **ncu SASS classes** are coarse: the catch-all "dequant / ALU / address math" holds 80 % of the stall samples of the sk2 kernels (stalls are
  charged to the waiting instruction); descriptive only, as required. A finer attribution (SASS range -> loop phase) is the ft_phase builder's job.
- **Stamps**: MoE c1b phases are differences of CTA-median stamp medians (not medians of per-CTA differences), the stamped arm is +2.0 /
  +3.2 µs slower than V1n, and the kernel row is a graph EVENT time (includes the launch ramp); `residual` row shows clean − stamped window.
- Judge-profile samples (v2bw4, stack10) show PROFILER time (PDL waits included): they test readers/roles/floors only; the real tables for
  those candidates need FT-1 P1 + P2. The prefill profile lists only the top kernels ("... N more hidden", noted per shape).
- The time-moved flag is per row (|A − B| > 10 % and > 0.05 µs); it does not say WHICH neighbour received the time (derive from the
  adjacent rows' A/B if needed). Phase rows have no time-moved flag.
- Weights of the judge loads (46/16) are not applied in the agent table; the per-group "Σ gain" is an unweighted sum over shapes.

## Do not
Hand-edit any number in `out/`; add free text to the three agent columns here; use ncu dram bytes as a floor; give a share-only phase a gain.
