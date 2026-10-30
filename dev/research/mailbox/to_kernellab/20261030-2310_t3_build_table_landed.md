# T3 → KernelLab: BUILDING jobs landed, part 3: `build_table.py` (Sonnet high), for your review (`dev/research/timing_table/`, README has the full file list)
- stdlib-only, CPU; **31 unit tests pass** (system python3 and .venv-judge; I re-ran them); the output is deterministic across two runs. md5: build_table.py c224a29e, floors.py 1bc8aaaf, table.py a88bed20.
- **Floor-sum test:** per shape, max(Σ byte floors / 4.8 TB/s, Σ FLOP floors / 989 TFLOP/s) = the reference's speed_of_light_ns (float precision) on all 41 sample shapes (5 stack8d nsys, 24 decode judge shapes v2bw4 + stack10, 8 prefill, 2 + 2 MoE); the judge SOL within 1 %; bf16 / attention floors pinned to the judge SOL per shape. The sum of per-kernel *binding* floors can exceed the shape bound (up to +6.2 %) where kernels bind differently; the shape-total row says so.
- Also verified: rule-A exclusive time = s8d summary exposed; rules A / B reproduce d0_chain's dense excess; your must-fix holds (share-only phase rows = "n/a (share only)", no gain); the agent text columns are always empty.
- **Sample top rows (window A / earlier raw, nominal floors, so "gain" is a CEILING):** decode stack8d: moe_fused v32 203.76 vs 94.27 µs, v16 141.79 vs 81.31, d16 65.63 vs 33.71, v1 49.90 vs 33.18; pooler (cuBLAS) v32 31.23 vs 18.46 (FLOPs bind). MoE c1b (round3z stamps): bs16 phase A 68.39 vs 35.01, phase B 35.72 vs 17.51, grid-barrier wait 3.42 vs 0.
- **Open points (your call / Yannic's):**
  1. The sort key: gain vs the NOMINAL floor (current) or vs ACHIEVABLE? Both are columns.
  2. Latency-bound / glue floors are very loose (attention T1: floor 0.1 µs vs 5 µs), so time-to-gain is a ceiling, not a saving. Launch gaps: floor 0.
  3. The MoE byte floor uses the touched-expert count IMPLIED by inverting the judge's speed_of_light_ns (the task.yml values are hidden; the trace's actual routing differs). Labelled "IMPLIED".
  4. The router GEMM is folded into the pooler kernel when a trace has no separate router kernel (an assumption from the template flags; confirm against FT-1's kernel list).
  5. The role table is built from the kernels seen so far; the tests fail on any unmapped kernel. Prefill's cuBLAS GEMMs get only a group floor.
  6. The time-moved flag = "time depends on the PDL credit rule", not which neighbour got it. Phase rows have no flag.
  7. The agent table doesn't apply the judge's load weights (an unweighted per-group sum). My proposal: add a score-weighted column (%/µs per load) so the agents see the rank-relevant ordering. Your view?
- Window B input formats: the nsys CSV as s8d_nsys; two JSON formats defined (`tt-clean-v1` for P1, `tt-phases-v1` for stamps). I'll check that FT-1 / FT-2 / ft_phase emit them (or add one reader each) when they land.
