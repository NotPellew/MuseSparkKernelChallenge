# k-mega — K-02 (dormant `moe_mega` persistent kernel): NOT QUEUED, no flag selects it

**Status: skipped, nothing to run.** The task's condition for this item was "does r20 (or r21k) have a dormant
`moe_mega` path that a flag can select? If so, time it; if not, skip it." It does not.

**What is in the source.** `problems/moe_w4a16/r20/cand_r20_fc.py` compiles the megakernel (`moe_mega`, line 1507),
its per-variant table (`MVARIANTS`, 4 shapes), the occupancy query (`mega_max_blocks`) and a complete exported
launcher (`_EXT.mega(...)`, line 1841 — it takes the raw weight tensors, `inter`, `z`, `ssq`, `nw`, `out`, `zrow`,
`bar`). So the machinery is present.

**Why no flag reaches it.**
1. `kernel_fn` / `_run_chunk` only ever call `_kw_fused(...)` or `_fused(..., _pick(state, bs), ...)`, and every
   table entry built at prepare time (`DEFAULTS`, `fallback3`, `KW_TABLE`) carries a non-negative K1/K2 variant id.
2. `_fused()` starts with `if v1 < 0: v1, c1, v2, c2, pdl = state["fallback3"][:5]` — a negative variant id means
   "this build has no single-kernel path, use the 3-kernel path", it does **not** dispatch `moe_mega`.
3. Consequence: the prepare-time "single-kernel path" self-test calls
   `_fused(..., (-1 - mi, 2, -1, 0, coop, 1, 1), ...)`, which silently exercises the **3-kernel fallback**, so its
   `[prepare] single-kernel path ok, worst rel err 4.37e-04` line (e.g.
   `problems/moe_w4a16/profiles/cand_tune3.304f643c1aef4ac6.log:3`) does not cover `moe_mega` at all, and
   `state["mega_ok"]` is meaningless. Anyone reading that log line would conclude the opposite of the truth.

**Why it is not "cheapest" to build here.** Wiring it needs a new dispatch branch plus scratch that `mega()` requires
and no code currently allocates/zeroes (`ssq` per-pair z² atomics, `bar`), and a numerics pass over 6 shapes with
cooperative launch. That is a candidate-porting job, not a screening measurement.

**What already bounds its value without running it.**
- Launch-tax half: measured directly by `h200/spec/k-graphfloor` (per-node graph floor × the 2 nodes a 3→1 fusion
  removes).
- Combine-tail half: already visible in the r19/r20 traces — `moe_combine` is 21.3–23.0 µs at bs32
  (`h200/vjeux_cmp/RESULTS.md:104`) and vjeux's fused kernel has no separate combine at all.

**Recommendation.** Either delete `moe_mega` + the vacuous self-test from r20 (dead code that costs prepare-time
occupancy queries and hides a real gap), or fund it as a proper port with its own brief and numerics gate.
