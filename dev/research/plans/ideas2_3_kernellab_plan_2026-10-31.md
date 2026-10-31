# KernelLab plan: ideas 2 and 3 (sealed, 2026-10-31 ~08:35 CET)

Written independently, before reading any T3 plan. Source: dev/research/shape_knowledge_chain_2026-10-31.md (sections 3.2, 4, 5). Yannic's GO: pt274u, 08:29 CET. Idea 1 is dropped.
Scope: local 5070 Ti via dev/gpurun only (one job at a time). No box time, no okc check or submit.

## Idea 2: the router publishes the MoE schedule

**Claim to falsify:** the per-CTA routing prologue (`route()`, stack10 `cand_stack10.py:5883`, "every CTA, identical result") costs a measurable amount of MoE latency at T 8–256. Moving it into the router/top-k epilogue (`_route` / `_route_split`, `:14069` / `:14120`) saves it. Expected gain: at most ~1 µs per shape, possibly ~0.

### Step 0: falsifier first, with no new kernel (matched-routing harness, `problems/decode_layer/moegap/matched_lab.py`)
For T ∈ {1, 8, 16, 32, 128, 256} (the scored ones, plus 64 as a nearby shape), using identical inputs and routing, four arms:
- **A0:** current MoE (route() runs in every CTA).
- **A1 (work removed):** the MoE build with route() replaced by loads of a precomputed counts/offsets/token list. The list is built outside the timed region by the existing Triton `_moe_align` (`:14162`) and checked bit-equal to route()'s smem result. This is an upper bound on the gain.
- **A2 (work moved):** like A1, but `_moe_align` (or a fused epilogue stand-in) runs inside the timed graph before the MoE. This is what we'd actually ship.
- **A3 (work added back):** A1 plus a dummy route() whose result is discarded. It must recover A0's time. If it doesn't, the A0−A1 gap isn't the prologue.

Measure the MoE kernel time (CUDA events over graph replays, 5 blocks × interleaved, median of paired ratios) and the layer time. Also record the start of the MoE's first weight load (globaltimer stamps, separate profiler pass) to see whether the PDL release really moves earlier.

**Stop rule:** if the A0−A1 gap is < 0.3 µs at every T, or A2 ≥ A0, idea 2 is closed (log it, no implementation).
**Wait-time accounting:** report where A2's time went. Router kernel growth, a new launch, and the MoE start delay are each a separate row. A saving that only moves into the router or a PDL wait counts as 0.

### Step 1 (only if step 0 passes): fused epilogue
- The router/top-k kernel's last CTA (or a cluster-wide reduction) writes `cnt[32]`, `off[33]`, `tok_list[T·8]`, `rpos[T·8]` and `nact` into a fixed-size device buffer allocated at capture. There's no host read and no data-dependent allocation.
- The MoE kernels read these instead of calling route(). The deterministic order stays identical to the current scan, so outputs must stay bit-identical to stack10 for the same routing.
- Decode: stack10 → new stack11 file via a generator (`make_stack11.py`, md5-pinned edits). Prefill: `problems/prefill_layer/r10/cand_r10_f5.py` → a new file. Only if the prefill MoE also rebuilds routing per CTA; check that first, since its cold-expert compaction may already be a separate step.
- **Gates:**
  - bit-identical vs the base at fixed routing, and the reference check
  - preflight (race/war 0, capture OK)
  - prepare time within budget (the cold-deadline fallback risk from window C)
  - local paired A/B at all scored T plus nearby T (24, 64, 96, 192)
- **Serving:** the same fused epilogue replaces SGLang's separate moe_align_block_size after top-k. Note it for the upstream write-up, but don't do serving work now.

### Files touched
- New: `problems/decode_layer/moegap/align_lab.py` (arms A0–A3) and its results dir
- New: `problems/decode_layer/stack/stack11/` (generator + candidate)
- New: a prefill candidate file
- Existing files: none edited.

### Risks
- The gain is ≤ 1 µs and inside noise on local, and the 5070 Ti (SM120, different SM count) may not transfer to the H200. A local pass is necessary, not sufficient; confirmation needs box time via T3/Yannic later.
- An extra global write+read round trip may cost more than the redundant smem scan, which is cheap at T ≤ 32 (E ≤ 256).
- The last-CTA reduction in the router adds a grid-wide dependency and could delay the PDL trigger. The A2 arm catches this.
- Determinism: the token order must match exactly, or the bit-identity gate fails.

### Legality
- In-graph, per input, no host reads, and the buffers are fixed-size at capture. Correct for any routing. It's the same work as SGLang's align step, just merged.
- Not workload gaming: no dependence on the routing distribution.

## Idea 3: lookup-table entries for all 20 serving buckets

Buckets: bs ∈ {1..8, 10, 12, …, 32}, i.e. T = 8·bs ∈ {8..64 step 8, 80, 96, …, 256}. Tables: stack10 `TUNED_T = (1, 2, 4, 8, 16, 32, 64, 128, 256)` and `_bucket()` (`:13541-13550`), the MoE per-bs DEFAULTS / KW_TABLE, bfp routes keyed by (layer, m), and the attention `_TABLE` / `_plan7` split plans.

### Steps
1. **Inventory (desk):** for each table, list which of the 20 T values hit an exact entry and which fall to a rounded-up bucket. Estimate the padding waste (e.g. T=136 rounds to 256).
2. **Baseline sweep (local):** time the current candidates at all 20 T (plus the 6 scored) using synthetic routing from the published generator law (Student-t popularity, busiest-GPU property) with several fresh seeds per T. Never use the hidden task.yml targets.
3. **Per-T search:** a small grid over existing knobs only (tiles, splits, CTAs per expert, PDL on/off). No new kernels.
4. **Smooth fit:** pick entries as a monotone/piecewise function of T.

### Smoothness and robustness criteria (all must hold)
- **R1 Monotone:** chosen tile/split counts are non-decreasing in T (or change at most at 2 breakpoints per knob).
- **R2 Neighbour check:** each entry, applied at T−8 and T+8, is within 3% of that neighbour's own best (no cliffs). The time curve over T has no jump > 5% between adjacent buckets that the work increase doesn't explain.
- **R3 Seed robustness:** the chosen entry is within 2% of best on ≥ 4 of 5 fresh routing seeds, judged by its median over seeds, not its best seed. It is chosen on seeds 1–3 and validated on held-out seeds 4–5.
- **R4 Distribution robustness:** within 3% of best also under uniform routing and a more skewed routing (popularity × 2).
- **R5 No regression on scored T:** at the 6 scored T, the new table is paired-A/B non-inferior to the current one (≤ +0.3%). If a scored-T entry changes, it must be because the smooth fit says so, and that gets reported.
- **R6 Fallback:** any T outside the 20 (e.g. eager T=1..7 prefill tails, T > 256) gets the nearest-bucket entry, with no error.

### Files touched
- New: `dev/tools/bucket_sweep.py`, `dev/research/idea3_buckets_2026-10-31/` (raw CSVs, chosen tables, R1–R6 report)
- New candidate files (stack11 or a table-only variant). No existing candidate is edited.

### Risks
- The 5070 Ti optimum may differ from the H200's; local tuning is a shape prior only, and H200 confirmation costs box time.
- Sweep cost: 20 T × knobs × seeds on one shared GPU queue. Cap it at the existing knobs.
- The graph count goes up (more captures means more prepare/capture time, so watch the cold-deadline fallback).

### Legality / spirit
- **Within spirit:** per-bucket specialization on shape-only keys that real SGLang serving uses (`cuda_graph_hook.py:641-656`). It protects the AGENTS.md:34 nearby-shape review.
- **Out of bounds:** fitting to the hidden router_load / router_distinct, to judge seeds, or to specific inputs; any entry chosen because it wins only on the scored routing; any per-T "trick" that would lose on nearby T. R2–R4 enforce this.

## Order
Idea 2 step 0 (falsifier) → idea 3 steps 1–2 (inventory + baseline, can run in GPU queue gaps) → idea 2 step 1 only if step 0 passes → idea 3 steps 3–4.
