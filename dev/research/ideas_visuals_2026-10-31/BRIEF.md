# Brief: what can you come up with? Ideas from the decode-layer visualizations (2026-10-31 ~09:45 CET)

Yannic (project owner): "Using those visualisations as a base have Astra, Fable, Opus, Kimi, Sol and Sonnet see what they can come up with. Everything is allowed."
Six agents on six models get this same brief and work **independently**. Do not open the other agents' files in this folder, or `dev/research/strategy_2026-10-31/astra.md` / `kimi.md`. Everything else in the repo is open.

## Goal
Make our decode layer substantially faster.
- **Situation (MEASURED):** our board file is now stack10 (`problems/decode_layer/stack/stack10/cand_stack10.py`, md5 1c7a451e) at **2.1347x** vs SGLang, decode rank 231 of ~1090.
- **Targets:** rank 50 = 2.2464x (**+5.2 %**); rank 1 = 2.4178x (+13 %).
- **Deadline:** 2026-11-04 23:59 PT (~4.5 days). The serving track follows (Nov 5-19, real SGLang serving).

## "Everything is allowed" means
- **No limit on the idea space:** radical re-architecture, megakernels / persistent kernels, new fusion boundaries, different parallelization, scheduling / PDL / graph tricks, numerics changes the rules permit, prepare()-time work, compile flags, other libraries or public code (MIT / Apache / BSD only, attributed), anything new.
- **Re-proposing ideas the KB marks do-not-retry is fine,** but say what is different now.
- **The one hard line is the challenge's own rules** (root `TASK.md` "Rules", `problems/decode_layer/TASK.md` Rules and "checked" sections, `AGENTS.md`: no gaming the harness, no caching across calls, no lower precision than allowed, no sparse attention, no work outside the timed call). An idea that breaks them may be listed, but must be flagged "RULE-BREAK: <which>". It will not be pursued.

## Your base: the visualizations (start here)
- `dev/research/visuals/`: `index.html`, `timeline.html` (lane diagram per decode step, stack10 vs v2bw4 on a shared time axis), `kernels.html` (all 204 kernel rows: exec, wait before / after, floor + bound type, exec/floor), `lifecycle.html` (harness → prepare() → capture → timed replays), and `inline.html` (compact: d1s / d32s / v16s).
- A screenshot is at `dev/research/visuals/screens/inline_dark.png`.
- The data behind them: `dev/research/visuals/data/model.json`, `trace_cand.json` / `trace_board.json`, `floors_*.json`. The README lists the sources and md5s.
- **What they show (verify it yourself):**
  - every replay runs on ONE CUDA stream;
  - at T <= 32 the kernel chain has 0 µs idle (PDL overlaps);
  - at T = 128 / 256 every kernel follows a 0.22-0.72 µs idle gap, because `PDL_MAX_T = 32`;
  - the glue kernel `_boundary2` costs ~4-6 µs per shape against a ~0.02 µs latency floor;
  - attention at T=1 is ~5 µs against a 0.11 µs floor;
  - the MoE experts kernel dominates at T >= 32 (e.g. 90.66 µs at d32s, 144 µs at v16s);
  - the host is never the bottleneck (enqueue lead >= 77 µs).

## Other data and context
- **Timing tables:** `dev/research/windowB_results_2026-10-31/final/decode_stack10_*.csv` (floors, excess, binding modes; rules in `dev/research/timing_table/README.md`).
- **Raw per-kernel / phase data:** `h200/results/ft1/decode/ft1_decode.csv` and `h200/results/ft1/phase_split/decode/`.
- **Window-B nsys sqlite** (query by SQL, never load the 870 MB `gm.sqlite`): `h200/results/ft1/decode/p2/`.
- **KB, what was tried and why it failed:** `dev/kb/decode_layer.md`, `dev/kb/moe*.md`, `dev/kb/attention*.md`, `dev/kb/bf16*.md`, `dev/kb/infra.md`.
- **Blind-pass ranking** (untested hypotheses only): `dev/research/windowB_results_2026-10-31/blind/merged/causal_test_list_decode_stack10.md`.
- **Public reference code:** vjeux's Apache-2.0 repo at `/home/yannic/okc_ext/okc-2026/`. Our files are rebased on it.
- **Score math:**
  - the geomean over 6 loads; a load = 46 x sliding-shape time + 16 x full-shape time (`problems/decode_layer/TASK.md:36-54`);
  - %/µs per T: T1 0.232, T8 0.154, T16 0.109, T32 0.085, T128 0.061, T256 0.045 (from `dev/research/plans/ideas2_3_T3_subA_opus_2026-10-31.md` §8; check it);
  - 1 µs on all 12 shapes = +0.686 %.

## What to deliver
`dev/research/ideas_visuals_2026-10-31/<your name>.md`, with `<your name>` one of astra / fable / opus / kimi / sol / sonnet. Tables over prose; about 300 lines at most. Contents:
1. **Your ranked ideas (up to 10).** For each:
   - the mechanism;
   - exactly which µs in the visuals it attacks (cite `model.json` values or csv rows);
   - expected gain, CLAIMED, with the math in decode-score %;
   - the physics / roofline argument;
   - why earlier attempts in the KB don't kill it;
   - the cheapest falsifier: local or H200, with minutes;
   - effort in days and the risk;
   - legality.
2. **"Wild ideas":** bold, unproven directions worth a falsifier, even at low probability.
3. **What you would stop doing.**
4. **One paragraph:** the single bet you would make if you had to pick one.

Label every number MEASURED (file / row) or CLAIMED (basis).

## Constraints
- No H200 / box, no `okc`, no git writes.
- Local experiments are allowed but optional:
  - the local GPU is an RTX 5070 Ti, sm_120, so our sm_90a kernels (wgmma / TMA / FA3) cannot run on it;
  - use it ONLY via `dev/gpurun` (one job at a time; it is shared with five other agents, so keep jobs short);
  - compile-only checks with the judge nvcc 13.0 via `dev/tools/preflight.py` must run under `OKC_NOLOCK=1 dev/gpurun ... --jobs 1` (8 GB RAM cap).
- Web research is allowed.
- Do not edit any existing repo file. Write only your output file and an optional scratch folder `dev/research/ideas_visuals_2026-10-31/<your name>_scratch/`.
- Report back only when done, or if you are blocked. Final message: the path, its md5, and your top-3 ideas in one line each.
