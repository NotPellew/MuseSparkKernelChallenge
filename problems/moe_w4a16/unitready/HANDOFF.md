# MoE push idea 2: unitready (phase-A → B readiness). HANDOFF

Owner: Opus #1, from 2026-10-29 02:44 UTC. Lab files only (never the submitted rebase files). No `okc check` without the
orchestrator's go. Git read-only. Design and evidence: DESIGN.md.

## Files

- `make_ur.py tg | base_dbg`: generator from `rebase/cand_vj_hard5.py` (md5 b5569bc7, asserted).
- `cand_ur_tg.py`: the candidate (two-group phase order in the WS builds; WGS / fallback untouched).
- `cand_ur_basedbg.py`: hard5 + the OKC_DEBUG-only B-wait stamps (phase runs only; release builds compile none of it).
- `local_check.py`: correctness of the WS builds against the reference and against hard5's outputs.
  - On this PC's sm_120 (1-slot ring, short ext names).
  - `--h200` = the box smoke, which also covers the WGS shapes.
- `phase_ur.py`: H200 OKC_DEBUG phase stamps, hard5 vs candidate, bs 1 / 8 / 16 / 32.
- `warm_ur.py <cand> [debug]`: serial warm build of the 4 modules.
- `jobs.sh smoke|phase|ab|gate [cand]`: box jobs (ab = vj_ab 6 blocks + A/A vs hard5, then abstat v2.1).

## Log

- 03:10 UTC 10-29: design done (DESIGN.md).
  - Literal per-unit publication can't pay in the skinny builds: every phase-B unit needs its job's whole K, and A ranges are contiguous.
  - WGS readiness has a measured ceiling of 0.1–1.8 % (decode 0415 re-analysis).
  - TG implemented. Preflight PASS vs hard5: war 9 / 9 / 10 → 2 / 2 / 2, all producer expect_tx sites; regs 142 / 142 / 146, 0 spills; WGS / fallback identical.
- 03:35 UTC: **local correctness, MEASURED on this PC's RTX 5070 Ti (sm_120)**, `results/local_check_sm120.log`.
  - Setup: 1-slot ring, FAST1 1, short ext names (CPython cuts the PyInit_ lookup name at 200 chars; the local defines made MID's 204).
  - All 30 cases are reference-OK for hard5 and TG:
    - bs 1–16, normal at 2 seeds, skewed bs 4 / 8 / 16;
    - J = 1, J = 3, two experts;
    - one expert with 16 tokens (MID split into 2 jobs of the same expert);
    - 9-token expert, all-8-local.
  - TG vs hard5 max abs diff 0 … 2e-3 (the float-atomic order of the per-token sum of squares; 0 at bs1).
  - Indicative sm_120 graph timing, NOT H200: cand/base 1.008 / 1.011 / 1.000 at bs 1 / 8 / 16.
    That is with no ring prefetch, so the bubble mechanism is absent there.
- 03:40 UTC: box jobs appended to h200/next_window/queue.txt (box price-blocked):
  - opus-ur-warm (cpu): fallback if localwarm can't push;
  - opus-ur-smoke (s);
  - opus-ur-phase (x);
  - opus-ur-ab (x, 6 blocks + A/A vs hard5, abstat v2.1).
  - Gate (`jobs.sh gate`) only after a REAL WIN.
- 03:55 UTC: localwarm in the judge image built all 12 modules (TG release ×4, TG debug ×4, basedbg debug ×4; `UR_WARM_OK`).
  The box is not RUNNING, so they are cached locally in ~/okc_torch_ext. Re-run the same three localwarm calls once it runs, to push them:
  `bash dev/tools/localwarm.sh problems/moe_w4a16/unitready/warm_ur.py problems/moe_w4a16/unitready/cand_ur_tg.py [debug]`, and `cand_ur_basedbg.py debug`.
- 04:17 UTC box batch 1 (MEASURED):
  - 0517 smoke: OK at bs 1–16, custom, and WGS (bit-identical).
  - 0518 phase (debug):
    - bs1: B-end −1.3…−3.1 µs, stall0 3.8 → 1.8.
    - bs8: −1.3 µs.
    - bs16: +3 µs, with phase A +2 µs later.
  - 0519 A/B (6 blocks + A/A, abstat v2.1): aggregate NOISE 1.0011.
    - bs1 0.9672 REAL WIN;
    - bs8 1.0176 and bs16 1.0216 REAL LOSS;
    - WGS NOISE.
- 04:25 UTC: **push c1** = hard5 + TG gated to TINY (OKC_UR) + MID_MAX_M 15 (MP1's bs16 → WGS piece). `make_c1.py` (md5 9f4dba46) → `cand_push_c1.py` md5 91fa031c.
  - `make_ur.py tg` now has a gated mode: every CUDA hunk becomes `#if OKC_UR` / TG / `#else` / hard5 / `#endif`, with a whole-line + `#if`-balance assert. Ungated output unchanged (e585a210).
  - Preflight PASS: TINY SASS = TG's TINY; TINY2 / MID / WGS / fallback SASS = hard5's; 0 spills; war ≤ hard5. localwarm OK.
  - Queued in next_window: opus-c1-warm / smoke / ab.
