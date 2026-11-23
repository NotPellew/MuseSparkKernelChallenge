1. MEASURED Inputs: whole prepare 263.506 s (actual 0877, natural untraced single-slot candidate) and 145.540 s (actual 0878, dual) are the only measured binding inputs; whole A/B graph us UNKNOWN; whole A/A variation UNKNOWN; M128/M256 168 regs/no spills come from the inherited generated recipe, not driver SASS; clean op/wait/floor UNKNOWN.
2. Binding Bottleneck: UNKNOWN (this packet measures gross whole-BOARD policy time; any physical cause stays UNKNOWN until its own falsifier).
3. Causal Prediction: CLAIMED only: replacing just the two pooler full-interface paths (m128, m256) by the unchanged dual I4 consume+finish route moves their time; the other 28 shapes keep the BOARD route (natural prepared-policy bundles are reported, never forced equal).
4. marginal_k Transition-Shape & Dispatch Check: touched = pooler M=128/256 slots; M=1/8/16/32 and the other layers untouched; 127/129/255/257 + FP32 router fall back (guards in the matrix); c=16->32 and 700 W droop boundaries UNMEASURED (clocks fixed 1830/3201 and P4-gated).
5. Legality & Portability Check: fresh-X staging copy on the current stream is INSIDE the captured call; BF16 boundaries and the FP32 tiny router unchanged; same-state replay overlap forbidden (single stream); SGLang TP8/EP8/60-layer portability NOT established here.
6. Local preflight.py Receipt: inherited exact native preflight, no recompile: retained actual-0875 SO 4a9fc41212cb119c9f5aa0374020f200138b323b0fb173cc0fb14b3a96db1640; 168 regs/0 spill from the local recipe; SETMAXREG/inflight_at_arrive not re-run; static facts are not dynamic traffic, timing or race proof.

# Whole-current-BOARD dual-pooler controlled timing packet v1 — source authored (2026-11-02 05:27Z)

Status: **UNREVIEWED SOURCE ONLY, READY = false, every H200 line UNRUN.** Sonnet 5.5 (effort high) implementation sub-agent; no child,
reviewer, GPU, compiler, torch/numpy, H200/SSH/VM/queue/okc/Git/GrokBot or operator contact. Independent exact review and owner final are pending.

Packet: `dev/research/problem_owners_2026-10-31/bf16/whole_board_i4_dual_timing_v1/` — payload manifest sha256 `0b21567cccf4a94c7316fdc45c99cc0ff2d44033a252ba88418ae3f3b8090246`
(md5 `e8d964457e1812d587173ac44d3b83ea`), 13 payloads, 22 critical pins + 3 provenance-only snapshots (AGENTS.md, COMMON.md, RUN_TEMPLATE.md).
Question: unchanged dual candidate `cand_i4_pooler_m128_m256.py` (sha `84736934239a776cd70fa19ee79ab197fa7abc35ea3c3892a73dbae33087af2e`) vs the exact baseline
`dev/r13_hybrid/cand_r13_hybrid_frozen.py` (sha `bdeaa73951442ac6a8f69d8ff6821bb740664e5b6d8163b59131d1f5f24f438d`, md5 `ff4ddc0f19ab57cd4e536f549a01ca25`), 30 scored shapes, six weight-62 loads, gross graph intervals,
zero overhead subtraction, A/B/AA with AA = renamed byte-identical baseline in a fresh process. Not a new candidate/kernel; nothing installed in BOARD.

## Design (why it looks like this)
* One fresh process per (block, arm): 18 clean (six balanced orders) + 4 nsys (A,B,B,A) = 22 default 300 s prepares. Each process: untraced
  single default prepare (hooks None at seven points), original generator/checker, 9 official + 8 guard cells, 30 shapes x 4 checks, 30 graphs of
  the full production `kernel_fn`, 512 gross replays/shape with a 1 GiB flush before the start event (clean) or 128 marker-delimited fixed-X replays (nsys).
* B answers only its exact I4 `load_inline` with the private hash/map-checked retained actual-0875 SO (`4a9fc41212cb119c9f5aa0374020f200138b323b0fb173cc0fb14b3a96db1640`); zero new I4 builds; origin joins lifted unchanged from contact v3.
* Natural prepared-policy bundles (table/prec_alt/lt_inc/hybrid) are recorded per process and compared per block; differences are labels, never forced equal.
* Verdict: AA CI in [1/1.01, 1.01] else INCONCLUSIVE_AA_BAND; A/B CI low > 1.01 gain, high < 1/1.01 regression, else INCONCLUSIVE_AB; profile-join failure -> INCONCLUSIVE_PROFILE_JOIN; any other gate -> INVALID.

## Honest caps (22 prepares do not fit one 7200 s row)
Worker = setup 90 + prepare 300 + post 30 + correctness/graphs 240 + timing 90 + final 30 + 60 margin = **840 s**; clean job 920 s, profile job 1100 s.

| stage | kind | jobs | host-inclusive ceiling | fresh OUT |
|---|---|---|---|---|
| T0 | clean | 6 | 5580 s | `h200/results/bf16_whole_board_i4_dual_timing_v1_0b21567cccf4a94c_T0` |
| T1 | clean | 6 | 5580 s | `h200/results/bf16_whole_board_i4_dual_timing_v1_0b21567cccf4a94c_T1` |
| T2 | clean | 6 | 5580 s | `h200/results/bf16_whole_board_i4_dual_timing_v1_0b21567cccf4a94c_T2` |
| T3 | profile | 4 | 4460 s | `h200/results/bf16_whole_board_i4_dual_timing_v1_0b21567cccf4a94c_T3` |
| T4 | analysis | 0 | 300 s | `h200/results/bf16_whole_board_i4_dual_timing_v1_0b21567cccf4a94c_T4` |

Worst case 21500 s (6.0 h); typical about 22 x (prepare + ~150 s). The measured 263.506 s prepare leaves 36.5 s under the unchanged 300 s: a >300 s draw is INVALID, no rescue.
Source-only ROOT requirement: admit rows T0..T4 in order as ONE experiment via the existing per-row mechanism (each stage refuses to run unless all earlier stages completed; claims never reset). No scheduler/controller built.

## Commands
* Local checks (stdlib, actual dev/gpurun 1G, NOLOCK, stale-cleanup opt-out, private disk, MAX_JOBS=1, bytecode off): `dev/research/problem_owners_2026-10-31/bf16/whole_board_i4_dual_timing_v1/run_stdlib.sh dev/research/problem_owners_2026-10-31/bf16/whole_board_i4_dual_timing_v1/test_source.py` — 15 test functions in 5 families, all pass (fabricated fixtures are schema fixtures, not evidence).
* Inspect: `dev/research/problem_owners_2026-10-31/bf16/whole_board_i4_dual_timing_v1/run_stdlib.sh dev/research/problem_owners_2026-10-31/bf16/whole_board_i4_dual_timing_v1/entry.py --manifest-sha 0b21567cccf4a94c7316fdc45c99cc0ff2d44033a252ba88418ae3f3b8090246 --inspect`.
* ROOT rows: `dev/research/problem_owners_2026-10-31/bf16/whole_board_i4_dual_timing_v1/ROOT_COMMAND_T0.sh` ... `ROOT_COMMAND_T4.sh` (staged literally via `STAGING_FILES.json`).

## Open / not covered
explicit enable_i4=False and capacity-rejected full prepares; 2000-replay async stress; judge-fresh I4 JIT time; SGLang serving portability; physical bottleneck; no warm-up process (a cold first prepare crossing a deadline would make that process INVALID; RUN_TEMPLATE item 4 vs the no-warm-cache-rescue instruction is an owner/ROOT decision).
Decision metric: untouched-28 control geomean and per-block untouched bundle equality decide whether a proven gain is attributable to the two pooler paths; verdict GAIN + all bundles equal -> edit X (portability review); otherwise edit Y (stop whole-BOARD slots on the dual pooler alone; successor needs a new prereg).
