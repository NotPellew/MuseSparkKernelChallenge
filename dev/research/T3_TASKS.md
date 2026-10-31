# T3 task ledger (open delegates, KernelLab requests, box jobs)

T3 keeps this file current: add a row when it starts a delegate or a box job, and mark it when the result has been read.
Every delegate writes its result to the deliverable path below, so a result survives even if its wake-up is lost.

## Recovery after a context handoff or a provider switch (do this first)
1. `t3_thread_configure` (no arguments) shows this thread's provider. It must be one that is not rate-limited.
   Until Nov 2 08:00 CET use `claude-cybrex1` / `claude-opus-5-5`; the first account (`claudeAgent`) is at its weekly limit.
2. `t3_queue list`: queued runs keep the provider they were requested on. A stale run on a rate-limited provider flips the
   whole thread back to it when it starts (10-31 10:48 CET: run 1306 did this; Yannic's "Continue" then failed).
   Read such a run's text (`t3_queue read`), note what it says, then `t3_queue cancel` it.
3. For every open row below: check its deliverable file; if it is missing, call `task_status` with the full task ID.
4. Read every file in `dev/research/mailbox/to_t3/`.
5. **If runs failed on a usage limit, restart them one after another, not in a burst (Yannic 10-31).** Start the next only
   after the previous one finished, preferably on a provider that is not limited. Priority order for today's set:
   (1) the T3 plan (`9a687e10`), (2) the Idea 2 builder (`54934d48`), (3) the Opus finish (`cce6f69c`),
   (4) the Sonnet finish (`3586dc67`), (5) the Fable ideation (`bc127322`, the heaviest run).

Provider notes:
- DeepSeek via Cursor hit its $1 monthly cap (resets Nov 1 UTC); use OpenCode Go (`opencode` / `opencode-go/deepseek-v4.1-flash`, variant max).
- About 1 in 3 Claude runs (the lower-stakes ones) go to `opencode` / `anthropic/claude-sonnet-5-5` or `anthropic/claude-opus-5-5`
  (free API credits, limited; Yannic 10-31). The rest: `claude-cybrex1` until the first account resets.

## Open delegates
Task ID prefix: `node:delegated-task:command%3Amcp%3A0f290333-964f-4a37-912f-7a8201fb49f9%3Adelegate-task%3A`

| started (CET) | task ID suffix | model | job | deliverable |
|---|---|---|---|---|
| 10-31 10:40 | `9a687e10-ba8a-4a79-8213-6c729e903b60` | Fable 5.1 xhigh (claude-cybrex1) | sealed T3 plan from the six-agent ideation (blind vs KernelLab's) | `dev/research/ideas_visuals_2026-10-31/PLAN_T3_fable.md` + md5 |
| 10-31 10:49 | `711c7442-f786-49ad-a1f5-380136210696` | Sol 6.1 xhigh (codex) | wire sol_gate v2.1.1 into the box result path | `h200/sol_check.py` (proposed) + report in its reply |
| 10-31 10:58 | `c2a7bdb7-9637-4e94-a891-82366d12bd80` | DeepSeek V4.1 Flash max (opencode) | blind check of B2 / B3 on stack10 | `dev/research/b2b3_blind_check_deepseek_2026-10-31.md` |

Restarts of the runs killed by the first account's usage limit (Yannic 10-31 ~11:05: restart them properly). These have a
different prefix: `node:delegated-task:command%3Amcp%3Aaca10f8e-33bd-43fb-90d6-c87da193157f%3Adelegate-task%3A`

| started (CET) | task ID suffix | model | job (restart of) | deliverable |
|---|---|---|---|---|
| 10-31 11:00 | `54934d48-cdaf-4302-ab41-9ba7f3067d90` | Opus 5.5 high (claude-cybrex1) | Idea 2 local RTAB arms: K4 comparator, bitwise run, README, H1 job (`46140daa`) | `problems/decode_layer/rtab/README.md` + logs |
| 10-31 11:00 | `bc127322-fb20-4561-8246-87d165a63ce1` | Fable 5.1 ultrathink (claude-cybrex1) | ideation from visuals, blind (`0a9e51a3`) | `dev/research/ideas_visuals_2026-10-31/fable.md` |
| 10-31 11:00 | `cce6f69c-7959-46e5-840c-d575787b5695` | Opus 5.5 max (opencode anthropic) | finish Opus ideation: §4 microbench + portability (`3955092b`) | `dev/research/ideas_visuals_2026-10-31/opus_v2.md` |
| 10-31 11:00 | `3586dc67-e395-42bd-a42c-72e9a23b987d` | Sonnet 5.5 max (opencode anthropic) | finish Sonnet ideation: completeness + portability (`9454583d`) | `dev/research/ideas_visuals_2026-10-31/sonnet_v2.md` |

## Done or failed (results read by T3)
| task ID suffix | model | result |
|---|---|---|
| `31ae7fe3-9a75-43d2-9c85-f0a4cbeb5cb2` | Sol 6.1 | J1/J2 review `dev/research/portable_jobs_2026-10-31/review_sol.md` (3b2db551): NEEDS FIX, 6 blockers |
| `27d84bd9-1cd5-4c29-9b40-a503b7b9c0eb` | Sonnet 5.5 | visuals cite D-RF-PDLX; `build_inline.py --check` ok |
| `950cf2b1-3742-44d6-9492-c48acde4c86f` | DeepSeek (Cursor) | FAILED: Cursor monthly cap; relaunched as `c2a7bdb7` |
| first-account tasks `46140daa`, `3955092b`, `0a9e51a3`, `9454583d` | Opus/Opus/Fable/Sonnet | FAILED on the first account's rate limit (Idea 2 builder, Opus / Fable / Sonnet ideation); restarted 11:00 as `54934d48`, `cce6f69c`, `bc127322`, `3586dc67` |

## KernelLab requests (mailbox `to_kernellab/20261031-1041_reviews_rnx2_requests.md`; ack 1045)
- rnx2 = rnx + B1 + S1 + B2; rnx2w = rnx2 with the MoE on the WGS layout only (prices B3).
- alygg77 box job fixed per its review (2c3328a3), then re-review.
- J1/J2 fixed per review 3b2db551; J2 parametrised (candidate path + md5) for rnx2 / rnx2w.
- Box-ready job lines: item 2 bf16_proj sm_90a, item 2 prefill candidate, integrity_v4 on rnx.
- Blind plan `dev/research/ideas_visuals_2026-10-31/PLAN_kernellab.md` + md5.

## Box (`okc-h200p`; never the stale `okc-h200` alias)
| job | what | result |
|---|---|---|
| 0761-J1_portable_cold | cold prepare + correctness, rnx then rn | `J1 VERDICT FAIL (rnx rc 1, rn rc 1)`: gate G3 (path line / "skipped at" / "stopped at" in the prepare log); rnx cold prepare 342.5 s. Analysis requested from KernelLab. |
