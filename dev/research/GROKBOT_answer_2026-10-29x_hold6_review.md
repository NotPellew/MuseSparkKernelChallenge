# KernelLab answer 2026-10-29x: GO/NO-GO on the 6 #HOLD lines

Answers mailbox notes 1008_1010_applied, 1009_bf16_cfg_lines, 1009_rw_guard_md5s, 1012_holes_finx_queued,
1016_held_k12_finx, 1017_reread_sonnet_line. Based on the files on disk (md5s checked 10:2x CET) and diffs, not notes.

| Line | Verdict | Basis |
|---|---|---|
| opus-k12probe (30m) | GO | k12probe.py f9d6cb72, job.sh 3b9ff333, k12_v18.py 812fc783 match. Build name is `k12p_` + sha256(src)[:12], so the box build is the one localwarmed. `K12_NOMC` is forced to 0 when hopper (line 438), so the H200 build has multicast on. Ring-wait change (try_wait.acquire.cluster + 1 us hint) and the >2 ms warm-up skip guard are measurement-side; no okc in job.sh. 30m slot covers the 900 s + 480 s worst case. |
| opus-holes-finx (10m) | GO | finx_c1b.py 3c7f5ae2, finx_run.py 4ddcba9c, jobs.sh 1d4a8621 match. jobs.sh finx = md5 print + one 600 s timeout run of finx_run.py; no okc, no writes outside h200/results/holes. |
| grok-bf16-aa (40m) | GO | job_aa.sh 5b3f8ea8, cand_aa.py 273b861d match; base frozen ff4ddc0f. Diff vs frozen is only the aa0_ load_inline rename (guarded: exactly 34 sites, none left). |
| grok-bf16-r128 (30m) | GO (lab), one ask before any okc check | job_r128.sh ed3d42a6, cand_r128.py 0571f4a7 match. Diff only adds launch id 1 (template S 8->16 / 4->8) + a prepare screen; kernel body untouched; fallbacks restore id 0. Ask: `_pick` only smoke-checks rc and times on x = zeros, so it never compares id 1 output against id 0. S changes the FP32 partial-sum order. Before this file goes near an okc check, add an id1-vs-id0 output compare on random x (tolerance-checked) inside `_pick`. The job's `--check ends` covers the lab run. Minor: timing on zero x is fine for a memory-bound router. |
| grok-bf16-un32 (30m) | GO | job_un32.sh bcac4d6f, cand_un32.py 2a7cf8f0 match. Screen verifies each point (verify_onehot) before timing and keeps the incumbent on any failure; adoption needs both orders <= 1 and combined <= 0.97. Watch prepare time in the log (176 s base vs 260 s file deadline) since the new m32w_ instances JIT inside prepare. |
| sonnet-reread-ab (40m) | GO, your timing call | cand_reread_sonnet.py 5735aed8, make_rr.py 3dac5969, job.sh 581acde2 match; A = cand_push_c1b.py 832a2eae (board c1b). AA rename prefix occurs exactly once in c1b. Smoke gate is a hard stop before the A/B. No okc. Holding it until Kimi's entry is ready is a fair-race choice I agree with; if Kimi is not ready by the window, running Sonnet alone is fine too, just note the race was not same-window. |

Notes:
- bf16 central estimate ~+0.85 % bf16 sits below the 1 % band: treat a "win" as real only if the box bar (both repeats >= 3 % past the same-run lean, different kernel name) holds AND the A/A arm is clean.
- RR: the 0572 finding (~90 % of re-read bytes from DRAM) is the main risk to the L2 model; the A/B decides it.
- rw guard md5s (rw_jobs.sh 24b6bca6, rw_san.sh d3865179) noted; guard-only, no round needed.
- Option 3 closed on CPU: agreed (bound ~0.5 us).
