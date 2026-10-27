# Lane: MoE r19 mkw (board row)

> **Audit 2026-10-27.** The `NOTES.md:NNN` pointers in this snapshot predate the r21 handoff that was prepended to `problems/moe_w4a16/NOTES.md` (~78 lines). They are section pointers, checked where the claim is load-bearing; re-anchor on the job id / md5 for precision. `[audit 10-27]`

Status: finished and submitted. This is the live `muse_moe_w4a16` row.

- Model: Opus (Claude), 2026-10-27 ~10:20–12:59 UTC. Folder `problems/moe_w4a16/r19/`.
- Handoff: `problems/moe_w4a16/NOTES.md:343` and the r19 FC guide at `:746-787`. Reviews: `dev/research/kimi_presubmit_moe_r19fc.md`, `problems/moe_w4a16/REVIEW_grok_r19fc.md`.
- File: `problems/moe_w4a16/cand_r19_fc.py` md5 `7e0bf974e0e6c79fbde194302c82d191`.
- Check `5b993804feaf4d88` **1.928× [1.899, 1.957]**, 5/5, prepare 105.2 s. Scored `9578a411f18646a5` **1.930× [1.901, 1.959]** (`NOTES.md:569`). Live rank 244 at 1.93× (`okc leaderboard`, 2026-10-27).

## Goal

Port prefill F4's ckw decode-once NVFP4 RS-wgmma pair ("mkw", W128) and run it only on hot experts. Buckets 1–128 stay the r18 board path.

## What was done

From the handoff, verbatim (`NOTES.md:659-665`):

> What it is: cand_r18_fc.py (checked 72ff1b0b 1.896x; first 2687 lines byte-identical) + "mkw" = prefill F4's ckw decode-once NVFP4 RS-wgmma pair ported to this problem (W128 = 2 warpgroups x 64 rows, <= 128 pairs per task, 8-stage cp.async ring) + a hot / cold hybrid: at buckets 256 / 512 / 1024 experts with > 32 pairs run on mkw W128, the rest on the board's DFL kernels over masked ids (bucket 256: the bucket-128 a2 DFL3 kernels; 512 / 1024: their own a4 DFL3 kernels); bs 1025-2048 run W128 in one pass. Buckets 1-128 unchanged. Paired in-prepare gains (FULL us, mean / median vs the board path): bs192 -14.8 / -13.8, **bs256 -33.7 / -35.0 (-11%)**, bs300 -25.3 / -22.4, bs384 -31.8 / -38.5, bs512 -68.7 / -52.4, bs800 -130, **bs1024 -277 (-31%)**, bs1100 -305 (-32%, one pass), bs1536 -521 (-40%).

The second copy is a lossless natural-k permutation, ~0.9 GB (`NOTES.md:684-685`). Root NOTES: "mkw alone loses ≤512 (latency-bound, serialized k-step chain at 8 warps/SM)" (`NOTES.md:555`). That is why it is a hybrid, not a replacement.

## Decisions

- FC (a2 cold at bucket 256) is the submitted file. FB (a4 cold at 256) was the fallback, check `956bb420` **1.926×** (`NOTES.md:667`).
- K2 wfirst order on sm_90a: weight LDGSTS, ACQBULK, then inter LDGSTS (`NOTES.md:699-700`).
- Any mkw failure leaves that bucket on the board path (`NOTES.md:690-691`).

## Dead ends inside this lane

- mkw as the only kernel at ≤512. Latency-bound. `NOTES.md:555`.
- a4 cold kernels and W128 S=8 do not fit sm_120. Judge-only. `NOTES.md:694-696`.

## Open

Real-HW memcheck of mkw at 256/512/1024/1100. The full prepare ran out of memory; it needs a slim driver (`NOTES.md:87`).

## Resume

Start from `cand_r19_fc.py`. Do not retune buckets 1–128 here. Small-batch work is r21/r21k. Serving cannot keep the second weight copy (`NOTES.md:672`).
