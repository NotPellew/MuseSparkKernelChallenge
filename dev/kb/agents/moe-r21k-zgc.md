# Lane: MoE r21k zgc (first form REJECTED; follow-up lab)

Lane still running at 20:07 UTC; one check used of the two before 00:00 UTC. Do not edit `problems/moe_w4a16/r21k/`.

- Model: Kimi K3.1 Pro. Started ~19:55 UTC 2026-10-27 (`NOTES.md:698`).
- Thread: [Kimi K3.1 Pro: MoE small-batch race vs Opus (r21k)](t3-thread://v1/thread:delegated-task:command%3Amcp%3A9e2ab479-8caf-4e95-8734-2f9e7873c3ab%3Adelegate-task%3Akimi-moe-smallbatch-race-2026-10-27-r1).
- Design: `problems/moe_w4a16/r21k/DESIGN_r21k.md` (status line ~20:00 UTC).
- Budget: ≤ 2 MoE checks before 00:00 UTC, then ≤ 4 until 12:00 UTC 10-28. Adopt only at paired ratio ≤ 0.97.
- ~~**CONFLICT.** `r21k/NOTES.md:11-20` says "none yet" and "No candidate, lab, or checks yet."~~ Resolved: that text was stale. The files were built, gated, and checked on 10-27 [audit 10-27: the 21:10 reading of this file recorded the notes-vs-tree conflict; source `problems/moe_w4a16/r21k/NOTES.md:9-18`].

## Goal, from the design

Keep r20_fc's GEMM mainloop. For bs 1–64, K2 stores `z = y * (1 + post_norm_w)`, writes deterministic sum-of-squares partials, and the last arriver reduces only those partials. A cooperative grid barrier then releases every CTA into a flat combine. Removes the K3 launch. Does not assume a feed faster than the judge's LDG rate. (The judge also streams 3.84–4.05 TB/s by TMA bulk; zgc does not use it — `aa9d638b`.)

The r19 profile combine spans it is aimed at (`DESIGN_r21k.md`, and the design quotes `profiles/cand_r19_fc.9578a411f18646a5.txt`): **4.1 / 9.2 / 20.4 / 16.8 µs** at bs1/8/16/32. Those spans include PDL wait. They are an upper bound.

## Result: every zgc bucket rejected

- Lab `6356224d0e744ec0` (judge H200, 5/5, prepare 165.3 s; timed path = exact r20_fc, which scored 1.9716×): paired Z/B mean ratios bs1 1.1661, bs4 1.1936, bs8 1.2340, bs12 1.1883, bs16 1.1323, bs24 1.2208, bs32 1.2052, bs48 1.2199, bs64 1.2160; skewed bs16 1.2366, bs32 1.3365, bs64 1.3487. All above the 0.97 bar. `problems/moe_w4a16/r21k/NOTES.md:18`.
- Reading: the last-arriver finalize plus the grid-wide flat combine costs more than the K3 it removes. Do not re-run this exact form.

## How it differs from the dead fuse

The old `fz` path made the last CTA combine whole tokens and went from 380 µs to 590 µs at bs256 (`problems/moe_w4a16/NOTES.md:1543`). zgc's last arriver reduces 128–256 floats per pair, and the GEMMs stay the proven ones. That difference did not save it.

## Follow-up (the remaining check)

`zall_lab_post.py` compares B (exact r20_fc), rejected Z, F (separate z/rstd K2 + flat K3) and C2/C4 (K3-only cluster decomposition; K1/K2 untouched). C-only candidate md5 `c82fec4e60cad2065e27e9be86bd43cd`; all-route lab md5 `0a16f3aebd4196777a46cc94d001a8e5`; cluster K3 locally green (CL2 100 regs, CL4 96/0/0). `problems/moe_w4a16/r21k/NOTES.md:26-34`.

## Resume

Only the second check is left. Do not spend it on the rejected Z form; run the F/C lab first. Paired bar stays ≤ 0.97. Kimi does not review its own candidate (Astra/Grok).
