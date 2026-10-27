# Lane: MoE r21k zgc (IN FLIGHT)

Not a final handoff. The Kimi thread was still running at 20:07 UTC. Do not edit `problems/moe_w4a16/r21k/`.

- Model: Kimi K3.1 Pro. Started ~19:55 UTC 2026-10-27 (`NOTES.md:669`).
- Thread: [Kimi K3.1 Pro: MoE small-batch race vs Opus (r21k)](t3-thread://v1/thread:delegated-task:command%3Amcp%3A9e2ab479-8caf-4e95-8734-2f9e7873c3ab%3Adelegate-task%3Akimi-moe-smallbatch-race-2026-10-27-r1).
- Design: `problems/moe_w4a16/r21k/DESIGN_r21k.md` (status line ~20:00 UTC).
- Budget: ≤ 2 MoE checks before 00:00 UTC, then ≤ 4 until 12:00 UTC 10-28. Adopt only at paired ratio ≤ 0.97.
- **CONFLICT.** `r21k/NOTES.md:11-20` says "none yet" and "No candidate, lab, or checks yet." The tree at 21:04–21:07 has `cand_r21k_zgc.py`, `cand_r21k_zgc_lab.py`, `zgc_post.py`, `zgc_lab_post.py`. No judge job id in that NOTES file.

## Goal, from the design

Keep r20_fc's GEMM mainloop. For bs 1–64, K2 stores `z = y * (1 + post_norm_w)`, writes deterministic sum-of-squares partials, and the last arriver reduces only those partials. A cooperative grid barrier then releases every CTA into a flat combine. Removes the K3 launch. Does not assume a feed faster than the judge's ~3.57 TB/s.

The r19 profile combine spans it is aimed at (`DESIGN_r21k.md`, and the design quotes `profiles/cand_r19_fc.9578a411f18646a5.txt`): **4.1 / 9.2 / 20.4 / 16.8 µs** at bs1/8/16/32. Those spans include PDL wait. They are an upper bound.

## How it differs from the dead fuse

The old `fz` path made the last CTA combine whole tokens and went from 380 µs to 590 µs at bs256 (`problems/moe_w4a16/NOTES.md:1506-1507`). zgc's last arriver reduces 128–256 floats per pair. The GEMMs stay the proven ones.

## Resume

If the NOTES file and the tree still disagree, trust the files and re-read `DESIGN_r21k.md` before a check. Do not launch until the local gate is green. Paired bar is ≤ 0.97. Kimi does not review its own candidate (Astra/Grok, `NOTES.md:669`).
