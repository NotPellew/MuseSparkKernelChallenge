# Lane: MoE r21 fsk (IN FLIGHT)

Not a final handoff. The Opus thread was still running at 20:07 UTC. Do not treat this file as the lane's last word. Do not edit `problems/moe_w4a16/r21/`.

- Model: claude-opus-5-5. Started ~18:55 UTC 2026-10-27 (`NOTES.md:661`). Design-first handoff in `problems/moe_w4a16/NOTES.md:1-43` is dated ~19:10 UTC and is older than the tree: `r21/cand_r21b_lab.py` mtime 21:05.
- Thread: [Opus: MoE small-batch redesign (bs 1–128)](t3-thread://v1/thread:delegated-task:command%3Amcp%3A9e2ab479-8caf-4e95-8734-2f9e7873c3ab%3Adelegate-task%3Aopus-moe-smallbatch-redesign-2026-10-27-r1).
- Design: `problems/moe_w4a16/DESIGN_r21.md`. Budget: ≤ 3 MoE checks before 00:00 UTC 10-28, then ≤ 4 until 12:00 UTC (`NOTES.md:669`).
- **No judge job id** in `r21/*.md` at KB write.

## Goal

Fused split-K column strips for bs ≤ 64, because r20e (`7ad9029c`) showed wsk Fh does not win there. One persistent CTA/SM, 16 mma.sync consumers + 1 TMA producer. Deterministic `fsk_sum` + `fsk_fin`. Weights FA/FB are lossless permutations of the board's L13 copies (+1.8 GB).

## Local only (not evidence of speed)

`NOTES.md:12-17`: `r21/t_fsk.py` ALL OK on the sm_120 twin. Worst 2.7e-3 vs fp32, 7.4e-4 vs r19. sm_90 build 96 regs. "Local timings (5070 Ti, DRAM-bound at 0.8 TB/s, not evidence): F +9-14% vs B at bs1 / 8."

## The rule already written, before any judge number

`NOTES.md:37-40`:

> Continue fsk (NT16, combine, freeze) only if H5 holds at bs1 or bs8 by >= 5%, or if H1 + H4 both hold. Otherwise write it up, keep the engine as a component, and move to the narrower bs1-8 levers (tails / combine) on the board path.

H1: best TMA probe over the touched experts ≥ 3.9 TB/s at bs16/32, against Lc ≤ 3.7. If every TMA probe is ≤ 3.7, there is no steady-feed headroom on the judge. The feed study measured judge LDG of those experts at 3.5–3.7 TB/s, and a contiguous 512 MB TMA at 4.38–4.41 on a different access pattern (`78ea6fad`, `dev/kl_probe/moe_feed_2026-10-27.md:19-22`).

## Resume

Read `DESIGN_r21.md` and the H1–H5 block before launching a check. If H1 fails, stop the feed story.
