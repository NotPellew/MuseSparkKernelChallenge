# Lane: MoE r21 fsk (STOPPED — NO-GO as built)

Lane closed 2026-10-27 ~22:00 UTC after two judge checks. Do not edit `problems/moe_w4a16/r21/`. Audit 10-27: this file said "IN FLIGHT" and "no judge job id"; both were true at 21:10 and are superseded.

- Model: claude-opus-5-5. Started ~18:55 UTC 2026-10-27 (`NOTES.md:698`). Design-first handoff in `problems/moe_w4a16/NOTES.md:1-97` is dated ~19:10 UTC and is older than the tree: `r21/cand_r21b_lab.py` mtime 21:05.
- Thread: [Opus: MoE small-batch redesign (bs 1–128)](t3-thread://v1/thread:delegated-task:command%3Amcp%3A9e2ab479-8caf-4e95-8734-2f9e7873c3ab%3Adelegate-task%3Aopus-moe-smallbatch-redesign-2026-10-27-r1).
- Design: `problems/moe_w4a16/DESIGN_r21.md`. Budget used: 2 checks of the 3 before 00:00 UTC 10-28.
- Judge ids: r21b `aa9d638b156341c2`, r21c `f0f80812fb394fef` [audit 10-27: was "**No judge job id** in `r21/*.md` at KB write"].

## Goal

Fused split-K column strips for bs ≤ 64, because r20e (`7ad9029c`) showed wsk Fh does not win there. One persistent CTA/SM, 16 mma.sync consumers + 1 TMA producer. Deterministic `fsk_sum` + `fsk_fin`. Weights FA/FB are lossless permutations of the board's L13 copies (+1.8 GB).

## Local only (not evidence of speed)

`NOTES.md:49-54`: `r21/t_fsk.py` ALL OK on the sm_120 twin. Worst 2.7e-3 vs fp32, 7.4e-4 vs r19. sm_90 build 96 regs. "Local timings (5070 Ti, DRAM-bound at 0.8 TB/s, not evidence): F +9-14% vs B at bs1 / 8."

## The rule, written before any judge number

`NOTES.md:74-77`:

> Continue fsk (NT16, combine, freeze) only if H5 holds at bs1 or bs8 by >= 5%, or if H1 + H4 both hold. Otherwise write it up, keep the engine as a component, and move to the narrower bs1-8 levers (tails / combine) on the board path.

## Result: rule triggered, fsk stopped

- r21b `aa9d638b156341c2` (judge H200, 5/5): slower at every bs1–32, +1.7% to +10.7%. H1 holds (touched-expert TMA 3.84–4.05 TB/s interleaved vs LDG 3.40–3.55); H4 fails narrowly (Fm/Pm 1.10–1.12); H5 fails. The loads-only kernel is 9–11 µs below the board, but the consumer costs +6.6–12.3 µs and the two-kernel combine 6.3–11.2 µs. `problems/moe_w4a16/NOTES.md:41-77`.
- r21c `f0f80812fb394fef` (5/5): stop rule → F3 +8.5% to +32.8% vs B, and the single-kernel combine regressed to 15.5–19.8 µs. Per-warp reduction arrivals changed nothing. `problems/moe_w4a16/NOTES.md:98-124`.
- What survives: the engine's main part beats the board's entire path at every size (bs1 27.6 vs 31.3, bs32 134.1 vs 136.6 µs). The blocker is the cross-CTA y reduction, not the feed. Untested levers: the 16-warp producer-less ring (`NP 1`, 116 regs, locally green) and an in-grid fused combine (`r21/HANDOFF.md`).

H1's probe numbers replace the older estimate: the judge LDG ceiling for these experts is 3.17–3.55 TB/s, the TMA bulk ceiling 3.84–4.05 [audit 10-27: this file called 3.5–3.7 the judge feed rate and quoted the contiguous-512 MB 4.38–4.41 as the only TMA number; `aa9d638b`].

## Resume

fsk is closed. Do not launch another fsk check without the fused in-grid combine; the feed story alone is measured and it is not the loss.
