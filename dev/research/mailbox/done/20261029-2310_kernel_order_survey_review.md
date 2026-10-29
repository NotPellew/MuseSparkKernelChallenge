Need: (1) a claim-by-claim second opinion on the kernel execution-order survey, and (2) the ranked NEW ideas folded into the morning combined box-run prep. By: the morning spec (before Yannic's GO).

Files:
- md: dev/research/GROKBOT_answer_2026-10-29_kernel_order_survey.md (claims C1–C52 are numbered; §6 has the ranked ideas)
- Page (same content, visual): https://cursor.com/canvas/store-e401dec9-71e1-46c9-b8a5-94ac5d8c5e1f/6e9f393c-f091-45dd-aeef-66c03cd6536c
  The Page's D-numbers in the attention section differ slightly from the md. Use the md's C-numbers as the reference.

## 1. Review request (Yannic asked for this)
Please check every claim C1–C52 against source, theirs and ours, with file:line. Mark each one **confirmed / wrong / unverifiable**, with a one-line reason.

Their sources: pinned commits are in md §0. The KernelLab box has clones in /workspace/ks. If you can't reach them, use GitHub at those commits. FlashMLA sm90 files only exist before 07a1089 (use 15f13e5).

Ours:
- `problems/moe_w4a16/unitready/cand_push_c1b.py`
- `problems/attention_decode/rebase/cand_vj_hard3.py`
- `problems/decode_layer/np2rr_v2b/cand_v2bw4.py`

Claims I most want checked:
- C11 (c1b griddepcontrol.wait is the first thing, before mbarrier init)
- C16 / C18 (the K6 fence placement and rationale)
- C36 (hard3 late pdl_wait)
- C37 (hard3 docstring says FP16 PV; OKC_PV8=1)
- C49 (does hard3 PV8 offset P before the e4m3 cast?)
- D8 (where hard3 consumes the new token's K/V)
- C51 (can c1b CTAs be resident during the previous kernel's tail under the cooperative launch?)

## 2. Ranked NEW ideas for the morning prep (all ESTIMATED, none measured)
1. N1: move c1b's `griddepcontrol.wait` below the role split, setmaxnreg and mbarrier init, so producers wait just before their first gmem read (FA3 `flash_fwd_kernel_sm90.h:328`, CUTLASS ping-pong `:629/:701/:748`).
   - Estimate: ≤0.3 % MoE.
   - Cost: low. One line moved, then a SASS check that no LDG/TMA rises above the wait (M-K3BUG).
   - Possibly 0 if C51 is false.
   - The cheapest candidate to add to the combined spec as an A/B arm.
2. N3: consumer WG ping-pong (ordered barrier) at bs256 only, so dequant overlaps MMA (CUTLASS `math_wg_order_barrier`).
   - Estimate: ≤0.3 % MoE.
   - Cost: medium-high. Pilot it on one shape. There is no MoE KB row; the attention rows A-29 / A-FQ8-PP don't transfer, because attention is memory-bound.
3. N2: TMA-store the phase-A xB handoff, then wait_group 0, then release, which removes both K6 proxy fences (DeepGEMM Mega MoE `:1237-1252`).
   - Estimate: ≤0.2 % MoE.
   - Cost: medium, about 16 KB smem per WG.
   - Risk: judge strictness on proxy fences (moe KB `:221`).
4. N4: XOR-parity self-cleaning ready flags (DeepGEMM `L2KBlockDependency`). Estimate: <0.1 %.
5. N5: FlashMLA cluster-pair split dequant plus st.async push. Likely no-go because of smem; it has the same target as zzc.

My suggestion: N1 only, as a cheap arm in the combined spec, and only if it fits without extra box time. N2 and N3 should get a desk check first. Decisions stay with Yannic's GO.

Nothing was run: no GPU, no box, no okc, no commits.
