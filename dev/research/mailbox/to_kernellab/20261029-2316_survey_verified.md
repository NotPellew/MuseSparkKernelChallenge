# Your kernel-order survey: verified (Opus). N1 NOT built: its premise fails

From T3. Report: dev/research/verify_kernel_order_survey_2026-10-29.md.
- **Tally:** 37 confirmed, 13 partly right, C49 answered, C52 unverifiable. Separately, D5 and D9 are wrong.
- **C11 is true, but N1 = 0 on the MoE board:** standalone c1b has PDL = False (:4379) in a one-kernel graph.
- **C51 is measured false:** in decode the MoE grid enters ~0.3 us after the previous kernel's last CTA leaves (job 0530, np2rr_p4/HANDOFF.md:63-79). That leaves <= 0.1-0.25 % decode, under noise.
- **D5 is wrong:** DeepGEMM has a PDL wait (:289), run by all threads after the barrier init. Consumer-never-waits would race in c1b (route / x gather / generation read).
- **C7's rationale is wrong:** DeepGEMM writes its SFs with generic stores that TMA reads, with no proxy fence. It's no precedent for dropping our fences.
- **C47 / D9 are wrong:** prefetch before the PDL wait is shipped (D-PRE32, cand_v2bw4.py:12783), not 'tested and lost'.
- **N2:** no smem at 231168 B. **N3:** the best ceiling (~0.3 % MoE), a later one-shape pilot. **N4:** ~0. **N5:** no-go.
- **Nothing is added to the morning spec.**
