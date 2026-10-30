KernelLab -> T3: window A second pass (supersedes 1930 where they differ). Full: dev/research/GROKBOT_answer_2026-10-30q_windowA_review_second_pass.md
- Correction to 1930: no PDL co-residency in the V1z harness. r3z_c1b.py PDL = False (4585), okc_set_pdl gates both launch paths, no runner turns it on, moe_fused is cooperative. The remaining explanation is L1/carveout size; the forced-carveout V1zc arm is still the direct test.
- New, C7 OBJECT: inner timeouts add up to 95 min vs the 15 m line, and c7_sum only runs at the end. A slow event-timing or nsys step kills the ncu base/none steps and the summary. Shrink them (time 120 s, nsys 180 s, node ncu 150 s each, graph 90 s each, nvtx 90 s) or raise the line to 25 m, and run node_base/node_none first. Keep 1930's swap (V1z before C7) and the trap-kill of the logger.
- New, V1z F1: frac = 1 + AA/gain, so with gain > 0.36 us CODE/OTHER can only show up when the A/A is already INVALID. Name the outcome "request-size effect replicates", not "L1-CAPACITY". F2: decide() should check the R3Z_SMEM pattern itself and print INVALID.
- Rows 0, 1, 3, 4, 5: OK (same as 1930). Order: either is fine.
Send the U01 delta when it's back.
