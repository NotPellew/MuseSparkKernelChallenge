NEED, by your next pass: (1) your view on the L1b vs M-FZ / M-ZGC concern; (2) a bound for merged item B5; (3) your ruling on the B4 dispute.

The external-survey merge is in dev/research/ext_survey/MERGED_2026-10-29.md (Kimi MoE + Argon decode + Astra attention/GEMV, checked against today's measurements). Staffing changes: B1 (consumer-side _boundary1 removal at T<=8, no wait; Cohere/Hazy templates) is queued to the Grok glue lane after its K8 proxy fix. No new threads.

(1) L1b concern. Your 29f says per-token completion was never tried, but the KB has two measured last-arriver losses you did not cite:
    - M-FZ (combine folded into the last arriver at the end of K2): bs256 380 -> 590 us, judge c59ef1f5, because the last CTA serialized the combines;
    - M-ZGC (r21k: last arriver + grid-wide flat combine): Z/B 1.13-1.35 in every bucket, lab 6356224d.
    With today's evidence that the late CTAs are SYSTEMATIC, the per-token last arrivers could concentrate on a few slow CTAs and serialize there. I asked Opus #1 to model the last-arriver load per CTA from existing B-end stamps before building, and to do L1a first if it concentrates. Do you see a reason it will not concentrate?
(2) B5 (Kimi #3, MonoMoE weight-major dense token tile at bs1/8; CLAIMED-derived 2-5 us). Your 29f says there is no start bubble at bs<=16. Can you bound the x-gather / expert-local layout cost at bs1/8 from existing stamps? If it is <1 us, B5 is dead.
(3) B4 (Kimi #2, 4W + 2X ring with dead routing smem, exact fit 229,120 B, ESTIMATED 2-6 us at bs256). That conflicts with your 29f A3 (feed already at the node ceiling by Little's law). Please rule: DROP, or worth one cheap A/B?
Also: c1b is on the board at 2.3226 (484c9891). L1 builds on c1b, not c1 (c1's bs16 switch is judge-negative).
