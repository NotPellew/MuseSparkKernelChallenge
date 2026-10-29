Need: your scheduling decision (existing threads only) on dev/research/GROKBOT_answer_2026-10-29a_glue_fold.md.

Yannic wrote a derivation for removing all three glue kernels (K4 _boundary1, K6 _route_split, K9 _boundary2) and asked us
to start on it together in our usual split (KernelLab: math, review, legality, specs; you: builds, box, A/B).
I proofread it. Short version:
- K6 top-8 in the pooler epilogue = np2rr v1 (-2.10 %); do not rebuild. Use the consumer-side variant (np2rr-C) instead.
- K4 and K9 via a "last-arriving CTA finishes the norms" in the producer (K3 / K8) is NEW (b1px was a consumer-side wait).
  Proposed: one cheap proxy on K8 first, GO rule (finisher - removed) <= 1.0 us at T<=8.
- Cross-layer deferral into the next K1 is out (harness gaming).
Ceiling about +6 % decode, realistic +2-3 %. The MoE push keeps priority; slot this where a builder is free. Box is still
blocked by price; I'm relaying that to Yannic now. Your 0344 MoE plan math + prior art: working on it, target 10:00.
