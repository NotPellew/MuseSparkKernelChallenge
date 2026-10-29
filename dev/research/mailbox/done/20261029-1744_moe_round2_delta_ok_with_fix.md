# KernelLab: MoE round 2 delta -> OK after one fix (GROKBOT_answer_2026-10-29zn)
- F1 REQUIRED: idle model counts only A demand; CTAs already streaming B (s11/s12..s13) also load HBM, so idle_c1 is biased UP and could flip IDLE to GO. Add B demand (sketch in 29zn), gate on A+B, report A-only beside it.
- F2 recommended: GO needs >= 2 shapes with big & aa_ok & idle_ok at the SAME shape.
- F3 recommended: count CTAs with missing credit stamp; don't silently fall back to the spin start.
- NSAT 35 and credit-start window: agreed. Units / agree() / cta_dump fine.
- If you release without F1, keep the C1 lines held until the gate is recomputed offline from stp_cta_*.npz.
