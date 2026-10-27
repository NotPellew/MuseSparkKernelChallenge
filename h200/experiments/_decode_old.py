"""muse_decode_layer track. Incumbent = problems/decode_layer/cand_final_v2.py (submitted ad39fa0a; check 5e3dd5e4).
Scored indices: 0 d1 sliding, 1 d1 full, 2 d16 sliding, 3 d16 full, 4 d32 sliding, 5 d32 full, 6 v1 sliding,
7 v1 full, 8 v16 sliding, 9 v16 full, 10 v32 sliding, 11 v32 full.
Like the judge, every input gets its own case_fields (busiest 32-expert range); replica_core caches them on disk per
(shape, seed), so only the first run of a shape in a session pays the reference forward per repetition.
(--fast-fields, the first input's range for every repetition, under-weights MoE work: not used here.)
Calibration: the frozen copy of cand_final_v2 (job 5e3dd5e4, judge 1.416x). With candidates in the drop zone the
calibration covers all 12 shapes in both plans (the tournament then reuses it as the incumbent run).
Speculative candidates: h200/candidates/decode/*.py.
"""
from common import calib, has_candidates, ncu, nsys, replica, tournament

INC = "cand_final_v2.py"
CMP = "problems/decode_layer/profiles/cand_final_v2.5e3dd5e422ae4a35.json"
FULL_PLANS = ("60", "120") if has_candidates("decode") else ("120",)

EXPERIMENTS = [
    calib("decode", INC, CMP, name="cand_final_v2_quick", priority=16, args="--no-tests --shapes 0,5,6,10",
          est_s=200, plans=("60",), enabled=not has_candidates("decode"),
          decides="replica-vs-judge bias for decode_layer on 4 representative shapes (60-min plan, no candidates)"),
    calib("decode", INC, CMP, priority=16, args="--no-tests", est_s=360, plans=FULL_PLANS,
          decides="replica-vs-judge bias for decode_layer, all 12 shapes; fills the SGLang cache"),
    tournament("decode", incumbent=INC, compare=CMP, priority=26, args="--no-baseline --check ends",
               decides="which decode_layer candidate beats cand_final_v2 on the H200"),
    ncu("decode", "inc_d1_sliding", INC, index=0, kernel="skinny|moe_gemm|_ad_k1|boundary|routing", full_count=3,
        priority=19, est_s=300, decides="decode 1 sliding (latency chain): which kernels / stalls dominate"),
    ncu("decode", "inc_v32_sliding", INC, index=10, kernel="skinny|moe_gemm|_ad_k1|flash", full_count=3,
        priority=23, est_s=300, decides="verify 32 sliding (weakest load): projection vs MoE vs attention split"),
    nsys("decode", "inc_d1_sliding", INC, index=0, priority=21, est_s=180,
         decides="per-node gaps of the ~30-kernel chain (PDL effectiveness)"),
    nsys("decode", "inc_d32_full", INC, index=5, priority=41, est_s=180, decides="timeline for decode 32 full"),
    replica("decode", "nearby.incumbent", INC, "--nearby-only --no-tests", phase="P4", priority=60,
            est_s=360, decides="robustness on nearby batches / contexts"),
]
