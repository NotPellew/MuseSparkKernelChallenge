"""SUPERSEDED (2026-10-24 by the prefill_layer track agent): the muse_prefill_layer manifest is experiments/prefill_layer.py
(Saturday / Sunday entries named prefill.sat.* / prefill.sun.*, candidates in h200/candidates/prefill_layer/).
EXPERIMENTS is empty so the old entries below (a 480 s calibration, a 420 s ncu, a 300 s nsys) never double-schedule
with the new ones; they stay here as _SUPERSEDED for reference only (run_all.py reads EXPERIMENTS).

Previous docstring: muse_prefill_layer track. Incumbent = problems/prefill_layer/submission.py (= cand_sweep1.py, check f41c1f67 1.013x).
Scored indices: 0 turn1 sliding, 1 turn1 full, 2 turn4 sliding, 3 turn4 full, 4 first ctx0 full (16K),
5 first ctx32K sliding (weight 138!), 6 first ctx32K full, 7 first ctx64K full. The judge times 6 repetitions.
Speculative candidates: h200/candidates/prefill/*.py.
"""
from common import calib, has_candidates, ncu, nsys, replica, tournament

INC = "submission.py"
CMP = "problems/prefill_layer/profiles/cand_sweep1.f41c1f6729464776.json"
FULL_PLANS = ("60", "120") if has_candidates("prefill") else ("120",)  # full calib = the tournament's incumbent run

_SUPERSEDED = [
    calib("prefill", INC, CMP, name="submission_quick", priority=18, args="--no-tests --shapes 0,5", est_s=240,
          plans=("60",), enabled=not has_candidates("prefill"),
          decides="replica-vs-judge bias for prefill on the two most weighted shapes (60-min plan, no candidates)"),
    calib("prefill", INC, CMP, priority=18, args="--no-tests", est_s=480, plans=FULL_PLANS,
          decides="replica-vs-judge bias for prefill, all 8 shapes; fills the SGLang cache"),
    tournament("prefill", incumbent=INC, compare=CMP, priority=28, args="--no-baseline --check first",
               decides="which prefill candidate beats the submission on the H200"),
    ncu("prefill", "sub_first32k_sliding", INC, index=5, kernel="Marlin|marlin|moe|gemm|flash", full_count=2,
        priority=27, est_s=420, decides="the weight-138 shape: MoE GEMM vs attention vs dense GEMM MFU"),
    nsys("prefill", "sub_first32k_sliding", INC, index=5, iters=2, priority=29, est_s=300,
         decides="where the ~ms go in the 16K-token prefill (kernel breakdown + gaps)"),
    replica("prefill", "nearby.submission", INC, "--nearby-only --no-tests", phase="P4", priority=65, est_s=360,
            decides="robustness on nearby q_len / page sizes"),
]

EXPERIMENTS: list = []
