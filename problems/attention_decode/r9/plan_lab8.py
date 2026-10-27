# R9-x robustness / nearby plan (design L3; for stage 2): WV9 (frozen_b configs + the R9-3 winners) vs the board's own
# route on nearby full-verify shapes. NOTE: _synth only varies batch / q_len / sliding / seed; ctx and page need the
# lab's _synth(ctx=..., page=...) arguments -> extend _lab_r9 to take (ctx, page) per entry before using this plan.
S0, B0 = (128, 4, 2, 0, 0), (64, 6, 2, 1, 0)
CFGS = [S0, B0]
PLAN = [
    ('fB8', 8, 8, False, [(16, S0), (8, S0)]),
    ('fB24', 24, 8, False, [(5, S0), (4, S0)]),
    ('fB40', 40, 8, False, [(3, S0), (2, S0)]),
    ('fB16L4', 16, 4, False, [(8, S0)]),
    ('fB2', 2, 8, False, [(66, B0), (66, S0)]),
]
PROF = []
if __name__ == "__main__":
    import sys
    print({"cfgs": repr(CFGS), "plan": repr(PLAN), "prof": repr(PROF)}[sys.argv[1]])
