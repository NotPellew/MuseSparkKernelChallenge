# R9-3 (lab6) plan: VTR (V^T in its own ring) vs the F1 config; ST 4/5; with TU; PROF VTR
W = (128, 4, 2, 1, 0)          # F1
V5 = (128, 5, 2, 1, 64)        # VTR, 5 K/V stages + 3 V^T slots (216 KB)
V4 = (128, 4, 2, 1, 64)
V5S = (128, 5, 2, 0, 64)       # VTR SYNC
V5T = (128, 5, 2, 1, 96)       # VTR + TU (226 KB)
V5P = (128, 5, 2, 1, 72)       # VTR + PROF
B8 = (64, 8, 2, 1, 64)         # BN64 VTR 8 stages
T = (128, 4, 2, 1, 32)         # TU (R9-2)
CFGS = [W, V5, V4, V5S, V5T, V5P, B8, T, (128, 4, 2, 1, 40)]
def fill(ns, lst):
    return [(n if n is not None else ns, c) for n, c in lst]
full = [(None, W), (None, V5), (None, V4), (None, V5S), (None, B8), (132, V5T), (132, T)]
PLAN = [
    ('fB16', 16, 8, False, fill(8, full)),
    ('fB32', 32, 8, False, fill(4, full)),
    ('fB1', 1, 8, False, [(132, W), (132, V5), (132, B8)]),
    ('sB16', 16, 8, True, [(8, W), (8, V5), (132, V5T)]),
]
PROF = [('fB16', 16, 8, V5P), ('fB32', 32, 4, V5P), ('fB16', 16, 132, (128, 4, 2, 1, 40))]
if __name__ == "__main__":
    import sys
    print({"cfgs": repr(CFGS), "plan": repr(PLAN), "prof": repr(PROF)}[sys.argv[1]])
