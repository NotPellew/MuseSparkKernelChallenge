# R9-3 (lab7) plan: consumer-side levers now that the consumers bind (R9-2 PROF): FMASK (1024: mask-free softmax for
# interior tiles; the if-converted mask was ~230 of ~650 SASS per warp-tile), FA3-style inter-WG ping-pong (PP, 256),
# poly-exp offload of 25% of exp2 (PEXP, 128), V^T ring (VTR, 64); FUSE with 2 loader warps at full v1; CLM + FUSE
# (528: one node, cluster DSMEM merge) for sliding verify
S0, O0 = (128, 4, 2, 0, 0), (128, 4, 2, 1, 0)
SF, OF = (128, 4, 2, 0, 1024), (128, 4, 2, 1, 1024)
PPO, PPS, PPOF, PPSF = (128, 4, 2, 1, 256), (128, 4, 2, 0, 256), (128, 4, 2, 1, 1280), (128, 4, 2, 0, 1280)
PPPEF = (128, 4, 2, 1, 1408)
VTR5F = (128, 5, 2, 1, 1088)
B0, B0F, B0FF, B0PPF = (64, 6, 2, 1, 0), (64, 6, 2, 1, 1024), (64, 6, 2, 1, 1040), (64, 6, 2, 1, 1296)
C1, C2, C3 = (128, 4, 2, 1, 1552), (64, 6, 2, 1, 1552), (128, 4, 2, 0, 1552)
P1, P2 = (128, 4, 2, 0, 1032), (128, 4, 2, 1, 1288)
SFF = (128, 4, 2, 0, 1040)  # SYNC + FMASK + FUSE (no pre-kernel node)
CFGS = [S0, O0, SF, OF, PPO, PPS, PPOF, PPSF, PPPEF, VTR5F, B0, B0F, B0FF, B0PPF, C1, C2, C3, P1, P2, SFF]
full = [S0, O0, SF, OF, PPO, PPS, PPOF, PPSF, PPPEF, VTR5F, SFF]
PLAN = [
    ('fB16', 16, 8, False, [(8, c) for c in full]),
    ('fB32', 32, 8, False, [(4, c) for c in full]),
    ('fB1', 1, 8, False, [(132, c) for c in (B0, B0F, B0FF, B0PPF)]),
    # sliding verify as one node (clusters must co-reside at 1 CTA/SM: 30 of 4, 66 of 2, 15 of 8, 7 of 16)
    ('sB16', 16, 8, True, [(4, C1), (4, C2), (4, C3), (2, C1)]),
    ('sB32', 32, 8, True, [(2, C1), (2, C2), (2, C3)]),
    ('sB1', 1, 8, True, [(8, C1), (16, C2), (8, C2), (4, C1)]),
    # sliding / full decode (L=1) on the same one-node path
    ('sd16', 16, 1, True, [(4, C1), (4, C2), (2, C1)]),
    ('sd1', 1, 1, True, [(8, C1), (16, C2), (4, C1)]),
    ('sd32', 32, 1, True, [(2, C1), (2, C2)]),
    ('fd1', 1, 1, False, [(132, B0FF), (132, B0F)]),
]
PROF = [('fB16', 16, 8, P1), ('fB16', 16, 8, P2), ('fB32', 32, 4, P1)]
if __name__ == "__main__":
    import sys
    print({"cfgs": repr(CFGS), "plan": repr(PLAN), "prof": repr(PROF)}[sys.argv[1]])
