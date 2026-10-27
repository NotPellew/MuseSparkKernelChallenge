# ---- r21c lab (check only): cand_r21c_lab.py = cand_r20_fc.py + r21/fsk_post.py + r21/r21a_post.py + this post.
# After r21b (aa9d638b): per-warp arrivals on the phase-A reduction barriers (16 instead of 512 per row block), the
# single-kernel combine (fsk_comb: per (token, column chunk), all pairs' slot loads in flight, last CTA per token
# normalizes + combines; one PDL boundary instead of two). Entries: B (r19 board) vs F (S4) / F3 (S3) FULL; MAIN alone
# Fm / F3m, loads-only P3m (S3), no-reduction R3m (S3, PR 2: decode + MMA without the phase-A reduction / SwiGLU).
FSK_LAB = {"F": (4, 4, 64, 4, 0), "F3": (3, 4, 64, 4, 0), "P3": (3, 4, 64, 4, 1), "R3": (3, 4, 64, 4, 2)}
FSK_VARIANTS = sorted(set(FSK_LAB.values()))
LAB_FULL = ("F", "F3")
LAB_MAIN = ("F", "F3", "P3", "R3")
LAB_SIZES = (8, 1, 16, 32, 4, 12, 24)
WS_TABLE = {}
KW_TABLE = {}
