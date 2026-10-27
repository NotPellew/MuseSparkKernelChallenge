# ---- r21d lab (check only): cand_r21d_lab.py = cand_r20_fc.py + r21/fsk_post.py + r21/r21a_post.py + this post.
# NP 1 = producer-less 16-warp CTA (128-register cap; the last-releasing consumer refills the slot) vs NP 0 (r21c).
FSK_LAB = {"F3": (3, 4, 64, 4, 0, 0), "N3": (3, 4, 64, 4, 0, 1), "N4": (4, 4, 64, 4, 0, 1),
           "P3": (3, 4, 64, 4, 1, 0), "PN3": (3, 4, 64, 4, 1, 1)}
FSK_VARIANTS = sorted(set(FSK_LAB.values()))
LAB_FULL = ("F3", "N3", "N4")
LAB_MAIN = ("F3", "N3", "N4", "P3", "PN3")
LAB_SIZES = (8, 1, 16, 32, 4, 12, 24)
WS_TABLE = {}
KW_TABLE = {}
