# ---- r21 FA (draft, not checked): r20_fc + fsk at buckets 1 / 4 / 8 (bs 1-11; at bs <= 8 an expert holds <= 8 tokens,
# so fsk's NT8 never splits an expert there). Every other size runs r20_fc unchanged.
FSK_VARIANTS = [(4, 4, 64, 4, 0)]
FSK_TABLE = {1: (4, 4, 64, 4, 0), 4: (4, 4, 64, 4, 0), 8: (4, 4, 64, 4, 0)}
FSK_MAXBS = {}
