
# ---- local tune-path test: the r16a _tune end-to-end on a few buckets (local timings are meaningless)
AB_BUCKETS = (256, 1, 12)
AB_ROUNDS = 1
TUNE_SEEDS = (11,)
FEATURES = dict(FEATURES)
FEATURES["DFDBG"] = 1
