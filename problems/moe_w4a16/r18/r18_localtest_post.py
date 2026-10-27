
# ---- r18 local test build (not for the judge): DFDBG trap on lost releases; MOE_DFSLOW=1 / MOE_DFNOPOLL=1 env ->
# slow producer CTAs / no K2 polls (negative control). DEFAULTS = R18 with the a2 (adaptive 16-token tile) DFL entries at
# the decode buckets too, so the poison test and the sanitizers run every new DFL kernel.
import os as _os
TUNE = False
FEATURES = dict(FEATURES)
FEATURES["DFDBG"] = 1
if _os.environ.get("MOE_DFSLOW"):
    FEATURES["DFSLOW"] = 1
if _os.environ.get("MOE_DFNOPOLL"):
    FEATURES["DFNOPOLL"] = 1
DEFAULTS = dict(R18_DEF)
DEFAULTS[16] = _E16["a2L2"]
DEFAULTS[32] = _E32["a2L2"]
BUCKETS = tuple(sorted(DEFAULTS))
