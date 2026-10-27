
# ---- local test build: no lab sweep; debug trap on lost releases; MOE_DFSLOW=1 env -> slow producer CTAs in K1
import os as _os
TUNE = False
FEATURES = dict(FEATURES)
FEATURES["DFDBG"] = 1
if _os.environ.get("MOE_DFSLOW"):
    FEATURES["DFSLOW"] = 1
if _os.environ.get("MOE_DFNOPOLL"):
    FEATURES["DFNOPOLL"] = 1
