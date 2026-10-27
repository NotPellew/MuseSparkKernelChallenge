"""Freeze an r20 candidate: cand_r19_fc.py (board row, scored 9578a411f18646a5, 1.930x) with Grok's three r19_fc lows
folded in + r20/wsk_post.py + a table post (WS_TABLE) + only the wsk variants the table uses.
usage: python r20/freeze_r20.py <out.py> <table_post.py>   (from problems/moe_w4a16)"""
import os
import sys
out, post = sys.argv[1], sys.argv[2]
fc = open("cand_r19_fc.py").read().rstrip("\n") + "\n"
fixes = [
    # low 1: stale docstring (a hybrid with a DF cold pair passes nrdy 32)
    ("    No DF counters are touched on this path (combine runs with nrdy 0).\n",
     "    Plain entries touch no DF counter (combine nrdy 0); a hybrid whose cold pair runs the DFL dataflow passes\n"
     "    nrdy 32 (its combine resets the counters).\n"),
    # low 2: dead store in the FC table post
    ("    t = DEFAULTS[b]\n    c = DEFAULTS[cold if cold is not None else b]\n",
     "    c = DEFAULTS[cold if cold is not None else b]\n"),
]
if os.environ.get("FREEZE_PT_FENCE", "1") == "1":   # r20 fb hygiene (Astra LDS->TMA review): the dormant PT ring branch
    fixes.append((                                     # (no compiled variant sets PT) gets the consumer WAR proxy fence
        "      mbar_arrive(mbar + ((uint32_t)DSS + sl) * 8u);   // release semantics: the reads above are performed first\n",
        "      fence_proxy_async();   // generic LDS reads above -> the producer's async-proxy refill of this slot\n"
        "      mbar_arrive(mbar + ((uint32_t)DSS + sl) * 8u);   // release semantics: the reads above are performed first\n"))
    fixes.append((                                     # dormant BK branch: every lane fences its LDS (Argon: the
        "    __syncwarp();   // every lane has read the stage before it is refilled\n",   # lane-0 fence after an elided
        "    if constexpr (BK) fence_proxy_async();   // every lane: generic LDS reads -> lane 0's async-proxy refill\n"
        "    __syncwarp();   // every lane has read the stage before it is refilled\n"))   # __syncwarp does not cover 1..31
for a, b in fixes:
    assert fc.count(a) == 1, a[:60]
    fc = fc.replace(a, b)
tail = '''

# r20 freeze: only the wsk variants the table uses
WSK_VARIANTS = sorted({_wsk_norm(k) for e in WS_TABLE.values()
                       for k in ([e[1]] if e[0] == "F" else [e[2]] if e[0] == "HW"
                                 else [e[0]] + [k2 for k2 in e[2:] if k2 is not None])})
'''
s = fc + open(__import__("os").environ.get("WSK_POST", "r20/wsk_post.py")).read() + "\n" + open(post).read() + tail
open(out, "w").write(s)
print("wrote", out, len(s))
