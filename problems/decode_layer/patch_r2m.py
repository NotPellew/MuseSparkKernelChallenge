"""Patch a make_r2b.py output so the MoE round-2 knobs are a per-bucket plan key ("mkn": None = the MS table's own
knobs, else the knob tuple (x1, x2, pf1, pf2, pm, ev1, ev2, w2kb, w2when) replacing them), swept in-layer.
usage: python patch_r2m.py <in.py> <out.py> [--sweep 0|1]"""
import sys

src, out = sys.argv[1], sys.argv[2]
sweep = "--sweep" not in sys.argv or sys.argv[sys.argv.index("--sweep") + 1] == "1"
s = open(src).read()


def rep(old, new, count=1):
    global s
    assert s.count(old) == count, (s.count(old), old[:80])
    s = s.replace(old, new)


rep("""        mo = _ms_moe(xm, lids, tw, state["ms"], after_k1)""",
    """        mch = _ms_pick(state["ms"], T)
        if plan.get("mkn") is not None:
            mch = tuple(mch[:5]) + tuple(plan["mkn"])
        mo = _ms_moe(xm, lids, tw, state["ms"], after_k1, choice=mch)""")
rep("""R2_KEYS = dict(c1_s=True, c1_f=True, pfa_s=-1, pfa_f=-1, pfw2=0, pfu=0, pfu_at=1, pfline=0)""",
    """R2_KEYS = dict(c1_s=True, c1_f=True, pfa_s=-1, pfa_f=-1, pfw2=0, pfu=0, pfu_at=1, pfline=0, mkn=None)""")
rep("""            f"pfu={p['pfu']}@{p['pfu_at']} pfl={p['pfline']}")""",
    """            f"pfu={p['pfu']}@{p['pfu_at']} pfl={p['pfline']} mkn={_fmt_mkn(p.get('mkn'))}")


def _fmt_mkn(k):
    if k is None:
        return "tbl"
    x1, x2, pf1, pf2, pm, ev1, ev2, w2kb, w2when = k
    return (f"p{pf1}.{pf2}{'b' if pm else 'l'}e{ev1}{ev2}" + (f"w{w2kb // 1024}@{w2when}" if w2kb else "")
            + (f"x{x1}{x2}" if x1 or x2 else ""))""")
rep("""    a = dict(plan, align="sglang", moe="marlin", c1_s=False, c1_f=False, pfa_s=-1, pfa_f=-1, pfw2=0, pfu=0)""",
    """    a = dict(plan, align="sglang", moe="marlin", c1_s=False, c1_f=False, pfa_s=-1, pfa_f=-1, pfw2=0, pfu=0,
             mkn=None)""")
if sweep:
    rep("""    alts = []
    if layer == "sliding":
        if q_len == 1 and b == 32:
            alts.append(("c1_s", False))""",
        """    alts = []
    if layer == "sliding":
        alts += [("mkn", k) for k in MKN_ALTS]
        if q_len == 1 and b == 32:
            alts.append(("c1_s", False))""")
    rep("""def _alternatives2(b, layer, q_len):""",
        """# MoE round-2 knob tuples tried in-layer: (x1, x2, pf1, pf2, pm, ev1, ev2, w2kb, w2when)
MKN_ALTS = (
    (0, 0, 2, 2, 1, 1, 1, 0, 0),      # own-weight L2 prefetch 2 super-steps ahead (bulk), evict_first loads
    (0, 0, 4, 4, 1, 1, 1, 0, 0),      # 4 ahead, bulk
    (0, 0, 4, 4, 0, 1, 1, 0, 0),      # 4 ahead, per-lane prefetch
    (0, 0, 0, 0, 0, 1, 1, 0, 0),      # evict_first only
    (0, 0, 0, 0, 0, 0, 0, 16384, 0),  # K1 prefetches 16 MB of W2 into L2 at its start
    (0, 0, 0, 0, 0, 0, 0, 32768, 2),  # K1 prefetches 32 MB of W2 at its last task
    (0, 0, 2, 2, 1, 1, 1, 16384, 0),
)


def _alternatives2(b, layer, q_len):""")
rep("""            best_t, ran, msg = measure(best)
            if best_t is None:""", """            best_t, ran, msg = measure(best)
            if best_t is not None:
                best = ran  # the plan as it ran (fewer stages on small-smem GPUs)
            if best_t is None:""")
open(out, "w").write(s)
print("wrote", out)
