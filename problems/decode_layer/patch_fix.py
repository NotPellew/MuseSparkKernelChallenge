"""Review fixes (REVIEW_EARLY.md) for a round-2 candidate:
F1: the K1 table (AD_TABLE) is keyed by (sliding, batch, q_len, page) and ignored the context, so full-decode entries
    (fixed chunk) collapsed the grid at shorter contexts. Entries now apply only within 0.8-1.25x of the tuned span
    (as the attention track's frozen file does); outside it tp8 decode goes to C1's heuristic (else K1's).
F2: _snapshot pops state["dbg"] in a finally, so a failing prepare-time snapshot cannot leave kernel_fn filling it.
usage: python patch_fix.py <in.py> <out.py>"""
import sys

src, out = sys.argv[1], sys.argv[2]
s = open(src).read()


def rep(old, new, count=1):
    global s
    if new in s:  # already applied (idempotent)
        return
    assert s.count(old) == count, (s.count(old), old[:80])
    s = s.replace(old, new)


rep("""    kc = state["ad_table"].get((cfg["window"] > 0, cfg["batch"], cfg["q_len"], cfg["page_size"]))
    if kc is not None:
        return ("k1", kc)
    if mode == "k1" or cfg["q_len"] == 1:""",
    """    kc = state["ad_table"].get((cfg["window"] > 0, cfg["batch"], cfg["q_len"], cfg["page_size"]))
    if kc is not None:
        max_tok = pt_shape[1] * cfg["page_size"]
        span = min(max_tok, cfg["window"]) if cfg["window"] else max_tok
        if 0.8 <= span / _C1_TUNED_SPAN[cfg["window"] > 0] <= 1.25:
            return ("k1", kc)
        if state.get("c1") is not None and mode != "k1" and _c1_ok(cfg):
            return ("c1", _heuristic_c1(cfg, pt_shape))  # table chunk is for the tuned context only
    if mode == "k1" or cfg["q_len"] == 1:""")
rep("""    state["dbg"] = {}
    out = _layer(data, state, plan)
    torch.cuda.synchronize()
    dbg = state.pop("dbg")""",
    """    state["dbg"] = {}
    try:
        out = _layer(data, state, plan)
        torch.cuda.synchronize()
    finally:
        dbg = state.pop("dbg", None)""")
# h128 (FA3 on the 128-dim cache view) was timed and checked on the judge only at page 1: other page sizes keep the
# 64-dim FA3 call SGLang uses.
H128 = """        h128 = bool(plan.get("h128_s" if cfg["window"] else "h128_f", 0)) and HKV == 2 and HD == 64"""
if H128 in s:
    rep(H128, """        h128 = (bool(plan.get("h128_s" if cfg["window"] else "h128_f", 0)) and HKV == 2 and HD == 64
                and cfg["page_size"] == 1)""")
open(out, "w").write(s)
print("wrote", out)
