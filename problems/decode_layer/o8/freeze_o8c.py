"""Freeze O8-3 (check 764e75ce92af4913, cand_o8c_tune_cz.py): its [plans_o8c] MoE keys (k1pdl / mk1 / mk2 per bucket)
replace O8_PLANS in cand_o8a_frozen.py. The adopted T256 kernels (the MoE track's r15_f2 a4both: RB2 x adaptive NT8 4,
1 CTA/SM) were replay-checked on the H200 only at T256 (24 fresh inputs x 2 layers, one graph each), so they are
used for T <= 256 only: above 256 tokens the layer runs the 256 bucket's plan with the r15 table kernels (as before).
usage: python freeze_o8c.py <cand_o8a_frozen.py> <judge log> <out.py> [job]"""
import ast
import sys

src, log, out = sys.argv[1:4]
job = sys.argv[4] if len(sys.argv) > 4 else "?"
key = "[plans_o8c] "
line = [ln for ln in open(log, errors="replace") if ln.startswith(key)]
assert len(line) == 1
plans = ast.literal_eval(line[0][len(key):].strip())
upd = {}
for b, p in sorted(plans.items()):
    u = {"k1pdl": int(p.get("k1pdl", 0))}
    for k in ("mk1", "mk2"):
        if p.get(k) is not None:
            u[k] = p[k]
    upd[b] = u
s = open(src).read()
i = s.index("# Frozen from check 510767a53cfe4e52's in-prepare A/B")
j = s.index("\n", s.index("O8_PLANS = {", i)) + 1
s = s[:i] + (f"# Frozen from checks 510767a53cfe4e52 (T1-128) and {job} (T256 a4both) in-prepare A/Bs ([plans_o8] /\n"
             f"# [plans_o8c] lines: MoE keys k1pdl / mk1 / mk2 per bucket).\nO8_PLANS = {upd!r}\n") + s[j:]
old = '''def _plan_for(state, T):
    b = _bucket(T)
    plan = state["plans"].get(b) if b is not None else None
    return plan if plan is not None else state["plans"][256]
'''
new = '''def _plan_for(state, T):
    b = _bucket(T)
    plan = state["plans"].get(b) if b is not None else None
    if plan is None:  # T > 256: the 256 bucket's plan, with the r15 table MoE kernels (the a4 pair is checked to T256)
        plan = state["plans"][256]
        if plan.get("mk1") is not None or plan.get("mk2") is not None:
            big = state.get("_plan_big")
            if big is None or big[0] is not plan:
                big = (plan, dict(plan, mk1=None, mk2=None))
                state["_plan_big"] = big
            plan = big[1]
    return plan
'''
assert s.count(old) == 1
s = s.replace(old, new)
open(out, "w").write(s)
print(upd)
