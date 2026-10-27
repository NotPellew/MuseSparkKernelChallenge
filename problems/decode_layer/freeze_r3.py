"""Freeze a round-3 in-prepare A/B run:
    python freeze_r3.py <src.py> <judge log> <out.py> [job id] [tag]
tag r3 (default): the log's [plans_r3] line (TUNE3 run of cand_r3a*.py) -> R3_PLANS, TUNE3 = False.
tag r3b: the log's [plans_r3b] line (TUNE3B run of a patch_r3b.py file) -> R3B_PLANS, TUNE3B = False.
The plans are written into a copy of src (applied over DEFAULT_PLANS after the R2 defaults); nothing else changes.
"""
import ast
import sys

src, log, out = sys.argv[1:4]
job = sys.argv[4] if len(sys.argv) > 4 else "?"
tag = sys.argv[5] if len(sys.argv) > 5 else "r3"
flag, name = {"r3": ("TUNE3", "R3_PLANS"), "r3b": ("TUNE3B", "R3B_PLANS")}[tag]
key = f"[plans_{tag}] "
line = [ln for ln in open(log, errors="replace") if ln.startswith(key)]
assert len(line) == 1, f"{len(line)} {key} lines"
plans = ast.literal_eval(line[0][len(key):].strip())
s = open(src).read()
assert s.count(f"\n{flag} = True\n") == 1, flag
s = s.replace(f"\n{flag} = True\n", f"\n{flag} = False\n")
anchor = "SAFE_PLAN.update(R2_KEYS, c1_s=False, c1_f=False)\n"
assert s.count(anchor) == 1
if tag == "r3b":
    anchor2 = "DEFAULT_PLANS.update({b: dict(p) for b, p in R3_PLANS.items()})\n"
    assert s.count(anchor2) == 1, "r3b freeze expects a file with R3_PLANS"
    anchor = anchor2
body = "".join(f"    {b}: {p!r},\n" for b, p in sorted(plans.items()))
block = (anchor + f"\n# Round 3 FROZEN ({tag}): the plans check {job}'s in-prepare A/B adopted ([plans_{tag}] line).\n"
         f"{name} = {{\n" + body + f"}}\nDEFAULT_PLANS.update({{b: dict(p) for b, p in {name}.items()}})\n")
s = s.replace(anchor, block)
open(out, "w").write(s)
for b, p in sorted(plans.items()):
    print(b, {k: p.get(k) for k in ("qkv", "o", "pooler", "unpooler", "router", "gate_side_sliding", "gate_side_full",
                                    "cbnd")})
