"""Freeze a round-2 TUNE=True candidate: take the judge log's "[plans_repr] {...}" line (the plans kernel_fn ran),
write them as DEFAULT_PLANS and set TUNE = False.
usage: python freeze2.py <cand.py> <judge.log> <out.py> [--keep-bucket 64]   (buckets not swept keep the cand's plan)"""
import ast
import sys

cand, log, out = sys.argv[1:4]
src = open(cand).read()
logl = open(log).read().splitlines()
line = [l for l in logl if l.startswith("[plans_repr] ")]
diff = [l for l in logl if l.startswith("[plans_diff] ")]
assert line or diff, "no [plans_repr] / [plans_diff] line in the log"
plans = ast.literal_eval(line[-1][len("[plans_repr] "):]) if line else None
diffs = ast.literal_eval(diff[-1][len("[plans_diff] "):]) if diff else None
i0 = src.index("DEFAULT_PLANS: dict = {")
i1 = src.index("\n}\n", i0) + 3
old = ast.literal_eval(src[src.index("{", i0):i1 - 1])
swept = {1, 8, 16, 32, 128, 256}
merged = {}
for b in sorted(set(old) | set(plans or diffs or {})):
    if plans is not None:
        merged[b] = plans[b] if b in swept and b in plans else old[b]
    else:
        merged[b] = dict(old[b], **diffs[b]) if b in swept and b in diffs else old[b]
body = "DEFAULT_PLANS: dict = {  # frozen from " + log.split("/")[-1] + " ([plans_repr]; bucket 64 keeps the base plan)\n"
for b, p in merged.items():
    body += f"    {b}: {p!r},\n"
body += "}\n"
src = src[:i0] + body + src[i1:]
assert src.count("\nTUNE = True\n") == 1
src = src.replace("\nTUNE = True\n", "\nTUNE = False\n")
open(out, "w").write(src)
print("wrote", out)
for b, p in merged.items():
    print(b, {k: v for k, v in p.items() if k in ("c1_s", "c1_f", "pfa_s", "pfa_f", "pfw2", "pfu", "pfu_at", "pfline",
                                                   "mkn", "moe", "attn_sliding", "attn_full")})
