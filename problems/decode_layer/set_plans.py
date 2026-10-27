"""Write a frozen candidate: DEFAULT_PLANS of <in.py> with per-bucket overrides, TUNE = False.
usage: python set_plans.py <in.py> <out.py> "<python dict literal {bucket: {key: value}}>" [--all "<dict of keys for every bucket>"]"""
import ast
import sys

src_path, out_path, over = sys.argv[1], sys.argv[2], ast.literal_eval(sys.argv[3])
allk = {}
if "--all" in sys.argv:
    allk = ast.literal_eval(sys.argv[sys.argv.index("--all") + 1])
src = open(src_path).read()
i0 = src.index("DEFAULT_PLANS: dict = {")
i1 = src.index("\n}\n", i0) + 3
old = ast.literal_eval(src[src.index("{", i0):i1 - 1])
body = "DEFAULT_PLANS: dict = {  # check-2 plans (cand_final) + round-2 keys set by set_plans.py\n"
for b, p in old.items():
    p = dict(p, **allk, **over.get(b, {}))
    body += f"    {b}: {p!r},\n"
body += "}\n"
src = src[:i0] + body + src[i1:]
if "\nTUNE = True\n" in src:
    src = src.replace("\nTUNE = True\n", "\nTUNE = False\n")
assert "\nTUNE = False\n" in src
open(out_path, "w").write(src)
print("wrote", out_path)
for b, p in ast.literal_eval(src[src.index("{", src.index("DEFAULT_PLANS: dict = {")):src.index("\n}\n", src.index("DEFAULT_PLANS: dict = {")) + 2]).items():
    print(b, {k: v for k, v in p.items() if k in ("c1_s", "c1_f", "k1pdl", "h128_s", "h128_f", "pfu", "pfw2", "mkn", "mk1", "mk2")})
