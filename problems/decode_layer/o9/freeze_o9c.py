"""O9C_PLANS from an o9c tune log: the [plans_o9c] values that differ from cand_o9b_frozen.py's DEFAULT_PLANS.
usage: python freeze_o9c.py <tune log> [<base frozen.py>]   -> prints the dict repr (and the per-bucket picks)"""
import ast
import importlib.util
import re
import sys

log = open(sys.argv[1]).read()
base_path = sys.argv[2] if len(sys.argv) > 2 else "cand_o9b_frozen.py"
m = re.search(r"^\[plans_o9c\] (.*)$", log, re.M)
assert m, "no [plans_o9c] line"
tuned = ast.literal_eval(m.group(1))
for line in re.findall(r"^\[o9c\] T\d+ score .*$", log, re.M):
    print("#", line, file=sys.stderr)
spec = importlib.util.spec_from_file_location("o9b_base", base_path)
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)
out = {}
for b, ent in tuned.items():
    base = mod.DEFAULT_PLANS[b]
    diff = {}
    for k, v in ent.items():
        bv = base.get(k, {"o_pdl": 1, "pfr2": 0, "a9_f": 0}.get(k))
        if v != bv:
            diff[k] = v
    if diff:
        out[b] = diff
print(repr(out))
